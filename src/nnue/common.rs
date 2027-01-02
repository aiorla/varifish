//! The network's types and constants, and the reading and writing of its
//! file.
//!
//! A translation into Rust, modified for varifish in 2026, of Stockfish's
//! `nnue/nnue_common.h`: Stockfish, a UCI chess playing engine derived from
//! Glaurung 2.1, Copyright (C) 2004-2026 The Stockfish developers (see
//! AUTHORS), under the GNU General Public License, version 3 or later.

use std::mem::MaybeUninit;

use super::architecture::L1;
use crate::misc::prefetch;
use crate::types::{SQUARE_NB, Square};

/// Version of the evaluation file
pub const VERSION: u32 = 0x6A44_8AFA;

// Constants used in evaluation value calculation
pub const WEIGHT_SCALE_BITS: u32 = 6;
pub const FT_MAX_VAL: i16 = 255;
pub const HIDDEN_ONE_VAL: i32 = 128;

pub const MAX_SIMD_WIDTH: usize = 32;

/// Orient a square according to perspective: reflect kings on files a..d,
/// so that they land on e..h
pub const ORIENT_TBL: [u8; SQUARE_NB] = {
    let mut table = [0; SQUARE_NB];
    let mut s = 0;
    while s < SQUARE_NB {
        table[s] = if s % 8 < 4 {
            Square::H1.0
        } else {
            Square::A1.0
        };
        s += 1;
    }
    table
};

/// Round n up to be a multiple of base
pub const fn ceil_to_multiple(n: usize, base: usize) -> usize {
    n.div_ceil(base) * base
}

/// A value aligned to a cache line.
#[derive(Clone, Copy)]
#[repr(C, align(64))]
pub struct Aligned<T>(pub T);

const CACHE_LINE_SIZE: usize = 64;

/// What the weights that accumulations sum up are stored with in memory, by
/// XOR: with paired widening an offset of 128, as its maddubs wants them
/// unsigned.
pub const WEIGHT_OFFSET: i8 = if cfg!(use_paired_widening_add) {
    i8::MIN
} else {
    0
};

/// The rows of weights that an update of an accumulation subtracts and adds,
/// by their addresses, side by side in one array: from its middle down those
/// to subtract, and up those to add.
pub struct RowLists {
    // The index of the row listed last of those to subtract
    removed: usize,
    // The index behind the row listed last of those to add
    added: usize,
    rows: [MaybeUninit<*const i8>; 2 * RowLists::MAX_ROWS],
}

// SAFETY: addresses of a network's weights, which every thread reads.
unsafe impl Send for RowLists {}

impl RowLists {
    /// The rows of each kind that there is room for, a power of two: more
    /// than any update of any variant lists. The most are the at most 320
    /// threats, ten pieces and the pairs of two pawns that an Atomic capture
    /// removes, and the at most 256 threats and 120 pairs of a refresh for
    /// Antichess.
    pub const MAX_ROWS: usize = 512;

    /// The weights of a row, a byte each
    pub const ROW_SIZE: usize = L1;

    #[cfg(test)]
    pub fn new() -> RowLists {
        RowLists {
            removed: Self::MAX_ROWS,
            added: Self::MAX_ROWS,
            rows: [MaybeUninit::uninit(); 2 * Self::MAX_ROWS],
        }
    }

    /// Forgets all rows.
    #[inline(always)]
    pub fn clear(&mut self) {
        self.removed = Self::MAX_ROWS;
        self.added = Self::MAX_ROWS;
    }

    /// Lists a row to add or to subtract, if it is a valid one. There are no
    /// branches, as they would be hard to predict: the row is written to both
    /// ends, and one of them moves on or none.
    #[inline(always)]
    pub fn push(&mut self, row: *const i8, add: bool, valid: bool) {
        // Within the array even after an overflow, which `listed` finds
        const MASK: usize = 2 * RowLists::MAX_ROWS - 1;
        self.rows[self.removed.wrapping_sub(1) & MASK] = MaybeUninit::new(row);
        self.rows[self.added & MASK] = MaybeUninit::new(row);
        self.removed = self.removed.wrapping_sub(usize::from(valid & !add));
        self.added = self.added.wrapping_add(usize::from(valid & add));
    }

    /// The row of `index`, which can be out of range if it is not listed.
    #[inline(always)]
    pub fn row(weights: *const i8, index: usize) -> *const i8 {
        weights.wrapping_add(index * Self::ROW_SIZE)
    }

    /// The same, and starts loading the row. The rows are spread over tables
    /// that don't fit in the caches, so the hardware prefetcher can't predict
    /// where a row starts, but it follows once the first lines are requested.
    /// An update walks all of its rows side by side, so these lines are what
    /// it waits for. With AVX2 two of them are faster than four.
    #[inline(always)]
    pub fn fetched_row(weights: *const i8, index: usize) -> *const i8 {
        const FETCHED_LINES: usize = if cfg!(use_avx2) { 2 } else { 4 };
        let row = Self::row(weights, index);
        for line in 0..FETCHED_LINES {
            prefetch(row.wrapping_add(line * CACHE_LINE_SIZE));
        }
        row
    }

    /// What is listed so far, for `restore` to forget what comes after.
    #[inline(always)]
    pub fn mark(&self) -> (usize, usize) {
        (self.removed, self.added)
    }

    #[inline(always)]
    pub fn restore(&mut self, (removed, added): (usize, usize)) {
        // Only rows that were listed, which `push` wrote and nothing but it
        // writes over
        assert!(removed >= self.removed && added <= self.added);
        self.removed = removed;
        self.added = added;
    }

    /// Changes the rows of threats and pawn pairs over to those of the other
    /// perspective: another one of the same block of four, see FullThreats.
    #[inline(always)]
    pub fn turn(&mut self, same_half: bool) {
        let change = if same_half { 1 } else { 3 } * Self::ROW_SIZE;
        let (from, to) = self.bounds();
        for row in &mut self.rows[from..to] {
            // SAFETY: the rows within the bounds were pushed.
            let address = unsafe { row.assume_init() };
            *row = MaybeUninit::new(address.map_addr(|a| a ^ change));
        }
    }

    /// The indices of the first row listed and behind the last one, all
    /// between them pushed: there was no overflow.
    #[inline(always)]
    fn bounds(&self) -> (usize, usize) {
        assert!(self.removed <= self.added && self.added < 2 * Self::MAX_ROWS);
        (self.removed, self.added)
    }

    /// The rows to subtract and those to add
    #[cfg(any(test, not(use_paired_widening_add)))]
    #[inline(always)]
    pub fn listed(&self) -> (&[*const i8], &[*const i8]) {
        let (from, to) = self.bounds();
        // SAFETY: the rows within the bounds were pushed, and MaybeUninit has
        // the layout of what it holds.
        let rows =
            unsafe { std::slice::from_raw_parts(self.rows.as_ptr().add(from).cast(), to - from) };
        rows.split_at(Self::MAX_ROWS - from)
    }

    /// How many rows to subtract there are, and all the rows, those first, in
    /// pairs, `none` with the last one if their number is odd.
    #[cfg(use_paired_widening_add)]
    #[inline(always)]
    pub fn pairs(&mut self, none: *const i8) -> (usize, &[[*const i8; 2]]) {
        let (from, to) = self.bounds();
        self.rows[to] = MaybeUninit::new(none);
        // SAFETY: the rows within the bounds were pushed, the one behind them
        // is `none`, and MaybeUninit has the layout of what it holds.
        let pairs = unsafe {
            std::slice::from_raw_parts(self.rows.as_ptr().add(from).cast(), (to - from).div_ceil(2))
        };
        (Self::MAX_ROWS - from, pairs)
    }
}

/// A network file being read, as Stockfish reads its stream: reading past
/// the end fails, and a failed reader reads nothing more, returning zeros.
pub struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
    failed: bool,
}

impl<'a> Reader<'a> {
    pub fn new(bytes: &'a [u8]) -> Reader<'a> {
        Reader {
            bytes,
            pos: 0,
            failed: false,
        }
    }

    /// Whether every read so far succeeded.
    pub fn good(&self) -> bool {
        !self.failed
    }

    /// Whether every byte was read.
    pub fn at_end(&self) -> bool {
        self.pos == self.bytes.len()
    }

    /// The next `n` bytes, or None after failing when fewer remain.
    pub fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if self.failed || self.bytes.len() - self.pos < n {
            self.failed = true;
            return None;
        }
        let bytes = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Some(bytes)
    }

    pub fn read_u16(&mut self) -> u16 {
        self.take(2)
            .map_or(0, |b| u16::from_le_bytes(b.try_into().unwrap()))
    }

    pub fn read_u32(&mut self) -> u32 {
        self.take(4)
            .map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()))
    }

    /// Reads little-endian integers in bulk.
    pub fn read_i8s(&mut self, out: &mut [i8]) {
        if let Some(bytes) = self.take(out.len()) {
            for (o, &b) in out.iter_mut().zip(bytes) {
                *o = b as i8;
            }
        }
    }

    /// Reads weights that accumulations sum up.
    pub fn read_weights(&mut self, out: &mut [i8]) {
        if let Some(bytes) = self.take(out.len()) {
            for (o, &b) in out.iter_mut().zip(bytes) {
                *o = b as i8 ^ WEIGHT_OFFSET;
            }
        }
    }

    pub fn read_i16s(&mut self, out: &mut [i16]) {
        if let Some(bytes) = self.take(2 * out.len()) {
            for (o, &b) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
                *o = i16::from_le_bytes(b);
            }
        }
    }

    pub fn read_i32s(&mut self, out: &mut [i32]) {
        if let Some(bytes) = self.take(4 * out.len()) {
            for (o, &b) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
                *o = i32::from_le_bytes(b);
            }
        }
    }
}

pub fn write_u16(out: &mut Vec<u8>, value: u16) {
    out.extend_from_slice(&value.to_le_bytes());
}

pub fn write_u32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_le_bytes());
}

/// Writes little-endian integers in bulk.
pub fn write_i8s(out: &mut Vec<u8>, values: &[i8]) {
    out.extend(values.iter().map(|&v| v as u8));
}

/// Writes weights that accumulations sum up, as `Reader::read_weights` reads
/// them.
pub fn write_weights(out: &mut Vec<u8>, values: &[i8]) {
    out.extend(values.iter().map(|&v| (v ^ WEIGHT_OFFSET) as u8));
}

pub fn write_i16s(out: &mut Vec<u8>, values: &[i16]) {
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

pub fn write_i32s(out: &mut Vec<u8>, values: &[i32]) {
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failed_reader_reads_zeros() {
        let mut reader = Reader::new(&[1, 0, 0, 0, 2]);
        assert_eq!(reader.read_u32(), 1);
        assert_eq!(reader.read_u32(), 0);
        assert!(!reader.good());
        let mut out = [7];
        reader.read_i8s(&mut out);
        assert_eq!(out, [7]);
    }
}
