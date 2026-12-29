//! The move picker, which hands the search the moves of a position one at a
//! time, those most likely to cut off first.
//!
//! A translation into Rust, modified for varifish in 2026, of Stockfish's
//! `movepick.h` and `movepick.cpp`: Stockfish, a UCI chess playing engine
//! derived from Glaurung 2.1, Copyright (C) 2004-2026 The Stockfish developers
//! (see AUTHORS), under the GNU General Public License, version 3 or later.

use std::mem::MaybeUninit;

use crate::bitboard::Bitboard;
use crate::history::{
    LOW_PLY_HISTORY_SIZE, PieceToHistory, SharedHistories, WorkerHistories, capture_entry_index,
    piece_to_index,
};
use crate::movegen::{CAPTURES, EVASIONS, GenType, MOVE_LIST_SIZE, MoveList, QUIETS};
use crate::position::Position;
use crate::types::*;
use crate::variant::Variant;

const fn scaled_piece_values(scale: i32) -> [i32; PIECE_NB] {
    let mut values = PIECE_VALUE;
    let mut i = 0;
    while i < PIECE_NB {
        values[i] *= scale;
        i += 1;
    }
    values
}

const CAPTURE_VALUE: [i32; PIECE_NB] = scaled_piece_values(7);
const THREAT_VALUE: [i32; PIECE_NB] = scaled_piece_values(20);

// The stages of the move picker. Each kind of move picker (main search,
// quiescence search, evasions, ProbCut) has its first stage after the TT
// move and the generation of its first moves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
enum Stage {
    Tt = 0,
    InitFirst = 1,
    GoodCapture = 2,
    GoodQuiet = 3,
    BadMoves = 4,
    Qsearch = 5,
    Evasion = 6,
    Probcut = 7,
}

// Multipliers for exact signed `8 * x / (1 + ply)` for `x: i16` and `ply in 0..LOW_PLY_HISTORY_SIZE`,
// avoiding hardware `idiv` in the quiet move scoring loop.
const LPH_MUL: [i64; LOW_PLY_HISTORY_SIZE] = [
    (1i64 << 32) + 1,
    (1i64 << 32) / 2 + 1,
    (1i64 << 32) / 3 + 1,
    (1i64 << 32) / 4 + 1,
    (1i64 << 32) / 5 + 1,
];

#[inline(always)]
fn scale_low_ply_history(entry: i32, mul: i64) -> i32 {
    let n = 8 * entry;
    let q = ((i64::from(n) * mul) >> 32) as i32;
    q - (n >> 31)
}

/// A move and its score for ordering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct ExtMove {
    pub mv: Move,
    pub value: i32,
}

/// Sorts up to sixteen moves with AVX-512: their moves in one vector and
/// their values in another, in descending order of value, each move inserted
/// after those of at least its value, as the insertion sort does.
#[cfg(use_avx512)]
struct MoveSorter {
    sorted_values: std::arch::x86_64::__m512i,
    sorted_moves: std::arch::x86_64::__m512i,
}

#[cfg(use_avx512)]
impl MoveSorter {
    const MAX_ELEMENTS: usize = 16;

    #[inline(always)]
    fn new() -> MoveSorter {
        use std::arch::x86_64::*;
        // SAFETY: the build targets AVX-512.
        unsafe {
            MoveSorter {
                // Set the uninitialized move values to INT_MIN, so that they
                // sort less than any other move.
                sorted_values: _mm512_set1_epi32(i32::MIN),
                sorted_moves: _mm512_setzero_si512(),
            }
        }
    }

    #[inline(always)]
    fn insert(&mut self, m: ExtMove) {
        use std::arch::x86_64::*;
        debug_assert!(m.value > i32::MIN);
        // SAFETY: the build targets AVX-512.
        unsafe {
            let mv = _mm512_set1_epi32(m.mv.raw() as i32);
            let value = _mm512_set1_epi32(m.value);
            let below = _mm512_cmplt_epi32_mask(self.sorted_values, value);

            // min picks the new score at the insertion point and the previous
            // lane's score after it.
            let predecessors = _mm512_alignr_epi32::<15>(self.sorted_values, value);
            self.sorted_values =
                _mm512_mask_min_epi32(self.sorted_values, below, value, predecessors);

            #[cfg(target_feature = "avx512dq")]
            let expand: u16 = {
                let mut mask = below;
                let ones = !0u16;
                // Keep the mask in a k-register (`kaddw`) instead of moving
                // to a GPR and back (`kmovd`/`dec`/`kmovd`).
                std::arch::asm!(
                    "kaddw {m}, {m}, {ones}",
                    m = inout(kreg) mask,
                    ones = in(kreg) ones,
                    options(pure, nomem, nostack, preserves_flags),
                );
                mask
            };
            #[cfg(not(target_feature = "avx512dq"))]
            let expand = below.wrapping_sub(1);
            self.sorted_moves = _mm512_mask_expand_epi32(mv, expand, self.sorted_moves);
        }
    }

    /// Sorts the moves of at least `limit`, from the first, until sixteen
    /// are sorted, as the insertion sort does. Returns the count of sorted
    /// moves and the index of the first move not yet seen.
    #[inline(always)]
    fn sort_head(moves: &mut [ExtMove], limit: i32) -> (usize, usize) {
        // SAFETY: `sorted_end <= p < moves.len()`.
        unsafe {
            let base = moves.as_mut_ptr();
            let len = moves.len();
            let mut sorter = MoveSorter::new();
            let mut sorted_end = 0;
            let mut p = 0;
            while p < len {
                let mp = base.add(p);
                if (*mp).value >= limit {
                    if sorted_end >= Self::MAX_ELEMENTS {
                        // The sorter is full
                        break;
                    }
                    sorter.insert(mp.read());
                    if p != sorted_end {
                        std::ptr::copy_nonoverlapping(base.add(sorted_end), mp, 1);
                    }
                    sorted_end += 1;
                }
                p += 1;
            }
            sorter.write_sorted(std::slice::from_raw_parts_mut(base, sorted_end));
            (sorted_end, p)
        }
    }

    /// Writes the moves inserted, the first, sorted, over `moves`.
    #[inline(always)]
    fn write_sorted(&self, moves: &mut [ExtMove]) {
        use std::arch::x86_64::*;
        const { assert!(size_of::<ExtMove>() == 8) };
        let count = moves.len();
        debug_assert!(count <= Self::MAX_ELEMENTS);
        let out = moves.as_mut_ptr().cast::<i64>();
        // The moves and values are kept apart, so each ExtMove is made of a
        // lane of each.
        let write = |offset: usize, indices: __m512i| {
            if count > offset {
                let mask = if count - offset >= 8 {
                    0xff
                } else {
                    (1u8 << (count - offset)) - 1
                };
                // SAFETY: the build targets AVX-512, and the lanes stored are
                // the ExtMoves of `moves` from `offset`.
                unsafe {
                    let ext_moves =
                        _mm512_permutex2var_epi32(self.sorted_moves, indices, self.sorted_values);
                    _mm512_mask_storeu_epi64(out.add(offset), mask, ext_moves);
                }
            }
        };
        // SAFETY: the build targets AVX-512.
        unsafe {
            write(
                0,
                _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23),
            );
            write(
                8,
                _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31),
            );
        }
    }
}

/// Sort the quiet moves that reach the threshold and reproduce the swaps
/// of insertion sort for the others. The six low key bits distinguish even
/// a full group of 64 tied moves. See Stockfish's route_quiets.
#[cfg(use_avx512icl)]
mod quiets {
    use super::{ExtMove, MoveSorter};
    use crate::bitboard::all_squares;
    use std::arch::x86_64::*;
    use std::mem::MaybeUninit;

    /// A bitonic merge with adjacent runs of LENGTH in opposite directions.
    #[inline(always)]
    fn merge<const LENGTH: usize>(mut v: __m512i) -> __m512i {
        #[inline(always)]
        fn step<const LENGTH: usize, const STRIDE: usize>(x: __m512i) -> __m512i {
            let maxima = const {
                let mut mask = 0u16;
                let mut i = 0;
                while i < 16 {
                    if (i & LENGTH == 0) == (i & STRIDE == 0) {
                        mask |= 1 << i;
                    }
                    i += 1;
                }
                mask
            };
            // SAFETY: the build targets AVX-512 ICL.
            unsafe {
                let y = match STRIDE {
                    1 => _mm512_shuffle_epi32::<0xb1>(x),
                    2 => _mm512_shuffle_epi32::<0x4e>(x),
                    4 => _mm512_shuffle_i32x4::<0xb1>(x, x),
                    8 => _mm512_shuffle_i32x4::<0x4e>(x, x),
                    _ => unreachable!(),
                };
                _mm512_mask_max_epi32(_mm512_min_epi32(x, y), maxima, x, y)
            }
        }

        if LENGTH == 16 {
            v = step::<LENGTH, 8>(v);
        }
        if LENGTH >= 8 {
            v = step::<LENGTH, 4>(v);
        }
        if LENGTH >= 4 {
            v = step::<LENGTH, 2>(v);
        }
        step::<LENGTH, 1>(v)
    }

    /// Read up to eight records. Only the move and the score are initialized.
    #[inline(always)]
    fn load(chunk: &[ExtMove]) -> __m512i {
        const { assert!(size_of::<ExtMove>() == 8 && std::mem::offset_of!(ExtMove, value) == 4) };
        // SAFETY: 1101 selects u16 lanes 0, 2 and 3 of each record,
        // skipping the padding. Shift in u64 so an empty high half
        // shifts by 32 and disables every lane.
        let mask = (0xdddd_ddddu64 >> (4 * (8 - chunk.len().min(8)))) as u32;
        unsafe { _mm512_maskz_loadu_epi16(mask, chunk.as_ptr().cast()) }
    }

    /// Returns false without changing the slice if a score would overflow
    /// the key. Search's quiet scores fit, but the generic sort accepts i32.
    // Keep the sorting network and its stack space out of the capture path.
    #[inline(never)]
    pub(super) fn route(dst: &mut [ExtMove], limit: i32) -> bool {
        let n = dst.len();
        debug_assert!((2..=64).contains(&n));
        // SAFETY: this build targets AVX-512 ICL. There are at most four
        // groups. Keys advance by at most the number of moves processed,
        // with 16 extra slots for the final store and merge padding.
        unsafe {
            let zero = _mm512_setzero_si512();
            let mut scores = [zero; 4];
            let mut moves = [zero; 4];
            const { assert!(align_of::<__m512i>() >= 64) };
            let mut keys = [MaybeUninit::<__m512i>::uninit(); 5];
            let key_ptr = keys.as_mut_ptr().cast::<i32>();
            let mut selected = 0u64;
            let mut count = 0;
            let lanes = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(all_squares()));
            let even = _mm512_slli_epi32::<1>(lanes);
            let odd = _mm512_add_epi32(even, _mm512_set1_epi32(1));

            for (j, chunk) in dst.chunks(16).enumerate() {
                let index = _mm512_add_epi32(lanes, _mm512_set1_epi32((j * 16) as i32));
                let valid = _mm512_cmplt_epi32_mask(index, _mm512_set1_epi32(n as i32));
                let lo = load(chunk);
                let hi = load(&chunk[chunk.len().min(8)..]);
                moves[j] = _mm512_permutex2var_epi32(lo, even, hi);
                let v = _mm512_permutex2var_epi32(lo, odd, hi);
                scores[j] = v;
                let keep = _mm512_mask_cmpge_epi32_mask(valid, v, _mm512_set1_epi32(limit));
                selected |= u64::from(keep) << (16 * j);
                let bound = _mm512_set1_epi32(i32::MAX / 64);
                if _mm512_mask_cmpgt_epu32_mask(keep, _mm512_abs_epi32(v), bound) != 0 {
                    return false;
                }
                let key = _mm512_sub_epi32(_mm512_slli_epi32::<6>(v), index);
                // As in Stockfish, compress into a register and store the
                // whole vector. The next store overwrites the unused lanes.
                let packed = _mm512_maskz_compress_epi32(keep, key);
                _mm512_storeu_si512(key_ptr.add(count).cast(), packed);
                count += keep.count_ones() as usize;
            }

            // Each selected index displaces its prefix slot. Follow those
            // links by doubling six times to find all the rejected moves.
            let mut source = _mm512_mask_expand_epi8(all_squares(), selected, all_squares());
            for _ in 0..6 {
                source = _mm512_permutexvar_epi8(source, source);
            }
            let unused = _mm512_set1_epi32(i32::MIN);
            // Pad the last block. Each load starts on a 16-key boundary
            // and reads only selected keys and this padding.
            _mm512_storeu_si512(key_ptr.add(count).cast(), unused);
            let reverse = _mm512_sub_epi32(_mm512_set1_epi32(15), lanes);
            let mut sorted = [unused; 4];
            for i in (0..count).step_by(16) {
                let v = _mm512_load_si512(key_ptr.add(i).cast());
                let mut first = merge::<16>(merge::<8>(merge::<4>(merge::<2>(v))));
                for j in (1..=i / 16).rev() {
                    let last = _mm512_permutexvar_epi32(reverse, first);
                    let prev = sorted[j - 1];
                    sorted[j] = merge::<16>(_mm512_min_epi32(prev, last));
                    first = merge::<16>(_mm512_max_epi32(prev, last));
                }
                sorted[0] = first;
            }

            for (chunk, prefix) in dst.chunks_mut(16).zip(sorted) {
                let suffix = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(source));
                source = _mm512_shuffle_i32x4::<0x39>(source, source);
                let slots = _mm512_mask_sub_epi32(
                    suffix,
                    _mm512_cmpgt_epi32_mask(prefix, unused),
                    zero,
                    prefix,
                );
                let gather = |v: [__m512i; 4]| {
                    let low = _mm512_permutex2var_epi32(v[0], slots, v[1]);
                    if n <= 32 {
                        return low;
                    }
                    let high = _mm512_permutex2var_epi32(v[2], slots, v[3]);
                    _mm512_mask_mov_epi32(
                        low,
                        _mm512_test_epi32_mask(slots, _mm512_set1_epi32(32)),
                        high,
                    )
                };
                MoveSorter {
                    sorted_values: gather(scores),
                    sorted_moves: gather(moves),
                }
                .write_sorted(chunk);
            }
        }
        true
    }
}

/// Rank up to 32 qualifying moves. Unused lanes contain i32::MIN.
#[cfg(all(vector, not(use_avx512)))]
struct MoveSorter;

#[cfg(all(vector, not(use_avx512)))]
impl MoveSorter {
    // Count one sign bit per comparison on AVX2. Keep SSE2 counts in
    // vector lanes because that target need not have popcount.
    #[cfg(use_sse2)]
    #[inline(always)]
    fn rank<const N: usize>(values: &[i32; 32], i: usize, value: i32) -> usize {
        #[cfg(not(use_avx2))]
        use std::arch::x86_64::{
            _mm_add_epi32 as add, _mm_cmpgt_epi32 as gt, _mm_loadu_si128 as load,
            _mm_set1_epi32 as splat, _mm_setzero_si128 as zero, _mm_sub_epi32 as sub,
        };
        #[cfg(use_avx2)]
        use std::arch::x86_64::{
            _mm256_add_epi32 as add, _mm256_cmpgt_epi32 as gt, _mm256_loadu_si256 as load,
            _mm256_set1_epi32 as splat,
        };

        const LANES: usize = if cfg!(use_avx2) { 8 } else { 4 };
        const { assert!(N <= 32 && N.is_multiple_of(LANES)) };
        let indices = std::array::from_fn::<_, 32, _>(|j| j as i32);
        // SAFETY: the build targets SSE2 or AVX2. Each unaligned load
        // reads LANES i32s within the first N elements of either array.
        unsafe {
            let score = splat(value);
            let index = splat(i as i32);
            #[cfg(use_avx2)]
            let mut rank = 0;
            #[cfg(not(use_avx2))]
            let mut above = zero();
            for j in (0..N).step_by(LANES) {
                let scores = load(values.as_ptr().add(j).cast());
                let earlier = gt(index, load(indices.as_ptr().add(j).cast()));
                // A true comparison gives -1. Earlier moves win ties.
                let higher = gt(scores, add(score, earlier));
                #[cfg(use_avx2)]
                {
                    rank += _mm256_movemask_ps(_mm256_castsi256_ps(higher)).count_ones();
                }
                #[cfg(not(use_avx2))]
                {
                    above = sub(above, higher);
                }
            }
            use std::arch::x86_64::*;
            #[cfg(use_avx2)]
            {
                rank as usize
            }
            #[cfg(not(use_avx2))]
            {
                let pairs = _mm_add_epi32(above, _mm_srli_si128::<8>(above));
                _mm_cvtsi128_si32(_mm_add_epi32(pairs, _mm_srli_si128::<4>(pairs))) as usize
            }
        }
    }

    #[cfg(not(use_sse2))]
    #[inline(always)]
    fn rank<const N: usize>(values: &[i32; 32], i: usize, value: i32) -> usize {
        let mut rank = 0;
        for (j, &other) in values[..N].iter().enumerate() {
            rank += u32::from(other > value - i32::from(j < i));
        }
        rank as usize
    }

    #[inline(always)]
    fn write_ranked<const N: usize>(values: &[i32; 32], src: &[ExtMove], dst: &mut [ExtMove]) {
        for (i, &value) in values[..src.len()].iter().enumerate() {
            debug_assert!(value > i32::MIN);
            let rank = Self::rank::<N>(values, i, value);
            // SAFETY: the two slices are disjoint. Copy all eight bytes
            // (including padding) in one move.
            unsafe { std::ptr::copy_nonoverlapping(&src[i], &mut dst[rank], 1) };
        }
    }

    #[inline(always)]
    fn sort_head(moves: &mut [ExtMove], limit: i32) -> (usize, usize) {
        let mut values = [i32::MIN; 32];
        let mut picked = [MaybeUninit::<ExtMove>::uninit(); 32];
        let mut n = 0;
        let mut p = 0;
        if limit == i32::MIN {
            // Captures and evasions all qualify. No partition is needed.
            n = moves.len().min(32);
            p = n;
            for i in 0..n {
                values[i] = moves[i].value;
                picked[i].write(moves[i]);
            }
        } else {
            while p < moves.len() && n < 32 {
                let value = moves[p].value;
                let keep = value >= limit;
                values[n] = value;
                // SAFETY: n <= p < moves.len() and n < 32. Copy the full
                // ExtMove, including padding. The second copy can be a self-copy.
                unsafe {
                    let base = moves.as_mut_ptr();
                    let current = base.add(p);
                    std::ptr::copy_nonoverlapping(current, picked[n].as_mut_ptr(), 1);
                    // Preserve the insertion sort's order even below the limit.
                    let from = if keep { n } else { p };
                    std::ptr::copy(base.add(from), current, 1);
                }
                n += usize::from(keep);
                p += 1;
            }
            // A final rejected move may have overwritten the first unused lane.
            if n < 32 {
                values[n] = i32::MIN;
            }
        }
        // SAFETY: both paths initialize the first n entries of picked.
        let src = unsafe { picked[..n].assume_init_ref() };
        let dst = &mut moves[..n];
        match n {
            0..=8 => Self::write_ranked::<8>(&values, src, dst),
            9..=16 => Self::write_ranked::<16>(&values, src, dst),
            _ => Self::write_ranked::<32>(&values, src, dst),
        }
        (n, p)
    }
}

/// Sort moves in descending order up to and including a given limit. The
/// order of moves smaller than the limit is left unspecified.
fn partial_insertion_sort(moves: &mut [ExtMove], limit: i32) {
    const { assert!(size_of::<ExtMove>() == 8) };
    let len = moves.len();
    if len <= 1 {
        return;
    }
    if len == 2 {
        if moves[1].value >= limit && moves[1].value > moves[0].value {
            moves.swap(0, 1);
        }
        return;
    }

    #[cfg(use_avx512icl)]
    if limit != i32::MIN && len <= 64 && quiets::route(moves, limit) {
        return;
    }

    // Sort the first qualifying moves in vectors, then insert the rest.
    #[cfg(vector)]
    let (sorted_end_idx, start_idx) = if cfg!(use_avx512icl) && limit == i32::MIN && len <= 4 {
        // With no threshold the first move is sorted already. Insert
        // the few remaining captures or evasions directly.
        (1, 1)
    } else {
        MoveSorter::sort_head(moves, limit)
    };
    #[cfg(not(vector))]
    let (sorted_end_idx, start_idx) = (0, 0);

    // SAFETY: `sorted_end_idx <= start_idx <= len`, and every pointer access
    // stays within `begin..end`. Copying through `[MaybeUninit<u8>; 8]` /
    // `copy_nonoverlapping` copies all 8 bytes (including padding) in a single
    // 64-bit move without needing initialized padding on construction.
    unsafe {
        let begin = moves.as_mut_ptr();
        let end = begin.add(len);
        let mut sorted_end = begin.add(sorted_end_idx);
        let mut p = begin.add(start_idx);
        while p < end {
            let tmp_val = (*p).value;
            if tmp_val >= limit {
                let tmp = p.cast::<[MaybeUninit<u8>; 8]>().read();
                if p != sorted_end {
                    std::ptr::copy_nonoverlapping(sorted_end, p, 1);
                }
                let mut q = sorted_end;
                sorted_end = sorted_end.add(1);
                while q != begin && (*q.sub(1)).value < tmp_val {
                    std::ptr::copy_nonoverlapping(q.sub(1), q, 1);
                    q = q.sub(1);
                }
                q.cast::<[MaybeUninit<u8>; 8]>().write(tmp);
            }
            p = p.add(1);
        }
    }
}

/// The MovePicker picks one legal move at a time from the current position.
/// next_move() emits one new legal move on every call, until there are no
/// moves left, when Move::none() is returned. In order to improve the
/// efficiency of the alpha-beta algorithm, MovePicker attempts to return the
/// moves which are most likely to get a cut-off first.
///
/// The position and the histories are passed to each call of next_move(),
/// which reads the histories as the search has updated them so far.
#[repr(C)]
pub struct MovePicker<'a> {
    // Hot control fields first so accesses use 1-byte displacements instead of
    // crossing the 4 KB move buffer.
    cur: usize,
    end_cur: usize,
    end_bad_captures: usize,
    end_bad_moves: usize,
    threshold: i32,
    depth: Depth,
    ply: i32,
    tt_move: Move,
    stage: Stage,
    first_stage: Stage,
    skip_quiets: bool,
    continuation_history: [&'a PieceToHistory; 6],
    // Written below end_cur, and below end_bad_moves
    moves: [MaybeUninit<ExtMove>; MOVE_LIST_SIZE],
}

impl<'a> MovePicker<'a> {
    /// A move picker for the main search and for the quiescence search.
    #[inline(always)]
    pub fn new(
        pos: &Position<impl Variant>,
        ttm: Move,
        d: Depth,
        ch: [&'a PieceToHistory; 6],
        pl: i32,
    ) -> MovePicker<'a> {
        let first_stage = if pos.checkers().any() {
            Stage::Evasion
        } else if d > 0 {
            Stage::GoodCapture
        } else {
            Stage::Qsearch
        };
        let stage = if ttm != Move::none() && pos.legal(ttm) {
            Stage::Tt
        } else {
            Stage::InitFirst
        };

        MovePicker::with(stage, first_stage, ttm, d, 0, ch, pl)
    }

    /// A move picker for ProbCut: we generate captures with Static Exchange
    /// Evaluation (SEE) greater than or equal to the given threshold.
    #[inline(always)]
    pub fn new_probcut(
        pos: &Position<impl Variant>,
        ttm: Move,
        th: i32,
        shared: &'a SharedHistories,
    ) -> MovePicker<'a> {
        debug_assert!(pos.checkers().is_empty());

        let stage = if ttm != Move::none() && pos.capture_stage(ttm) && pos.legal(ttm) {
            Stage::Tt
        } else {
            Stage::InitFirst
        };
        let ch = [shared.continuation(0); 6];

        // Without quiet moves, the ply only tells `score` that this is not
        // the root, where it keeps Atomic's equivalent promotions.
        MovePicker::with(stage, Stage::Probcut, ttm, 0, th, ch, 1)
    }

    #[inline(always)]
    fn with(
        stage: Stage,
        first_stage: Stage,
        tt_move: Move,
        depth: Depth,
        threshold: i32,
        continuation_history: [&'a PieceToHistory; 6],
        ply: i32,
    ) -> MovePicker<'a> {
        MovePicker {
            cur: 0,
            end_cur: 0,
            end_bad_captures: 0,
            end_bad_moves: 0,
            threshold,
            depth,
            ply,
            tt_move,
            stage,
            first_stage,
            skip_quiets: false,
            continuation_history,
            moves: [const { MaybeUninit::uninit() }; MOVE_LIST_SIZE],
        }
    }

    #[inline(always)]
    fn get(&self, i: usize) -> ExtMove {
        debug_assert!(i < self.end_cur);
        // SAFETY: the moves are read below end_cur, below which all were
        // written.
        unsafe { self.moves[i & (MOVE_LIST_SIZE - 1)].assume_init() }
    }

    #[inline(always)]
    fn set(&mut self, i: usize, m: ExtMove) {
        self.moves[i & (MOVE_LIST_SIZE - 1)] = MaybeUninit::new(m);
    }

    /// The moves from `begin` to `end`, which were all written.
    #[inline(always)]
    fn slice_mut(&mut self, begin: usize, end: usize) -> &mut [ExtMove] {
        debug_assert!(begin <= end && end <= MOVE_LIST_SIZE);
        // SAFETY: the range is in the array and its moves were written, and
        // MaybeUninit<ExtMove> has ExtMove's layout.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.moves.as_mut_ptr().add(begin).cast::<ExtMove>(),
                end - begin,
            )
        }
    }

    /// Assigns a numerical value to each move in a list, used for sorting,
    /// and writes them from `cur`. Captures are ordered by Most Valuable
    /// Victim (MVV), preferring captures with a good history. Quiet moves are
    /// ordered using the history tables. Returns the end of the moves
    /// written.
    ///
    /// Atomic's captures are ordered by what their blast explodes, where
    /// Atomic-Stockfish's are by the piece taken, so the threshold between
    /// good and bad captures follows the blast too.
    #[inline(always)]
    fn score<const T: GenType, V: Variant>(
        &mut self,
        ml: &MoveList,
        pos: &Position<V>,
        h: &WorkerHistories,
        shared: &SharedHistories,
    ) -> usize {
        const { assert!(T == CAPTURES || T == QUIETS || T == EVASIONS, "Wrong type") };

        let us = pos.side_to_move();

        let mut threat_by_lesser = [Bitboard::EMPTY; PIECE_TYPE_NB];
        if T == QUIETS && !V::ANTICHESS {
            // In Atomic, squares next to the opponent's king are immune to
            // enemy captures, since capturing there explodes their own king.
            let vulnerable = if V::ATOMIC {
                !pos.threats_by(KING)
            } else {
                !Bitboard::EMPTY
            };
            threat_by_lesser[PAWN.idx()] = Bitboard::EMPTY;
            threat_by_lesser[KNIGHT.idx()] = pos.threats_by(PAWN) & vulnerable;
            threat_by_lesser[BISHOP.idx()] = threat_by_lesser[KNIGHT.idx()];
            threat_by_lesser[ROOK.idx()] = ((pos.threats_by(KNIGHT) | pos.threats_by(BISHOP))
                & vulnerable)
                | threat_by_lesser[KNIGHT.idx()];
            threat_by_lesser[QUEEN.idx()] =
                (pos.threats_by(ROOK) & vulnerable) | threat_by_lesser[ROOK.idx()];
            threat_by_lesser[KING.idx()] = Bitboard::EMPTY;
        }

        let threats = if T == CAPTURES && !ml.is_empty() {
            pos.capture_history_threats()
        } else {
            Bitboard::EMPTY
        };

        let pawn_entry = shared.pawn_entry(pos);
        let main_history = &h.main_history[us.idx()];
        let ch = self.continuation_history;
        let low_ply_history = if T == QUIETS && self.ply < LOW_PLY_HISTORY_SIZE as i32 {
            let ply = self.ply as usize;
            Some((&h.low_ply_history[ply], LPH_MUL[ply]))
        } else {
            None
        };

        // In Atomic a capture is worth what its blast explodes, and a queen
        // promotion that captures nothing, nothing.
        let blast_value = |m: Move| {
            if pos.capture(m) {
                pos.atomic_blast_value(m)
            } else {
                0
            }
        };

        let mut it = self.cur;
        for &m in ml {
            let from = m.from_sq();
            let to = m.to_sq();
            let pc = pos.moved_piece(m);
            let pt = pc.type_of();
            let captured_piece = pos.piece_on(to);

            // In Atomic the four promotions by capture on the same squares
            // explode into one position. The root keeps them apart, for
            // `searchmoves` and MultiPV. Below it only the queen's is picked,
            // or none if the hash move, picked before, is any of the four.
            if V::ATOMIC
                && T != QUIETS
                && self.ply > 0
                && m.type_of() == PROMOTION
                && captured_piece.is_some()
                && (m.promotion_type() != QUEEN
                    || (self.tt_move.type_of() == PROMOTION
                        && from == self.tt_move.from_sq()
                        && to == self.tt_move.to_sq()))
            {
                continue;
            }

            let value = if T == CAPTURES {
                let capt_hist =
                    h.capture_history[capture_entry_index(pos, m, threats) as usize].get();
                if V::ANTICHESS {
                    capt_hist
                } else if V::ATOMIC {
                    capt_hist + 7 * blast_value(m)
                } else {
                    capt_hist + CAPTURE_VALUE[captured_piece.idx()]
                }
            } else if T == QUIETS {
                // histories
                let idx = piece_to_index(pc, to);
                let mut value = 2 * main_history[m.raw() as usize].get();
                value += 2 * pawn_entry[idx].get();
                value += ch[0][idx].get();
                value += ch[1][idx].get();
                value += ch[2][idx].get();
                value += ch[3][idx].get();
                value += ch[5][idx].get();

                if !V::ANTICHESS {
                    // penalty for moving to a square threatened by a lesser
                    // piece or bonus for escaping an attack by a lesser piece.
                    let threats = threat_by_lesser[pt.idx() & 7];
                    let escape = (!V::CRAZYHOUSE || !m.is_drop()) && threats.has(from);
                    let delta = escape as i32 - threats.has(to) as i32;
                    value += THREAT_VALUE[pt.idx()] * delta;
                }

                if let Some((lph, lph_mul)) = low_ply_history {
                    value += scale_low_ply_history(lph[m.raw() as usize].get(), lph_mul);
                }

                // bonus for checks
                if !V::ANTICHESS && pos.check_squares(pt).has(to) && pos.see_ge(m, -75) {
                    value += 16384;
                }

                value
            } else {
                // EVASIONS
                if pos.capture_stage(m) {
                    if V::ATOMIC {
                        blast_value(m) + (1 << 28)
                    } else {
                        captured_piece.value() + (1 << 28)
                    }
                } else {
                    main_history[m.raw() as usize].get() + ch[0][piece_to_index(pc, to)].get()
                }
            };

            self.set(it, ExtMove { mv: m, value });
            it += 1;
        }
        it
    }

    // The stages that generate moves are not inlined into next_move(), so
    // that the calls which only pick a move do not prepare their generation.

    #[inline(never)]
    fn init_captures(
        &mut self,
        pos: &Position<impl Variant>,
        h: &WorkerHistories,
        shared: &SharedHistories,
    ) {
        let mut ml = MoveList::empty();
        ml.generate::<CAPTURES>(pos);

        self.cur = 0;
        self.end_bad_moves = 0;
        self.end_cur = self.score::<CAPTURES, _>(&ml, pos, h, shared);

        let (cur, end_cur) = (self.cur, self.end_cur);
        partial_insertion_sort(self.slice_mut(cur, end_cur), i32::MIN);
    }

    #[inline(never)]
    fn init_quiets(
        &mut self,
        pos: &Position<impl Variant>,
        h: &WorkerHistories,
        shared: &SharedHistories,
    ) {
        let mut ml = MoveList::empty();
        ml.generate::<QUIETS>(pos);

        // The quiets follow the bad captures
        self.cur = self.end_bad_moves;
        self.end_cur = self.score::<QUIETS, _>(&ml, pos, h, shared);

        let (cur, end_cur, limit) = (self.cur, self.end_cur, -3560 * self.depth);
        partial_insertion_sort(self.slice_mut(cur, end_cur), limit);
    }

    #[inline(never)]
    fn init_evasions(
        &mut self,
        pos: &Position<impl Variant>,
        h: &WorkerHistories,
        shared: &SharedHistories,
    ) {
        let mut ml = MoveList::empty();
        ml.generate::<EVASIONS>(pos);

        self.cur = 0;
        self.end_bad_moves = 0;
        self.end_cur = self.score::<EVASIONS, _>(&ml, pos, h, shared);

        let (cur, end_cur) = (self.cur, self.end_cur);
        partial_insertion_sort(self.slice_mut(cur, end_cur), i32::MIN);
    }

    /// Returns the next move satisfying a predicate function, or
    /// Move::none(). This never returns the TT move, as it was emitted before.
    #[inline(always)]
    fn select(&mut self, filter: impl Fn(ExtMove) -> bool) -> Move {
        while self.cur < self.end_cur {
            let m = self.get(self.cur);
            self.cur += 1;
            if m.mv != self.tt_move && filter(m) {
                return m.mv;
            }
        }
        Move::none()
    }

    /// This is the most important method of the MovePicker class. We emit
    /// one new legal move on every call until there are no more moves left,
    /// picking the move with the highest score from a list of generated
    /// moves.
    pub fn next_move<V: Variant>(
        &mut self,
        pos: &Position<V>,
        h: &WorkerHistories,
        shared: &SharedHistories,
    ) -> Move {
        const GOOD_QUIET_THRESHOLD: i32 = -14000;

        // Each stage falls through to the next, as in Stockfish's switch:
        // the blocks below end where a stage's code starts, so that only
        // the first stage's generation dispatches on the stage again.
        'dispatch: loop {
            'bad_moves: {
                'prepare_bad_moves: {
                    'good_quiet: {
                        'good_capture: {
                            match self.stage {
                                Stage::Tt => {
                                    self.stage = Stage::InitFirst;
                                    return self.tt_move;
                                }

                                Stage::InitFirst => {
                                    if self.first_stage == Stage::Evasion {
                                        self.init_evasions(pos, h, shared);
                                    } else {
                                        self.init_captures(pos, h, shared);
                                    }
                                    self.stage = self.first_stage;
                                    continue 'dispatch;
                                }

                                Stage::GoodCapture => break 'good_capture,
                                Stage::GoodQuiet => break 'good_quiet,
                                Stage::BadMoves | Stage::Qsearch | Stage::Evasion => {
                                    break 'bad_moves;
                                }

                                Stage::Probcut => {
                                    let threshold = self.threshold;
                                    return self.select(|m| pos.see_ge(m.mv, threshold));
                                }
                            }
                        }

                        // GOOD_CAPTURE
                        while self.cur < self.end_cur {
                            let m = self.get(self.cur);
                            self.cur += 1;
                            if m.mv != self.tt_move {
                                if V::ANTICHESS || pos.see_ge(m.mv, -m.value / 18) {
                                    return m.mv;
                                }
                                self.set(self.end_bad_moves, m);
                                self.end_bad_moves += 1;
                            }
                        }

                        self.end_bad_captures = self.end_bad_moves;

                        if self.skip_quiets || (V::ANTICHESS && self.end_cur > 0) {
                            break 'prepare_bad_moves;
                        }

                        self.init_quiets(pos, h, shared);

                        self.stage = Stage::GoodQuiet;
                    }

                    // GOOD_QUIET: the bad quiets join the bad captures
                    while self.cur < self.end_cur {
                        let m = self.get(self.cur);
                        self.cur += 1;
                        if m.mv != self.tt_move {
                            if m.value > GOOD_QUIET_THRESHOLD {
                                return m.mv;
                            }
                            self.set(self.end_bad_moves, m);
                            self.end_bad_moves += 1;
                        }
                    }
                }

                // Prepare the pointers to loop over the bad moves
                self.cur = 0;
                self.end_cur = self.end_bad_moves;

                self.stage = Stage::BadMoves;
            }

            // BAD_MOVES, QSEARCH and EVASION
            return self.select(|_| true);
        }
    }

    pub fn skip_quiet_moves(&mut self) {
        self.skip_quiets = true;
        if self.stage == Stage::BadMoves || self.stage == Stage::GoodQuiet {
            // Discards any quiet moves in the current stage, and the bad
            // quiets
            self.end_cur = self.end_bad_captures;
            self.end_bad_moves = self.end_bad_captures;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::uci::{move_to_uci, to_move};
    use crate::variant::{Atomic, Chess};

    #[test]
    fn atomic_captures_are_ordered_by_their_blast() {
        // Bxb7 takes a rook, but bxc5 explodes the queen next to the pawn.
        let fen = "7k/1r6/3q4/2p5/1P6/8/6B1/4K3 w - - 0 1";
        let shared = SharedHistories::new(1);
        let h = WorkerHistories::new();
        let ch = [shared.continuation(0); 6];

        let pos = Position::<Atomic>::from_fen(fen, false).unwrap();
        let mut mp = MovePicker::new(&pos, Move::none(), DEPTH_QS, ch, 0);
        assert_eq!(move_to_uci(mp.next_move(&pos, &h, &shared), false), "b4c5");

        let pos = Position::<Chess>::from_fen(fen, false).unwrap();
        let mut mp = MovePicker::new(&pos, Move::none(), DEPTH_QS, ch, 0);
        assert_eq!(move_to_uci(mp.next_move(&pos, &h, &shared), false), "g2b7");
    }

    #[test]
    fn atomic_picks_one_of_four_equivalent_promotions_below_the_root() {
        let shared = SharedHistories::new(1);
        let h = WorkerHistories::new();
        let ch = [shared.continuation(0); 6];
        let promotions = |pos: &Position<Atomic>, mut mp: MovePicker| {
            let next = || Some(mp.next_move(pos, &h, &shared)).filter(|&m| m != Move::none());
            let mut names: Vec<String> = std::iter::from_fn(next)
                .filter(|m| m.type_of() == PROMOTION)
                .map(|m| move_to_uci(m, false))
                .collect();
            names.sort();
            names
        };

        // The pawn can take on d8 or f8, or promote on e8.
        let fen = "3r1n2/4P3/8/8/8/8/1k6/6K1 w - - 0 1";
        let mut pos = Position::<Atomic>::from_fen(fen, false).unwrap();
        // Here it answers a check by taking on d8 or by blocking on e8.
        let evasion_fen = "3r3K/4P3/8/8/8/8/k7/8 w - - 0 1";
        let evasion = Position::<Atomic>::from_fen(evasion_fen, false).unwrap();
        assert!(evasion.in_check());

        let mut reached = Vec::new();
        for hash in ["", "e7d8b", "e7d8n", "e7d8q", "e7d8r"] {
            let ttm = to_move(&pos, hash);
            let d8 = if hash.is_empty() { "e7d8q" } else { hash };

            let captures = [d8, "e7e8q", "e7f8q"];
            let mp = MovePicker::new_probcut(&pos, ttm, 0, &shared);
            assert_eq!(promotions(&pos, mp), captures);
            let mp = MovePicker::new(&pos, ttm, DEPTH_QS, ch, 1);
            assert_eq!(promotions(&pos, mp), captures);

            // Promotions without a capture leave different pieces.
            let all = [d8, "e7e8b", "e7e8n", "e7e8q", "e7e8r", "e7f8q"];
            let mp = MovePicker::new(&pos, ttm, 4, ch, 1);
            assert_eq!(promotions(&pos, mp), all);
            let mp = MovePicker::new(&evasion, ttm, 4, ch, 1);
            assert_eq!(promotions(&evasion, mp), all[..5]);

            // The root keeps every move.
            let mp = MovePicker::new(&pos, ttm, 4, ch, 0);
            assert_eq!(promotions(&pos, mp).len(), 12);

            if ttm != Move::none() {
                pos.make_move(ttm, &mut Default::default());
                reached.push((pos.key(), pos.fen()));
                pos.undo_move(ttm);
            }
        }
        reached.dedup();
        assert_eq!(reached.len(), 1, "{reached:?}");
    }

    #[test]
    fn atomic_quiets_ignore_lesser_threats_next_to_enemy_king() {
        // Black's pawn on e7 attacks d6 and f6; f6 is adjacent to Black's king
        // on g7, so in Atomic Black cannot capture there and Rf6 is not
        // penalized into bad quiets, whereas Rd6 still is.
        let fen = "8/4p1k1/2R5/8/8/8/8/4K3 w - - 0 1";
        let shared = SharedHistories::new(1);
        let h = WorkerHistories::new();
        let ch = [shared.continuation(0); 6];

        let score_of = |pos_atomic: bool, uci: &str| -> i32 {
            if pos_atomic {
                let pos = Position::<Atomic>::from_fen(fen, false).unwrap();
                let mut mp = MovePicker::new(&pos, Move::none(), 4, ch, 0);
                let ml = MoveList::new::<QUIETS>(&pos);
                let end = mp.score::<QUIETS, Atomic>(&ml, &pos, &h, &shared);
                mp.slice_mut(0, end)
                    .iter()
                    .find(|em| move_to_uci(em.mv, false) == uci)
                    .unwrap()
                    .value
            } else {
                let pos = Position::<Chess>::from_fen(fen, false).unwrap();
                let mut mp = MovePicker::new(&pos, Move::none(), 4, ch, 0);
                let ml = MoveList::new::<QUIETS>(&pos);
                let end = mp.score::<QUIETS, Chess>(&ml, &pos, &h, &shared);
                mp.slice_mut(0, end)
                    .iter()
                    .find(|em| move_to_uci(em.mv, false) == uci)
                    .unwrap()
                    .value
            }
        };

        assert_eq!(score_of(true, "c6f6"), 0);
        assert_eq!(score_of(true, "c6d6"), -20 * PIECE_VALUE[ROOK.idx()]);
        assert_eq!(score_of(false, "c6f6"), -20 * PIECE_VALUE[ROOK.idx()]);
        assert_eq!(score_of(false, "c6d6"), -20 * PIECE_VALUE[ROOK.idx()]);

        // Escaping a minor-attacked square next to Black's king (f6, next to g7)
        // must not earn a false rook-escape bonus in Atomic, while Chess keeps it.
        let escape_fen = "8/6k1/5R2/8/4n3/8/8/4K3 w - - 0 1";
        let pos_a = Position::<Atomic>::from_fen(escape_fen, false).unwrap();
        let mut mp_a = MovePicker::new(&pos_a, Move::none(), 4, ch, 0);
        let ml_a = MoveList::new::<QUIETS>(&pos_a);
        let end_a = mp_a.score::<QUIETS, Atomic>(&ml_a, &pos_a, &h, &shared);
        let r_a = mp_a
            .slice_mut(0, end_a)
            .iter()
            .find(|em| move_to_uci(em.mv, false) == "f6f5")
            .unwrap()
            .value;
        assert_eq!(r_a, 0);

        let pos_c = Position::<Chess>::from_fen(escape_fen, false).unwrap();
        let mut mp_c = MovePicker::new(&pos_c, Move::none(), 4, ch, 0);
        let ml_c = MoveList::new::<QUIETS>(&pos_c);
        let end_c = mp_c.score::<QUIETS, Chess>(&ml_c, &pos_c, &h, &shared);
        let r_c = mp_c
            .slice_mut(0, end_c)
            .iter()
            .find(|em| move_to_uci(em.mv, false) == "f6f5")
            .unwrap()
            .value;
        assert_eq!(r_c, 20 * PIECE_VALUE[ROOK.idx()]);

        // Moving a queen onto a rook-attacked square next to Black's king (f6,
        // next to g7) must not take the -20 * QUEEN_VALUE penalty in Atomic.
        let queen_fen = "8/6k1/2Q5/8/8/8/5r2/K7 w - - 0 1";
        let pos_qa = Position::<Atomic>::from_fen(queen_fen, false).unwrap();
        let mut mp_qa = MovePicker::new(&pos_qa, Move::none(), 4, ch, 0);
        let ml_qa = MoveList::new::<QUIETS>(&pos_qa);
        let end_qa = mp_qa.score::<QUIETS, Atomic>(&ml_qa, &pos_qa, &h, &shared);
        let q_a = mp_qa
            .slice_mut(0, end_qa)
            .iter()
            .find(|em| move_to_uci(em.mv, false) == "c6f6")
            .unwrap()
            .value;
        assert_eq!(q_a, 16384);

        let pos_qc = Position::<Chess>::from_fen(queen_fen, false).unwrap();
        let mut mp_qc = MovePicker::new(&pos_qc, Move::none(), 4, ch, 0);
        let ml_qc = MoveList::new::<QUIETS>(&pos_qc);
        let end_qc = mp_qc.score::<QUIETS, Chess>(&ml_qc, &pos_qc, &h, &shared);
        let q_c = mp_qc
            .slice_mut(0, end_qc)
            .iter()
            .find(|em| move_to_uci(em.mv, false) == "c6f6")
            .unwrap()
            .value;
        assert_eq!(q_c, -20 * PIECE_VALUE[QUEEN.idx()]);
    }

    fn ext(values: &[i32]) -> Vec<ExtMove> {
        values
            .iter()
            .enumerate()
            .map(|(i, &value)| ExtMove {
                mv: Move(i as u16 + 1),
                value,
            })
            .collect()
    }

    #[test]
    fn partial_insertion_sort_keeps_equal_moves_in_order() {
        let mut moves = ext(&[3, 5, -9, 5, 7, -20, 3]);
        partial_insertion_sort(&mut moves, -10);
        let order: Vec<(u16, i32)> = moves.iter().map(|m| (m.mv.0, m.value)).collect();
        // Moves of at least the limit sort stably at the front; the move under
        // the limit stays after them.
        assert_eq!(
            order,
            [(5, 7), (2, 5), (4, 5), (1, 3), (7, 3), (3, -9), (6, -20)]
        );

        let mut moves = ext(&[-50, 4, -60, 8]);
        partial_insertion_sort(&mut moves, 0);
        let order: Vec<u16> = moves.iter().map(|m| m.mv.0).collect();
        assert_eq!(order, [4, 2, 3, 1]);

        let mut moves = ext(&[-50, -10, -60]);
        partial_insertion_sort(&mut moves, 0);
        let order: Vec<u16> = moves.iter().map(|m| m.mv.0).collect();
        assert_eq!(order, [1, 2, 3]);
    }

    /// Stockfish's insertion sort, which every SIMD path must match.
    fn insertion_sort(moves: &mut [ExtMove], limit: i32) {
        let mut sorted_end = 0;
        for p in 0..moves.len() {
            if moves[p].value >= limit {
                let tmp = moves[p];
                moves[p] = moves[sorted_end];
                let mut q = sorted_end;
                sorted_end += 1;
                while q != 0 && moves[q - 1].value < tmp.value {
                    moves[q] = moves[q - 1];
                    q -= 1;
                }
                moves[q] = tmp;
            }
        }
    }

    #[test]
    fn short_capture_lists_match_stable_insertion_sort() {
        // Exhaust all tie patterns on either side of the four-move cutoff.
        for n in 2_usize..=5 {
            for mut pattern in 0..n.pow(n as u32) {
                let mut values = [0; 5];
                for v in &mut values[..n] {
                    *v = (pattern % n) as i32 - 2;
                    pattern /= n;
                }
                let mut actual = ext(&values[..n]);
                let mut expected = actual.clone();
                insertion_sort(&mut expected, i32::MIN);
                partial_insertion_sort(&mut actual, i32::MIN);
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn partial_sort_matches_at_vector_boundaries_and_with_a_long_tail() {
        for n in [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 200] {
            let mut values = Vec::new();
            for i in 0..n {
                values.push(i32::MIN + 1);
                values.push([i32::MAX, 0, 7, 0][i % 4]);
            }
            values.extend([-1, -2]);
            for limit in [i32::MIN, 0, i32::MAX] {
                let mut actual = ext(&values);
                let mut expected = actual.clone();
                partial_insertion_sort(&mut actual, limit);
                insertion_sort(&mut expected, limit);
                assert_eq!(actual, expected, "n {n}, limit {limit}");
            }
        }
    }

    #[test]
    fn tied_scores_keep_their_order_across_every_vector_lane() {
        for count in 0..=33 {
            // Include a rejected move after the last qualifying move.
            let values: Vec<_> = (0..count).flat_map(|i| [-1 - i, 7]).chain([-40]).collect();
            let mut actual = ext(&values);
            let mut expected = actual.clone();
            partial_insertion_sort(&mut actual, 7);
            insertion_sort(&mut expected, 7);
            assert_eq!(actual, expected, "count {count}");
        }
    }

    #[test]
    fn quiet_sort_with_every_number_of_selected_keys() {
        let bound = i32::MAX / 64;
        for count in 0..=64 {
            // Pack a suffix across every vector boundary. At index 63,
            // -bound gives the key just above the padding sentinel.
            let mut values = [-bound - 1; 64];
            values[64 - count..].fill(-bound);
            let mut actual = ext(&values);
            let mut expected = actual.clone();
            partial_insertion_sort(&mut actual, -bound);
            insertion_sort(&mut expected, -bound);
            assert_eq!(actual, expected, "count {count}");
        }
    }

    #[test]
    fn partial_insertion_sort_orders_as_the_insertion_sort() {
        let mut rng = crate::misc::Prng::new(1070372);
        for _ in 0..20000 {
            let len = (rng.rand64() % 70) as usize;
            // Few values, so that many moves tie
            let spread = [4, 40, 40000][(rng.rand64() % 3) as usize];
            let values: Vec<i32> = (0..len)
                .map(|_| (rng.rand64() % spread) as i32 - spread as i32 / 2)
                .collect();
            let limit = match rng.rand64() % 3 {
                0 => i32::MIN,
                _ => (rng.rand64() % spread) as i32 - spread as i32 / 2,
            };
            let mut moves = ext(&values);
            let mut expected = moves.clone();
            partial_insertion_sort(&mut moves, limit);
            insertion_sort(&mut expected, limit);
            assert_eq!(moves, expected, "values {values:?}, limit {limit}");
        }
    }

    #[test]
    fn low_ply_history_scaling_matches_division() {
        for (ply, &mul) in LPH_MUL.iter().enumerate() {
            let denom = 1 + ply as i32;
            for entry in i16::MIN..=i16::MAX {
                let entry = i32::from(entry);
                assert_eq!(
                    scale_low_ply_history(entry, mul),
                    8 * entry / denom,
                    "entry={entry}, ply={ply}"
                );
            }
        }
    }
}
