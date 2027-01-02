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
    LOW_PLY_HISTORY_SIZE, SharedHistories, WorkerHistories, capture_entry_index, piece_to_index,
};
use crate::misc::{ValueList, prefetch};
use crate::movegen::{CAPTURES, EVASIONS, GenType, MOVE_LIST_SIZE, Moves, QUIETS};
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
    Tt,
    InitFirst,
    GoodCapture,
    GoodQuiet,
    BadCapture,
    BadQuiet,
    Qsearch,
    Evasion,
    Probcut,
}

/// Quiet moves with a higher score are good, and picked before the captures
/// that lose material.
const GOOD_QUIET_THRESHOLD: i32 = -14000;

/// The bonus of a quiet move that gives a check worth trying
const CHECK_BONUS: i32 = 16384;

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

// The generated moves are not sorted. Each has a key, `KEY_SCALE * score -
// index`, and the next move to try is the one with the largest key below that
// of the last one: descending scores, and among equal scores the order of
// generation. Most moves of a list are never tried, so this costs less than
// sorting it. The keys are read in blocks of a fixed size, of which nearly
// always the first holds the whole list, so that hardly any branch depends on
// its length, and compilers turn the loop into a few vector operations.
//
// From rsi-chess, a fork of Stockfish (Viren6, 2026).

const KEY_SHIFT: u32 = MOVE_LIST_SIZE.trailing_zeros();
const KEY_SCALE: i32 = 1 << KEY_SHIFT;
/// Below the key of every move, and what follows the last one
const NO_KEY: i32 = i32::MIN;

const CAPTURE_BLOCK: usize = 16;
const QUIET_BLOCK: usize = 48;

#[inline(always)]
fn make_key(score: i32, index: usize) -> i32 {
    debug_assert!(score.abs() < (1 << (31 - KEY_SHIFT)) - 1, "score {score}");
    KEY_SCALE * score - index as i32
}

#[inline(always)]
const fn index_of(key: i32) -> usize {
    (-key & (KEY_SCALE - 1)) as usize
}

#[inline(always)]
const fn score_of(key: i32) -> i32 {
    (key + (KEY_SCALE - 1)) >> KEY_SHIFT
}

/// A list of moves with their keys.
#[repr(C)]
struct KeyedMoves {
    /// The key of the best move that has not been picked yet
    next: i32,
    keys: [MaybeUninit<i32>; MOVE_LIST_SIZE + QUIET_BLOCK],
    moves: Moves,
}

impl KeyedMoves {
    #[inline(always)]
    fn set_key(&mut self, i: usize, key: i32) {
        self.keys[i & (MOVE_LIST_SIZE - 1)] = MaybeUninit::new(key);
    }

    /// The key at `i`, which must have been written.
    #[inline(always)]
    unsafe fn key(&self, i: usize) -> i32 {
        // SAFETY: by the caller.
        unsafe { self.keys[i & (MOVE_LIST_SIZE - 1)].assume_init() }
    }

    /// To be called once every move of the list has its key. The largest one
    /// is found on the way: to read the keys back in blocks at once would
    /// have to wait until the CPU has stored all of them.
    #[inline(always)]
    fn finish<const BLOCK: usize>(&mut self, largest: i32) {
        const { assert!(BLOCK <= QUIET_BLOCK && BLOCK.is_multiple_of(16)) };
        // The last block is read whole.
        // SAFETY: a list has at most MOVE_LIST_SIZE moves, and the block fits
        // behind.
        unsafe {
            self.keys
                .as_mut_ptr()
                .add(self.moves.len())
                .cast::<[i32; BLOCK]>()
                .write([NO_KEY; BLOCK]);
        }
        self.next = largest;
    }

    /// Takes the best move out of the list, and finds the one after it.
    #[inline(always)]
    fn pick<const BLOCK: usize>(&mut self) -> Move {
        let key = self.next;
        debug_assert!(key != NO_KEY);
        // SAFETY: it is the key of a move of the list.
        let m = unsafe { self.moves.at(index_of(key)) };

        // Taken as unsigned numbers, the differences to the smaller keys are
        // larger than all others. There always is a smaller key, since the
        // last one that is read is NO_KEY.
        //
        // The largest is kept for each of 16 lanes. With a single one LLVM
        // copied the key into every lane by itself.
        let mut largest = [0; 16];
        let mut at = 0;
        loop {
            // SAFETY: `finish` wrote a whole block of NO_KEY behind the last
            // move, so all keys up to the first block that ends with one are
            // initialized and in the array.
            let block = unsafe { &*self.keys.as_ptr().add(at).cast::<[i32; BLOCK]>() };
            for keys in block.as_chunks::<16>().0 {
                for (l, &k) in largest.iter_mut().zip(keys) {
                    *l = u32::max(*l, (k as u32).wrapping_sub(key as u32));
                }
            }
            if block[BLOCK - 1] == NO_KEY {
                break;
            }
            at += BLOCK;
        }
        let largest = largest.into_iter().fold(0, u32::max);
        self.next = largest.wrapping_add(key as u32) as i32;
        m
    }
}

/// What scores the quiet moves 16 at a time, with Ice Lake's AVX-512.
///
/// From rsi-chess, a fork of Stockfish (Viren6, 2026).
#[cfg(use_avx512icl)]
mod by_16 {
    use super::{KEY_SHIFT, NO_KEY, THREAT_VALUE};
    use crate::bitboard::{Bitboard, all_squares};
    use crate::history::AtomicStatsEntry;
    use crate::types::*;
    use std::arch::asm;
    use std::arch::x86_64::*;
    use std::cell::Cell;
    use std::mem::MaybeUninit;

    #[repr(C, align(64))]
    struct Bytes([u8; 64]);

    /// One bit for each type of piece, so that a byte can hold a set of them
    const fn type_bit(pt: PieceType) -> i32 {
        128 >> pt.0
    }

    /// For each type of piece, those that are worth less
    #[repr(C, align(64))]
    struct ByType([i32; 16]);

    static LESSER_TYPES: ByType = {
        let mut types = [0; 16];
        let minor = type_bit(PAWN);
        let rook = minor | type_bit(KNIGHT) | type_bit(BISHOP);
        types[KNIGHT.idx()] = minor;
        types[BISHOP.idx()] = minor;
        types[ROOK.idx()] = rook;
        types[QUEEN.idx()] = rook | type_bit(ROOK);
        ByType(types)
    };

    static WEIGHTS: ByType = ByType(THREAT_VALUE);

    /// The values of a table at the types in the 32-bit lanes.
    #[inline(always)]
    fn by_type(table: &'static ByType, types: __m512i) -> __m512i {
        // SAFETY: the build targets AVX-512, and the table is aligned.
        unsafe { _mm512_permutexvar_epi32(types, _mm512_load_si512(table.0.as_ptr().cast())) }
    }

    /// The bytes of a table by square at the squares in the lowest six bits
    /// of the 32-bit lanes.
    #[inline(always)]
    fn by_square(table: __m512i, squares: __m512i) -> __m512i {
        // SAFETY: the build targets Ice Lake's AVX-512.
        unsafe { _mm512_maskz_permutexvar_epi8(0x1111_1111_1111_1111, squares, table) }
    }

    /// For each square, a byte of the types of pieces whose bitboard, less
    /// what is not in `within`, has it.
    #[inline(always)]
    pub fn types_by_square(
        by_type: &[Cell<Bitboard>; KING.idx() + 1],
        within: Bitboard,
    ) -> __m512i {
        static BY_RANK: Bytes = {
            let mut index = [0; 64];
            let mut i = 0;
            while i < 64 {
                index[i] = (8 * (i % 8) + i / 8) as u8;
                i += 1;
            }
            Bytes(index)
        };
        // SAFETY: the build targets Ice Lake's AVX-512, and the load reads
        // the array.
        unsafe {
            let boards = _mm512_maskz_loadu_epi64(0x7f, by_type.as_ptr().cast());
            let boards = _mm512_and_si512(boards, _mm512_set1_epi64(within.0 as i64));
            let index = _mm512_load_si512(BY_RANK.0.as_ptr().cast());
            let ranks = _mm512_permutexvar_epi8(index, boards);
            // Transposes the 8 by 8 bits of each rank
            _mm512_gf2p8affine_epi64_epi8::<0>(
                _mm512_set1_epi64(0x8040_2010_0804_0201_u64 as i64),
                ranks,
            )
        }
    }

    /// The histories by piece and square summed up, one row of 64 squares for
    /// each type of our pieces. This reads each of their cache lines once,
    /// and all of them at the same time.
    #[repr(C, align(64))]
    pub struct Sums([[MaybeUninit<i32>; SQUARE_NB]; PIECE_TYPE_NB]);

    impl Sums {
        #[inline(always)]
        pub fn new() -> Sums {
            Sums([const { [const { MaybeUninit::uninit() }; SQUARE_NB] }; PIECE_TYPE_NB])
        }

        /// Sums the histories, tables by piece and square of which the row
        /// of our `pt` starts at `row`. The first one counts twice.
        #[inline(always)]
        pub fn set_row<const D0: i32, const D: i32, const N: usize>(
            &mut self,
            pt: PieceType,
            row: usize,
            first: &[AtomicStatsEntry<D0>; N],
            others: [&[AtomicStatsEntry<D>; N]; 5],
        ) {
            assert!(row + SQUARE_NB <= N);
            let to = &mut self.0[pt.idx() & (PIECE_TYPE_NB - 1)];
            for i in [0, 32] {
                // SAFETY: the build targets Ice Lake's AVX-512, the loads
                // read 32 entries of a row, and the stores write 32 values
                // of an aligned one.
                unsafe {
                    let at = row + i;
                    let h0 = load_shared(first.as_ptr().add(at));
                    let [h1, h2, h3, h4, h5] = others.map(|h| load_shared(h.as_ptr().add(at)));

                    let two_one = _mm512_set1_epi32(0x0001_0002);
                    let ones = _mm512_set1_epi16(1);
                    let mut lo = _mm512_madd_epi16(_mm512_unpacklo_epi16(h0, h1), two_one);
                    let mut hi = _mm512_madd_epi16(_mm512_unpackhi_epi16(h0, h1), two_one);
                    lo = _mm512_dpwssd_epi32(lo, _mm512_unpacklo_epi16(h2, h3), ones);
                    hi = _mm512_dpwssd_epi32(hi, _mm512_unpackhi_epi16(h2, h3), ones);
                    lo = _mm512_dpwssd_epi32(lo, _mm512_unpacklo_epi16(h4, h5), ones);
                    hi = _mm512_dpwssd_epi32(hi, _mm512_unpackhi_epi16(h4, h5), ones);

                    let to = to.as_mut_ptr().add(i).cast::<__m512i>();
                    to.write(lo);
                    to.add(1).write(hi);
                }
            }
        }

        /// The place of each square in its row, as the unpack instructions
        /// leave them
        const SLOTS: Bytes = {
            let mut slots = [0; 64];
            let mut s = 0;
            while s < 64 {
                slots[s] = ((s & 35) | ((s & 4) << 2) | ((s & 24) >> 1)) as u8;
                s += 1;
            }
            Bytes(slots)
        };

        /// The sums for pieces of the types and squares in the lanes, whose
        /// rows must be set, and those of lane 0 for type 0.
        #[inline(always)]
        unsafe fn at(&self, types: __m512i, squares: __m512i) -> __m512i {
            static SLOTS: Bytes = Sums::SLOTS;
            // SAFETY: the build targets Ice Lake's AVX-512, and by the caller
            // the values are in rows that are set.
            unsafe {
                let slots = by_square(_mm512_load_si512(SLOTS.0.as_ptr().cast()), squares);
                let cells = lanes(_mm512_or_si512(_mm512_slli_epi32::<6>(types), slots));
                let table = self.0.as_ptr().cast::<i32>();
                let at = |i: usize| *table.add(cells[i] as usize % (SQUARE_NB * PIECE_TYPE_NB));
                _mm512_setr_epi32(
                    at(0),
                    at(1),
                    at(2),
                    at(3),
                    at(4),
                    at(5),
                    at(6),
                    at(7),
                    at(8),
                    at(9),
                    at(10),
                    at(11),
                    at(12),
                    at(13),
                    at(14),
                    at(15),
                )
            }
        }
    }

    /// 32 statistics, of which other threads may write single ones meanwhile:
    /// the load sees each of them either old or new.
    ///
    /// # Safety
    ///
    /// They must lie in one table.
    #[inline(always)]
    unsafe fn load_shared<const D: i32>(from: *const AtomicStatsEntry<D>) -> __m512i {
        let v;
        // SAFETY: the build targets AVX-512, and by the caller. In assembly,
        // as a plain load would be a data race.
        unsafe {
            asm!(
                "vmovdqu64 {v}, zmmword ptr [{from}]",
                v = out(zmm_reg) v,
                from = in(reg) from,
                options(pure, readonly, nostack, preserves_flags),
            );
        }
        v
    }

    #[inline(always)]
    fn lanes(v: __m512i) -> [u32; 16] {
        // SAFETY: both are 64 bytes of integers.
        unsafe { std::mem::transmute(v) }
    }

    /// What a quiet move's score depends on besides the histories.
    pub struct Squares {
        /// The pieces by square
        pub board: __m512i,
        /// The types of enemy pieces that can take on a square
        pub threats: __m512i,
        /// The types of our pieces that would give check from a square
        pub checks: __m512i,
    }

    /// The moves in the lanes, and what they do.
    pub struct Quiets {
        pub values: __m512i,
        /// Those that give check
        pub checking: u16,
    }

    /// The scores, without the bonus for checks, of the first `count` moves
    /// from `moves`, of at most 16.
    ///
    /// # Safety
    ///
    /// The moves must be written, and the rows of their pieces in `sums`.
    #[inline(always)]
    pub unsafe fn score<const DROPS: bool, const THREATS: bool>(
        moves: *const Move,
        valid: u16,
        squares: &Squares,
        sums: &Sums,
        main_history: impl Fn(u16) -> i16,
    ) -> Quiets {
        // SAFETY: the build targets Ice Lake's AVX-512, and by the caller.
        unsafe {
            let m = _mm512_cvtepu16_epi32(_mm256_maskz_loadu_epi16(valid, moves.cast()));
            let from = _mm512_srli_epi32::<6>(m);
            let mut pt = _mm512_and_si512(by_square(squares.board, from), _mm512_set1_epi32(7));
            let mut on_board = valid;
            if DROPS {
                let tag = _mm512_and_si512(m, _mm512_set1_epi32(DROP_MASK as i32));
                let drop = _mm512_cmpeq_epi32_mask(tag, _mm512_set1_epi32(DROP_TAG as i32));
                pt = _mm512_mask_and_epi32(pt, drop, from, _mm512_set1_epi32(7));
                on_board = !drop & valid;
            }

            // histories
            let raw = lanes(m);
            let at = |i: usize| main_history(raw[i] as u16);
            let main = _mm512_cvtepi16_epi32(_mm256_setr_epi16(
                at(0),
                at(1),
                at(2),
                at(3),
                at(4),
                at(5),
                at(6),
                at(7),
                at(8),
                at(9),
                at(10),
                at(11),
                at(12),
                at(13),
                at(14),
                at(15),
            ));
            let mut values = _mm512_add_epi32(sums.at(pt, m), _mm512_slli_epi32::<1>(main));
            if !THREATS {
                return Quiets {
                    values,
                    checking: 0,
                };
            }

            // penalty for moving to a square threatened by a lesser piece
            // or bonus for escaping an attack by a lesser piece.
            let lesser = by_type(&LESSER_TYPES, pt);
            let weight = by_type(&WEIGHTS, pt);
            let into = _mm512_test_epi32_mask(by_square(squares.threats, m), lesser);
            let out_of =
                _mm512_mask_test_epi32_mask(on_board, by_square(squares.threats, from), lesser);
            values = _mm512_mask_sub_epi32(values, into, values, weight);
            values = _mm512_mask_add_epi32(values, out_of, values, weight);

            let bit = _mm512_srlv_epi32(_mm512_set1_epi32(type_bit(NO_PIECE_TYPE)), pt);
            Quiets {
                values,
                checking: _mm512_mask_test_epi32_mask(valid, by_square(squares.checks, m), bit),
            }
        }
    }

    /// The keys of the valid moves with these scores, the first of which has
    /// `index` in the list, and NO_KEY in the other lanes.
    #[inline(always)]
    pub fn keys(values: __m512i, index: usize, valid: u16) -> __m512i {
        // SAFETY: the build targets AVX-512.
        unsafe {
            let lanes = _mm512_cvtepu8_epi32(_mm512_castsi512_si128(all_squares()));
            let index = _mm512_add_epi32(lanes, _mm512_set1_epi32(index as i32));
            let scaled = _mm512_slli_epi32::<KEY_SHIFT>(values);
            _mm512_mask_sub_epi32(_mm512_set1_epi32(NO_KEY), valid, scaled, index)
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
pub struct MovePicker {
    // Hot control fields first so accesses use 1-byte displacements instead of
    // crossing the lists.
    threshold: i32,
    depth: Depth,
    ply: i32,
    tt_move: Move,
    stage: Stage,
    first_stage: Stage,
    skip_quiets: bool,
    bad_captures_len: u16,
    next_bad_capture: u16,
    /// Where the last quiet moves start, which are not ordered, see
    /// `next_quiet`
    unordered: u16,
    next_unordered: u16,
    /// Which continuation histories the plies before this one have. Only
    /// their numbers, as half of the nodes never come to score quiet moves.
    continuation: [u16; 6],
    list: KeyedMoves,
    bad_captures: [MaybeUninit<Move>; MOVE_LIST_SIZE],
}

impl MovePicker {
    /// A move picker for the main search and for the quiescence search.
    #[inline(always)]
    pub fn new(
        pos: &Position<impl Variant>,
        ttm: Move,
        d: Depth,
        ch: [u16; 6],
        pl: i32,
    ) -> MovePicker {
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
    pub fn new_probcut(pos: &Position<impl Variant>, ttm: Move, th: i32) -> MovePicker {
        debug_assert!(pos.checkers().is_empty());

        let stage = if ttm != Move::none() && pos.capture_stage(ttm) && pos.legal(ttm) {
            Stage::Tt
        } else {
            Stage::InitFirst
        };

        // Without quiet moves, the ply only tells `init_captures` that this
        // is not the root, where it keeps Atomic's equivalent promotions.
        MovePicker::with(stage, Stage::Probcut, ttm, 0, th, [0; 6], 1)
    }

    #[inline(always)]
    fn with(
        stage: Stage,
        first_stage: Stage,
        tt_move: Move,
        depth: Depth,
        threshold: i32,
        continuation: [u16; 6],
        ply: i32,
    ) -> MovePicker {
        MovePicker {
            threshold,
            depth,
            ply,
            tt_move,
            stage,
            first_stage,
            skip_quiets: false,
            bad_captures_len: 0,
            next_bad_capture: 0,
            unordered: u16::MAX,
            next_unordered: 0,
            continuation,
            list: KeyedMoves {
                next: NO_KEY,
                keys: [const { MaybeUninit::uninit() }; MOVE_LIST_SIZE + QUIET_BLOCK],
                moves: Moves::new(),
            },
            bad_captures: [const { MaybeUninit::uninit() }; MOVE_LIST_SIZE],
        }
    }

    // What next_move() calls is not inlined into it, so that it stays small
    // enough to be inlined into the search itself, where the CPU predicts the
    // jump to the current stage much better.

    /// Generates the captures, or the evasions, and assigns a numerical value
    /// to each. Captures are ordered by Most Valuable Victim (MVV),
    /// preferring captures with a good history.
    ///
    /// Atomic's captures are ordered by what their blast explodes, where
    /// Atomic-Stockfish's are by the piece taken, so the threshold between
    /// good and bad captures follows the blast too.
    #[inline(always)]
    fn init_first<const T: GenType, V: Variant>(
        &mut self,
        pos: &Position<V>,
        h: &WorkerHistories,
        shared: &SharedHistories,
    ) {
        const { assert!(T == CAPTURES || T == EVASIONS, "Wrong type") };

        let list = &mut self.list;
        pos.generate::<T>(&mut list.moves);
        let generated = list.moves.len();

        let threats = if T == CAPTURES && generated != 0 {
            pos.capture_history_threats()
        } else {
            Bitboard::EMPTY
        };
        let main_history = &h.main_history[pos.side_to_move().idx()];
        let ch0 = shared.continuation(self.continuation[0]);

        // In Atomic a capture is worth what its blast explodes, and a queen
        // promotion that captures nothing, nothing.
        let blast_value = |m: Move| {
            if pos.capture(m) {
                pos.atomic_blast_value(m)
            } else {
                0
            }
        };

        let mut n = 0;
        let mut largest = NO_KEY;
        for i in 0..generated {
            // SAFETY: the generator wrote `generated` moves.
            let m = unsafe { list.moves.at(i) };
            let to = m.to_sq();
            let captured_piece = pos.piece_on(to);

            // In Atomic the four promotions by capture on the same squares
            // explode into one position. The root keeps them apart, for
            // `searchmoves` and MultiPV. Below it only the queen's is picked,
            // or none if the hash move, picked before, is any of the four.
            if V::ATOMIC
                && self.ply > 0
                && m.type_of() == PROMOTION
                && captured_piece.is_some()
                && (m.promotion_type() != QUEEN
                    || (self.tt_move.type_of() == PROMOTION
                        && m.from_sq() == self.tt_move.from_sq()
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
            } else if pos.capture_stage(m) {
                // Above every quiet evasion
                (1 << 20)
                    + if V::ATOMIC {
                        blast_value(m)
                    } else {
                        captured_piece.value()
                    }
            } else {
                main_history[m.raw() as usize].get()
                    + ch0[piece_to_index(pos.moved_piece(m), to)].get()
            };

            let key = make_key(value, n);
            largest = largest.max(key);
            list.set_key(n, key);
            if V::ATOMIC {
                list.moves.set(n, m);
            }
            n += 1;
        }
        // SAFETY: the first `n` are written.
        unsafe { list.moves.set_len(n) };
        list.finish::<CAPTURE_BLOCK>(largest);
    }

    /// Requests the histories that score the quiet moves: a row of 64
    /// squares for each type of our pieces in every table.
    #[inline(always)]
    fn prefetch_history_rows<V: Variant>(&self, pos: &Position<V>, shared: &SharedHistories) {
        let us = pos.side_to_move();
        let pawn_entry = shared.pawn_entry(pos);
        let [ch0, ch1, ch2, ch3, _, ch5] = self.continuation.map(|i| shared.continuation(i));
        for pt in [PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING] {
            // For a type that we do not have, those of the king once more:
            // this needs no branch.
            let pt = if pos.pieces_cpt(us, pt).any() {
                pt
            } else {
                KING
            };
            let row = piece_to_index(make_piece(us, pt), Square(0));
            for i in [row, row + 32] {
                prefetch(&pawn_entry[i]);
                for ch in [ch0, ch1, ch2, ch3, ch5] {
                    prefetch(&ch[i]);
                }
            }
        }
    }

    #[inline(never)]
    fn init_captures(
        &mut self,
        pos: &Position<impl Variant>,
        h: &WorkerHistories,
        shared: &SharedHistories,
    ) {
        // The quiet moves come next, unless a capture is good enough.
        if self.first_stage == Stage::GoodCapture {
            self.prefetch_history_rows(pos, shared);
        }
        self.init_first::<CAPTURES, _>(pos, h, shared);
    }

    #[inline(never)]
    fn init_evasions(
        &mut self,
        pos: &Position<impl Variant>,
        h: &WorkerHistories,
        shared: &SharedHistories,
    ) {
        self.init_first::<EVASIONS, _>(pos, h, shared);
    }

    /// Generates the quiet moves and scores them with the history tables.
    #[inline(never)]
    fn init_quiets<V: Variant>(
        &mut self,
        pos: &Position<V>,
        h: &WorkerHistories,
        shared: &SharedHistories,
    ) {
        self.list.moves.clear();
        let mut largest = self.score_quiets(pos, h, shared);

        if self.ply < LOW_PLY_HISTORY_SIZE as i32 {
            let ply = self.ply as usize;
            let (low_ply_history, mul) = (&h.low_ply_history[ply], LPH_MUL[ply]);
            largest = NO_KEY;
            for i in 0..self.list.moves.len() {
                // SAFETY: `score_quiets` wrote every move and its key.
                let (m, key) = unsafe { (self.list.moves.at(i), self.list.key(i)) };
                let bonus = scale_low_ply_history(low_ply_history[m.raw() as usize].get(), mul);
                let key = key + KEY_SCALE * bonus;
                largest = largest.max(key);
                self.list.set_key(i, key);
            }
        }

        self.list.finish::<QUIET_BLOCK>(largest);
    }

    /// Generates the quiet moves and scores them with the histories, all
    /// moves of a piece together. Returns the largest key.
    #[cfg(not(use_avx512icl))]
    #[inline(always)]
    fn score_quiets<V: Variant>(
        &mut self,
        pos: &Position<V>,
        h: &WorkerHistories,
        shared: &SharedHistories,
    ) -> i32 {
        use crate::bitboard::square_bb;
        use crate::history::PIECE_TO_NB;
        use crate::movegen::MoveGroups;

        let us = pos.side_to_move();

        let mut groups = MoveGroups::new();
        pos.generate::<QUIETS>(&mut groups);

        let mut threat_by_lesser = [Bitboard::EMPTY; PIECE_TYPE_NB];
        if !V::ANTICHESS {
            let vulnerable = Self::vulnerable(pos);
            let minor = pos.threats_by(PAWN) & vulnerable;
            let rook = ((pos.threats_by(KNIGHT) | pos.threats_by(BISHOP)) & vulnerable) | minor;
            threat_by_lesser[KNIGHT.idx()] = minor;
            threat_by_lesser[BISHOP.idx()] = minor;
            threat_by_lesser[ROOK.idx()] = rook;
            threat_by_lesser[QUEEN.idx()] = (pos.threats_by(ROOK) & vulnerable) | rook;
        }

        let main_history = &h.main_history[us.idx()];
        // Six tables by piece and square, all read at the same place
        let pawn_entry = shared.pawn_entry(pos);
        let [ch0, ch1, ch2, ch3, _, ch5] = self.continuation.map(|i| shared.continuation(i));

        let list = &mut self.list;
        let mut n = 0;
        let mut largest = NO_KEY;
        for group in groups.iter() {
            let start = n;
            let pt = group.pt;
            let row = piece_to_index(make_piece(us, pt), Square(0));

            // penalty for moving to a square threatened by a lesser piece
            // or bonus for escaping an attack by a lesser piece.
            let lesser = threat_by_lesser[pt.idx() & 7];
            let weight = THREAT_VALUE[pt.idx() & 7];
            let escape = weight * (lesser & group.from).any() as i32;
            let threats = [escape, escape - weight];

            for to in group.targets {
                let m = group.to(to);
                let idx = (row + to.idx()) % PIECE_TO_NB;

                // histories
                let mut value = 2 * main_history[m.raw() as usize].get();
                value += 2 * pawn_entry[idx].get();
                value += ch0[idx].get();
                value += ch1[idx].get();
                value += ch2[idx].get();
                value += ch3[idx].get();
                value += ch5[idx].get();
                if !V::ANTICHESS {
                    value += threats[lesser.has(to) as usize];
                }

                let key = make_key(value, n);
                largest = largest.max(key);
                list.set_key(n, key);
                list.moves.set(n, m);
                n += 1;
            }

            // Bonus for checks. There are few of them, so they are looked
            // for afterwards: the targets below its square tell the place of
            // a move.
            if !V::ANTICHESS {
                for to in group.targets & pos.check_squares(pt) {
                    let below = Bitboard(square_bb(to).0 - 1);
                    let i = start + (group.targets & below).popcount() as usize;
                    if pos.see_ge(group.to(to), -75) {
                        // SAFETY: the loop above wrote the group's keys.
                        let key = unsafe { list.key(i) } + KEY_SCALE * CHECK_BONUS;
                        largest = largest.max(key);
                        list.set_key(i, key);
                    }
                }
            }
        }
        // SAFETY: the first `n` are written.
        unsafe { list.moves.set_len(n) };
        largest
    }

    /// Generates the quiet moves and scores them with the histories, 16 at a
    /// time. Returns the largest key.
    #[cfg(use_avx512icl)]
    #[inline(always)]
    fn score_quiets<V: Variant>(
        &mut self,
        pos: &Position<V>,
        h: &WorkerHistories,
        shared: &SharedHistories,
    ) -> i32 {
        use std::arch::x86_64::*;

        let us = pos.side_to_move();
        let main_history = |raw: u16| h.main_history[us.idx()][raw as usize].get() as i16;
        let pawn_entry = shared.pawn_entry(pos);
        let [ch0, ch1, ch2, ch3, _, ch5] = self.continuation.map(|i| shared.continuation(i));

        let mut sums = by_16::Sums::new();
        for pt in [PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING] {
            if pos.pieces_cpt(us, pt).any() || (V::CRAZYHOUSE && pos.hand_count(us, pt) > 0) {
                let row = piece_to_index(make_piece(us, pt), Square(0));
                sums.set_row(pt, row, pawn_entry, [ch0, ch1, ch2, ch3, ch5]);
            }
        }

        let list = &mut self.list;
        pos.generate::<QUIETS>(&mut list.moves);
        let len = list.moves.len();

        // SAFETY: the build targets Ice Lake's AVX-512, and the loads read
        // the board and moves of the list, whose pieces' rows are set. The
        // stores write 16 keys from below MOVE_LIST_SIZE, behind which a
        // block of 48 fits.
        unsafe {
            let squares = by_16::Squares {
                board: _mm512_loadu_si512(pos.piece_array().as_ptr().cast()),
                threats: by_16::types_by_square(pos.threats_by_type(), Self::vulnerable(pos)),
                checks: by_16::types_by_square(pos.check_squares_by_type(), Bitboard::ALL),
            };

            let mut largest = _mm512_set1_epi32(NO_KEY);
            for i in (0..len).step_by(16) {
                let valid = _bzhi_u32(0xffff, (len - i).min(16) as u32) as u16;
                let moves = list.moves.as_slice().as_ptr().add(i);
                let quiets = match (V::CRAZYHOUSE, V::ANTICHESS) {
                    (true, _) => {
                        by_16::score::<true, true>(moves, valid, &squares, &sums, main_history)
                    }
                    (_, false) => {
                        by_16::score::<false, true>(moves, valid, &squares, &sums, main_history)
                    }
                    (_, true) => {
                        by_16::score::<false, false>(moves, valid, &squares, &sums, main_history)
                    }
                };

                // bonus for checks
                let mut good = 0u16;
                let mut checking = quiets.checking;
                while checking != 0 {
                    let lane = checking.trailing_zeros();
                    good |= (pos.see_ge(*moves.add(lane as usize), -75) as u16) << lane;
                    checking &= checking - 1;
                }
                let bonus = _mm512_set1_epi32(CHECK_BONUS);
                let values = _mm512_mask_add_epi32(quiets.values, good, quiets.values, bonus);

                let keys = by_16::keys(values, i, valid);
                _mm512_storeu_si512(list.keys.as_mut_ptr().add(i).cast(), keys);
                largest = _mm512_max_epi32(largest, keys);
            }
            _mm512_reduce_max_epi32(largest)
        }
    }

    /// The squares where a lesser enemy piece can take: in Atomic not those
    /// next to the opponent's king, since capturing there explodes their own
    /// king.
    #[inline(always)]
    fn vulnerable<V: Variant>(pos: &Position<V>) -> Bitboard {
        if V::ATOMIC {
            !pos.threats_by(KING)
        } else {
            Bitboard::ALL
        }
    }

    /// Returns the next capture that does not lose material, by its score,
    /// and keeps the others for later. Never returns the TT move, as it was
    /// emitted before.
    #[inline(never)]
    fn next_good_capture<V: Variant>(&mut self, pos: &Position<V>) -> Move {
        while self.list.next != NO_KEY {
            let score = score_of(self.list.next);
            let m = self.list.pick::<CAPTURE_BLOCK>();
            if m != self.tt_move {
                if V::ANTICHESS || pos.see_ge(m, -score / 18) {
                    return m;
                }
                self.bad_captures[self.bad_captures_len as usize & (MOVE_LIST_SIZE - 1)] =
                    MaybeUninit::new(m);
                self.bad_captures_len += 1;
            }
        }
        Move::none()
    }

    /// Returns the next capture or evasion but the TT move.
    #[inline(never)]
    fn next_capture(&mut self) -> Move {
        while self.list.next != NO_KEY {
            let m = self.list.pick::<CAPTURE_BLOCK>();
            if m != self.tt_move {
                return m;
            }
        }
        Move::none()
    }

    /// Returns the next capture good enough for ProbCut but the TT move.
    #[inline(never)]
    fn next_probcut<V: Variant>(&mut self, pos: &Position<V>) -> Move {
        while self.list.next != NO_KEY {
            let m = self.list.pick::<CAPTURE_BLOCK>();
            if m != self.tt_move && pos.see_ge(m, self.threshold) {
                return m;
            }
        }
        Move::none()
    }

    /// Returns the next one of the good or of the bad quiet moves, those with
    /// a score above GOOD_QUIET_THRESHOLD and the others, but the TT move.
    #[inline(never)]
    fn next_quiet(&mut self, good: bool) -> Move {
        // Moves with at least this score are picked in descending order,
        // those below it are not ordered.
        let limit = -3560 * self.depth;
        let least = if good {
            limit.max(GOOD_QUIET_THRESHOLD + 1)
        } else {
            limit
        };

        // The keys of the scores below `least` are at most this.
        let bound = KEY_SCALE * (least - 1);
        while self.list.next > bound {
            let m = self.list.pick::<QUIET_BLOCK>();
            if m != self.tt_move {
                return m;
            }
        }

        if (good && limit <= GOOD_QUIET_THRESHOLD) || self.list.next == NO_KEY {
            return Move::none();
        }

        self.next_unordered_quiet(good)
    }

    /// Returns the next one of the quiet moves that are not ordered.
    // Kept apart with its stack space, as few nodes come to these moves.
    #[inline(never)]
    fn next_unordered_quiet(&mut self, good: bool) -> Move {
        let len = self.list.moves.len();

        // Every move that has been picked makes room for the first one that
        // has not. This is only to keep the others in the order in which
        // Stockfish's partial insertion sort leaves them.
        if self.unordered == u16::MAX {
            // First look for the gaps, without a branch, as it can't be
            // predicted where they are.
            let mut gaps = ValueList::<u16, MOVE_LIST_SIZE>::new();
            let mut count = 0;
            for i in 0..len {
                gaps.set(count, i as u16);
                // SAFETY: every move has its key.
                count += (unsafe { self.list.key(i) } > self.list.next) as usize;
            }
            for i in 0..count {
                // SAFETY: the loop above wrote `count` gaps, and every move
                // has its key.
                let (gap, m, key) =
                    unsafe { (gaps.at(i), self.list.moves.at(i), self.list.key(i)) };
                self.list.moves.set(gap as usize, m);
                self.list.set_key(gap as usize, key);
            }
            self.unordered = count as u16;
            self.next_unordered = count as u16;
        }

        while (self.next_unordered as usize) < len {
            let i = self.next_unordered as usize;
            self.next_unordered += 1;
            // SAFETY: every move has its key.
            let (m, key) = unsafe { (self.list.moves.at(i), self.list.key(i)) };
            if (score_of(key) > GOOD_QUIET_THRESHOLD) == good && m != self.tt_move {
                return m;
            }
        }

        // Once more for the bad ones
        self.next_unordered = self.unordered;
        Move::none()
    }

    /// This is the most important method of the MovePicker class. We emit
    /// one new legal move on every call until there are no more moves left,
    /// picking the move with the highest score from a list of generated
    /// moves.
    #[inline(always)]
    pub fn next_move<V: Variant>(
        &mut self,
        pos: &Position<V>,
        h: &WorkerHistories,
        shared: &SharedHistories,
    ) -> Move {
        loop {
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
                }

                Stage::GoodCapture => {
                    let m = self.next_good_capture(pos);
                    if m != Move::none() {
                        return m;
                    }
                    // In Antichess a side that can capture must.
                    self.skip_quiets |= V::ANTICHESS && !self.list.moves.is_empty();
                    if !self.skip_quiets {
                        self.init_quiets(pos, h, shared);
                    }
                    self.stage = Stage::GoodQuiet;
                }

                Stage::GoodQuiet => {
                    if !self.skip_quiets {
                        let m = self.next_quiet(true);
                        if m != Move::none() {
                            return m;
                        }
                    }
                    self.stage = Stage::BadCapture;
                }

                Stage::BadCapture => {
                    if self.next_bad_capture < self.bad_captures_len {
                        let i = self.next_bad_capture as usize & (MOVE_LIST_SIZE - 1);
                        self.next_bad_capture += 1;
                        // SAFETY: the first `bad_captures_len` were written.
                        return unsafe { self.bad_captures[i].assume_init() };
                    }
                    self.stage = Stage::BadQuiet;
                }

                Stage::BadQuiet => {
                    return if self.skip_quiets {
                        Move::none()
                    } else {
                        self.next_quiet(false)
                    };
                }

                Stage::Qsearch | Stage::Evasion => return self.next_capture(),
                Stage::Probcut => return self.next_probcut(pos),
            }
        }
    }

    /// Leaves out the quiet moves not picked yet.
    #[inline(always)]
    pub fn skip_quiet_moves(&mut self) {
        self.skip_quiets = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::{ALL, MoveList};
    use crate::uci::{move_to_uci, to_move};
    use crate::variant::{Antichess, Atomic, Chess, Crazyhouse, ThreeCheck};

    #[test]
    fn atomic_captures_are_ordered_by_their_blast() {
        // Bxb7 takes a rook, but bxc5 explodes the queen next to the pawn.
        let fen = "7k/1r6/3q4/2p5/1P6/8/6B1/4K3 w - - 0 1";
        let shared = SharedHistories::new(1);
        let h = WorkerHistories::new();
        let ch = [0; 6];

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
        let ch = [0; 6];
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
            let mp = MovePicker::new_probcut(&pos, ttm, 0);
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

    /// The quiet moves of a position and their scores, in the order of
    /// generation.
    fn quiet_scores<V: Variant>(
        pos: &Position<V>,
        h: &WorkerHistories,
        shared: &SharedHistories,
        ch: [u16; 6],
        ply: i32,
    ) -> Vec<(Move, i32)> {
        let mut mp = MovePicker::new(pos, Move::none(), 4, ch, ply);
        mp.init_quiets(pos, h, shared);
        let list = &mp.list;
        let scores: Vec<_> = (0..list.moves.len())
            .map(|i| {
                // SAFETY: every move of the list has its key.
                let (m, key) = unsafe { (list.moves.at(i), list.key(i)) };
                assert_eq!(index_of(key), i);
                (m, score_of(key))
            })
            .collect();
        let best = scores.iter().map(|s| s.1).max();
        assert_eq!((list.next != NO_KEY).then(|| score_of(list.next)), best);
        scores
    }

    #[test]
    fn atomic_quiets_ignore_lesser_threats_next_to_enemy_king() {
        fn score<V: Variant>(fen: &str, uci: &str) -> i32 {
            let shared = SharedHistories::new(1);
            let h = WorkerHistories::new();
            let pos = Position::<V>::from_fen(fen, false).unwrap();
            quiet_scores(&pos, &h, &shared, [0; 6], 0)
                .into_iter()
                .find(|&(m, _)| move_to_uci(m, false) == uci)
                .unwrap()
                .1
        }

        // Black's pawn on e7 attacks d6 and f6; f6 is adjacent to Black's king
        // on g7, so in Atomic Black cannot capture there and Rf6 is not
        // penalized into bad quiets, whereas Rd6 still is.
        let fen = "8/4p1k1/2R5/8/8/8/8/4K3 w - - 0 1";
        let rook = 20 * PIECE_VALUE[ROOK.idx()];
        assert_eq!(score::<Atomic>(fen, "c6f6"), 0);
        assert_eq!(score::<Atomic>(fen, "c6d6"), -rook);
        assert_eq!(score::<Chess>(fen, "c6f6"), -rook);
        assert_eq!(score::<Chess>(fen, "c6d6"), -rook);

        // Escaping a minor-attacked square next to Black's king (f6, next to g7)
        // must not earn a false rook-escape bonus in Atomic, while Chess keeps it.
        let fen = "8/6k1/5R2/8/4n3/8/8/4K3 w - - 0 1";
        assert_eq!(score::<Atomic>(fen, "f6f5"), 0);
        assert_eq!(score::<Chess>(fen, "f6f5"), rook);

        // Moving a queen onto a rook-attacked square next to Black's king (f6,
        // next to g7) must not take the -20 * QUEEN_VALUE penalty in Atomic.
        let fen = "8/6k1/2Q5/8/8/8/5r2/K7 w - - 0 1";
        assert_eq!(score::<Atomic>(fen, "c6f6"), CHECK_BONUS);
        assert_eq!(score::<Chess>(fen, "c6f6"), -20 * PIECE_VALUE[QUEEN.idx()]);
    }

    /// The scores move by move, as Stockfish computes them.
    fn plain_scores<V: Variant>(
        pos: &Position<V>,
        h: &WorkerHistories,
        shared: &SharedHistories,
        ch: [u16; 6],
        ply: i32,
    ) -> Vec<(Move, i32)> {
        let us = pos.side_to_move();
        let taken_by = |types: &[PieceType], s: Square| {
            let safe = V::ATOMIC && pos.threats_by(KING).has(s);
            !safe && types.iter().any(|&pt| pos.threats_by(pt).has(s))
        };
        let score = |&m: &Move| {
            let (pc, to) = (pos.moved_piece(m), m.to_sq());
            let pt = pc.type_of();
            let at = piece_to_index(pc, to);
            let mut value = 2 * h.main_history[us.idx()][m.raw() as usize].get();
            value += 2 * shared.pawn_entry(pos)[at].get();
            for i in [0, 1, 2, 3, 5] {
                value += shared.continuation(ch[i])[at].get();
            }
            if !V::ANTICHESS {
                let lesser = match pt {
                    KNIGHT | BISHOP => &[PAWN][..],
                    ROOK => &[PAWN, KNIGHT, BISHOP],
                    QUEEN => &[PAWN, KNIGHT, BISHOP, ROOK],
                    _ => &[],
                };
                let escapes = !(V::CRAZYHOUSE && m.is_drop()) && taken_by(lesser, m.from_sq());
                value +=
                    20 * PIECE_VALUE[pt.idx()] * (escapes as i32 - taken_by(lesser, to) as i32);
                if pos.check_squares(pt).has(to) && pos.see_ge(m, -75) {
                    value += 16384;
                }
            }
            if ply < LOW_PLY_HISTORY_SIZE as i32 {
                let entry = h.low_ply_history[ply as usize][m.raw() as usize].get();
                value += 8 * entry / (1 + ply);
            }
            (m, value)
        };
        MoveList::new::<QUIETS>(pos).iter().map(score).collect()
    }

    /// Scores the quiet moves in random games with random histories.
    fn check_quiet_scores<V: Variant>(fens: &[&str]) {
        let mut rng = crate::misc::Prng::new(20261230);
        let shared = SharedHistories::new(1);
        let mut h = WorkerHistories::new();
        let mut random = |limit: i32| (rng.rand64() % (2 * limit as u64 + 1)) as i32 - limit;
        for entry in h.main_history.iter_mut().flatten() {
            entry.set(random(7183));
        }
        for entry in h.low_ply_history.iter_mut().flatten() {
            entry.set(random(7183));
        }
        let ch = [1, 2, 3, 4, 5, 6];
        for entry in ch.iter().flat_map(|&i| shared.continuation(i)) {
            entry.set(random(30000));
        }

        let mut checks = 0;
        for &fen in fens {
            for _ in 0..3 {
                let mut pos = Position::<V>::from_fen(fen, false).unwrap();
                for ply in 0..60 {
                    if pos.checkers().is_empty() {
                        for entry in shared.pawn_entry(&pos) {
                            entry.set(random(8192));
                        }
                        let ply = ply % 8;
                        let scores = quiet_scores(&pos, &h, &shared, ch, ply);
                        let plain = plain_scores(&pos, &h, &shared, ch, ply);
                        assert_eq!(scores, plain, "{} at ply {ply}", pos.fen());
                        if !V::ANTICHESS {
                            let gives_check = |m: &&(Move, i32)| {
                                let pt = pos.moved_piece(m.0).type_of();
                                pos.check_squares(pt).has(m.0.to_sq())
                            };
                            checks += plain.iter().filter(gives_check).count();
                        }
                    }
                    let moves = MoveList::new::<ALL>(&pos);
                    if moves.is_empty() {
                        break;
                    }
                    let at = random(1 << 20).unsigned_abs() as usize % moves.len();
                    pos.make_move(moves.as_slice()[at], &mut Default::default());
                }
            }
        }
        assert!(V::ANTICHESS || checks > 20, "{checks} checks");
    }

    #[test]
    fn quiet_scores_match_plain_ones() {
        const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        // Pawns about to promote, castling both ways, and open lines
        const OPEN: &str = "r3k2r/1P2qp1P/2n2n2/3b4/3B4/2N2N2/1p2QP1p/R3K2R w KQkq - 0 1";
        check_quiet_scores::<Chess>(&[START, OPEN]);
        check_quiet_scores::<Atomic>(&[START, OPEN]);
        check_quiet_scores::<ThreeCheck>(&[START, OPEN]);
        check_quiet_scores::<Crazyhouse>(&[
            START,
            "r3k2r/1P2qp1P/2n2n2/3b4/3B4/2N2N2/1p2QP1p/R3K2R[QRBNPqrbnp] w KQkq - 0 1",
        ]);
        check_quiet_scores::<Antichess>(&[
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1",
            "8/1P4k1/8/4q3/8/2N5/6p1/8 w - - 0 1",
        ]);
    }

    #[test]
    fn keys_keep_scores_and_indices() {
        let most = (1 << (31 - KEY_SHIFT)) - 2;
        let mut last = NO_KEY;
        for score in [-most, -513, -512, -1, 0, 1, 511, 512, most] {
            for index in (0..MOVE_LIST_SIZE).rev() {
                let key = make_key(score, index);
                assert_eq!((score_of(key), index_of(key)), (score, index));
                assert!(key > last);
                last = key;
            }
        }
    }

    /// The numbers, from 1, of the moves with these scores in the order in
    /// which the picker hands them out, less that of the TT move.
    fn picked(values: &[i32], depth: Depth, tt: u16, captures: bool) -> Vec<u16> {
        let stage = Stage::GoodQuiet;
        let mut mp = MovePicker::with(stage, stage, Move(tt), depth, 0, [0; 6], 10);
        let mut largest = NO_KEY;
        for (i, &value) in values.iter().enumerate() {
            mp.list.moves.push(Move(i as u16 + 1));
            mp.list.set_key(i, make_key(value, i));
            largest = largest.max(make_key(value, i));
        }
        let mut order = Vec::new();
        let mut take_all = |mp: &mut MovePicker, next: fn(&mut MovePicker) -> Move| {
            while let m = next(mp)
                && m != Move::none()
            {
                order.push(m.0);
            }
        };
        if captures {
            mp.list.finish::<CAPTURE_BLOCK>(largest);
            take_all(&mut mp, |mp| mp.next_capture());
        } else {
            mp.list.finish::<QUIET_BLOCK>(largest);
            take_all(&mut mp, |mp| mp.next_quiet(true));
            take_all(&mut mp, |mp| mp.next_quiet(false));
        }
        order
    }

    /// The same order by Stockfish's partial insertion sort.
    fn sorted(values: &[i32], depth: Depth, tt: u16, captures: bool) -> Vec<u16> {
        let limit = if captures { i32::MIN } else { -3560 * depth };
        let mut moves: Vec<(u16, i32)> = (1..).zip(values.iter().copied()).collect();
        let mut sorted_end = 0;
        for p in 0..moves.len() {
            if moves[p].1 >= limit {
                let tmp = moves[p];
                moves[p] = moves[sorted_end];
                let mut q = sorted_end;
                sorted_end += 1;
                while q != 0 && moves[q - 1].1 < tmp.1 {
                    moves[q] = moves[q - 1];
                    q -= 1;
                }
                moves[q] = tmp;
            }
        }
        // The bad quiets come after the good ones.
        let (good, bad): (Vec<_>, Vec<_>) = moves
            .into_iter()
            .filter(|m| m.0 != tt)
            .partition(|m| captures || m.1 > GOOD_QUIET_THRESHOLD);
        good.into_iter().chain(bad).map(|m| m.0).collect()
    }

    #[test]
    fn moves_are_picked_in_the_order_of_the_insertion_sort() {
        let mut rng = crate::misc::Prng::new(1070372);
        let mut below = |n: u64| (rng.rand64() % n) as i32;
        let blocks = [15, 16, 17, 47, 48, 49, 95, 96, 97, 462, MOVE_LIST_SIZE];
        for round in 0..4000 {
            let len = *blocks.get(round / 10).unwrap_or(&(below(70) as usize));
            // Few values, so that many moves tie, around the threshold between
            // good and bad ones, or many of them
            let (spread, middle) = [
                (4, GOOD_QUIET_THRESHOLD),
                (40, GOOD_QUIET_THRESHOLD),
                (40_000, GOOD_QUIET_THRESHOLD),
                (600_000, 0),
            ][below(4) as usize];
            let values: Vec<i32> = (0..len)
                .map(|_| middle + below(spread) - spread as i32 / 2)
                .collect();
            let depth = [1 + below(5), 1 + below(100)][below(2) as usize];
            let tt = below(100) as u16;
            for captures in [false, true] {
                assert_eq!(
                    picked(&values, depth, tt, captures),
                    sorted(&values, depth, tt, captures),
                    "{values:?}, depth {depth}, TT move {tt}, captures {captures}"
                );
            }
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
