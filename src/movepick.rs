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
    LOW_PLY_HISTORY_SIZE, PieceToHistory, SharedHistories, WorkerHistories, piece_to_index,
};
use crate::movegen::{CAPTURES, EVASIONS, GenType, MOVE_LIST_SIZE, MoveList, QUIETS};
use crate::position::Position;
use crate::types::*;
use crate::variant::Variant;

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

/// Sort moves in descending order up to and including a given limit. The
/// order of moves smaller than the limit is left unspecified.
fn partial_insertion_sort(moves: &mut [ExtMove], limit: i32) {
    const { assert!(size_of::<ExtMove>() == 8) };
    let len = moves.len();
    if len <= 1 {
        return;
    }

    // With AVX-512, the first sixteen moves of the limit are sorted in
    // vectors, and the insertion sort sorts the rest.
    #[cfg(use_avx512)]
    let (sorted_end_idx, start_idx) = MoveSorter::sort_head(moves, limit);
    #[cfg(not(use_avx512))]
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

        MovePicker::with(stage, Stage::Probcut, ttm, 0, th, ch, 0)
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
            threat_by_lesser[PAWN.idx()] = Bitboard::EMPTY;
            threat_by_lesser[KNIGHT.idx()] = pos.threats_by(PAWN);
            threat_by_lesser[BISHOP.idx()] = threat_by_lesser[KNIGHT.idx()];
            threat_by_lesser[ROOK.idx()] =
                pos.threats_by(KNIGHT) | pos.threats_by(BISHOP) | threat_by_lesser[KNIGHT.idx()];
            threat_by_lesser[QUEEN.idx()] = pos.threats_by(ROOK) | threat_by_lesser[ROOK.idx()];
            threat_by_lesser[KING.idx()] = Bitboard::EMPTY;
        }

        let threats = if T == CAPTURES && !ml.is_empty() {
            pos.threats_by(ALL_PIECES)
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

            let value = if T == CAPTURES {
                let to_attacked = threats.has(to) as usize;
                if V::ANTICHESS {
                    h.capture_history[pc.idx()][to.idx()][to_attacked]
                        [captured_piece.type_of().idx()]
                    .get()
                } else if V::ATOMIC {
                    h.capture_history[pc.idx()][to.idx()][to_attacked]
                        [captured_piece.type_of().idx()]
                    .get()
                        + 7 * blast_value(m)
                } else {
                    h.capture_history[pc.idx()][to.idx()][to_attacked]
                        [captured_piece.type_of().idx()]
                    .get()
                        + 7 * captured_piece.value()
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
                    let v = 20 * (escape as i32 - threats.has(to) as i32);
                    value += PIECE_VALUE[pt.idx()] * v;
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
    use crate::uci::move_to_uci;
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

    /// Stockfish's insertion sort, which the vectors of AVX-512 must match.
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
