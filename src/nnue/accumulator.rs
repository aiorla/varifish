//! The accumulators: for each position of the line being searched, the sums
//! of the feature transformer's weights over the active features of each
//! perspective, each brought up to date from another rather than summed
//! anew, and the caches of piece-square sums by king square that full
//! refreshes start from. Chess, Three-check, Crazyhouse and Atomic share
//! them: what a move changes comes from its `MoveRecord`, whose Atomic one
//! adds the pieces a capture explodes, and Atomic's refreshes keep the pawn
//! pairs' sums in caches of their own.
//!
//! A translation into Rust, modified for varifish in 2026, of Stockfish's
//! `nnue/nnue_accumulator.h` and `.cpp`: Stockfish, a UCI chess playing
//! engine derived from Glaurung 2.1, Copyright (C) 2004-2026 The Stockfish
//! developers (see AUTHORS), under the GNU General Public License, version 3
//! or later.

// The functions on accumulations are unsafe for their pointers; the
// operations they call are unsafe only on some platforms.
#![allow(unused_unsafe)]

#[cfg(use_neon)]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use super::architecture::L1;
#[cfg(use_paired_widening_add)]
use super::common::{Aligned, WEIGHT_OFFSET};
use super::common::{ORIENT_TBL, RowLists};
use super::feature_transformer::{FeatureTransformer, OUTPUT_DIMENSIONS};
use super::features::k32h3::{self, K32H3};
use super::features::{full_threats, pp_3wide};
use super::network::Network;
#[cfg(not(use_neon))]
use super::simd::vec_add_16;
#[cfg(not(any(use_neon, use_sse2)))]
use super::simd::vec_load_convert_8_16;
#[cfg(not(any(use_neon, use_paired_widening_add)))]
use super::simd::vec_sub_16;
#[cfg(all(use_sse2, not(use_paired_widening_add)))]
use super::simd::vec_zero;
use super::simd::{LANES, NUM_REGS, TILE_HEIGHT, VecT, vec_load, vec_store};
#[cfg(use_paired_widening_add)]
use super::simd::{vec_broadcast_32, vec_maddubs_16, vec_set_16};
#[cfg(use_sse2)]
use super::simd::{vec_unpackhi_8, vec_unpacklo_8};
use crate::bitboard::{Bitboard, square_bb};
use crate::memory::LargePageBox;
use crate::misc::prefetch;
use crate::position::Position;
use crate::types::*;

const DIMENSIONS: usize = OUTPUT_DIMENSIONS;

/// What a state of the stack records of the move to its position, which
/// the move fills in through the dirties that `push` returns: chess's moves
/// record `Dirties`, Atomic's more.
pub trait MoveRecord: Send + 'static {
    /// What the move fills in
    type Dirties;

    /// The record of the root, which no move reached.
    fn reset(&mut self);

    /// The key of the position the move led to, or the root's `ROOT_KEY`.
    fn key(&self) -> Key;

    /// Readies the record for a move from `pos`.
    fn push<V: crate::variant::Variant>(&mut self, pos: &Position<V>) -> &mut Self::Dirties;

    /// The piece that moved, the one captured and the one castling or a
    /// promotion added
    fn dirty_piece(&self) -> &DirtyPiece;

    /// Undoes the board piece changes recorded by this move on `pieces` and
    /// `piece_bb`.
    fn undo_move_pieces(&self, pieces: &mut [Piece; SQUARE_NB], piece_bb: &mut Bitboard);

    /// Whether the move changes what every feature of `perspective`
    /// depends on: the square of its king, or the block of its features,
    /// from `block_before` to `block_after`.
    fn requires_refresh(&self, perspective: Color, block_before: usize, block_after: usize)
    -> bool;

    /// Lists the rows of the piece-square features that the move removes
    /// and adds, for a perspective whose king is on `ksq`, of those of a
    /// block at `weights`: the other way round if it is taken back.
    fn list_changed_psq_rows<V: crate::variant::Variant>(
        &self,
        perspective: Color,
        ksq: Square,
        weights: *const i8,
        lists: &mut RowLists,
        take_back: bool,
    );

    /// The same for its threats and pawn pairs, of the rows at `weights`.
    fn list_changed_threat_rows(
        &self,
        perspective: Color,
        ksq: Square,
        weights: *const i8,
        lists: &mut RowLists,
        take_back: bool,
    );
}

/// Chess's moves, Three-check's and Crazyhouse's record the threats and
/// pawn pairs they change.
impl MoveRecord for Dirties {
    type Dirties = Dirties;

    #[inline(always)]
    fn reset(&mut self) {
        self.key = ROOT_KEY;
        self.dirty_piece = DirtyPiece::default();
        self.dirty_threats.clear();
        self.dirty_pawn_pairs = DirtyPawnPairs::default();
    }

    #[inline(always)]
    fn key(&self) -> Key {
        self.key
    }

    #[inline(always)]
    fn push<V: crate::variant::Variant>(&mut self, _pos: &Position<V>) -> &mut Dirties {
        self.dirty_threats.clear();
        self
    }

    #[inline(always)]
    fn dirty_piece(&self) -> &DirtyPiece {
        &self.dirty_piece
    }

    #[inline(always)]
    fn undo_move_pieces(&self, pieces: &mut [Piece; SQUARE_NB], piece_bb: &mut Bitboard) {
        let dp = &self.dirty_piece;
        if dp.to != Square::NONE {
            pieces[dp.to.idx()] = NO_PIECE;
            *piece_bb &= !square_bb(dp.to);
        }
        if dp.add_sq != Square::NONE {
            pieces[dp.add_sq.idx()] = NO_PIECE;
            *piece_bb &= !square_bb(dp.add_sq);
        }
        if dp.remove_sq != Square::NONE {
            pieces[dp.remove_sq.idx()] = dp.remove_pc;
            *piece_bb |= square_bb(dp.remove_sq);
        }
        if dp.from != Square::NONE {
            pieces[dp.from.idx()] = dp.pc;
            *piece_bb |= square_bb(dp.from);
        }
    }

    #[inline(always)]
    fn requires_refresh(
        &self,
        perspective: Color,
        block_before: usize,
        block_after: usize,
    ) -> bool {
        // Threat feature set refreshes require a king move across the
        // center, i.e., a subset of halfka refreshes
        k32h3::requires_refresh(&self.dirty_piece, perspective, block_before, block_after)
    }

    #[inline(always)]
    fn list_changed_psq_rows<V: crate::variant::Variant>(
        &self,
        perspective: Color,
        ksq: Square,
        weights: *const i8,
        lists: &mut RowLists,
        take_back: bool,
    ) {
        let diff = &self.dirty_piece;
        k32h3::list_changed_rows::<V>(perspective, ksq, diff, weights, lists, take_back);
    }

    #[inline(always)]
    fn list_changed_threat_rows(
        &self,
        perspective: Color,
        ksq: Square,
        weights: *const i8,
        lists: &mut RowLists,
        take_back: bool,
    ) {
        let threats = &self.dirty_threats;
        full_threats::list_changed_rows(perspective, ksq, threats, weights, lists, take_back);
        let pairs = &self.dirty_pawn_pairs;
        pp_3wide::list_changed_rows(perspective, ksq, pairs, weights, lists, take_back);
    }
}

/// The root's key in a stack, whatever its position: any but 0, which the
/// accumulations not computed since the stack was reset have.
pub(super) const ROOT_KEY: Key = 1;

/// The result of the affine transformation of a position's input features
/// for both perspectives, the keys of the positions they were computed for,
/// the state of the piece-square blocks before the move to the position,
/// and what the move changed. The block state comes before the record, whose
/// threat lists run to kilobytes, so that an update reads it with the
/// record's first line (after them, Atomic's bench missed the first-level
/// cache 0.4% more).
#[repr(C, align(64))]
pub struct AccumulatorState<R: MoveRecord = Dirties> {
    pub accumulation: [[i16; L1]; COLOR_NB],
    computed_key: [Key; COLOR_NB],
    pub block_before: k32h3::BlockState,
    pub record: R,
}

impl<R: MoveRecord> AccumulatorState<R> {
    /// Whether the accumulation of `c` is that of the state's position. It
    /// may date from an earlier visit: a position often comes back to the
    /// same state, which nothing has used for another in between.
    #[inline(always)]
    pub fn computed(&self, c: Color) -> bool {
        self.computed_key[c.idx()] == self.record.key()
    }

    #[inline(always)]
    fn set_computed(&mut self, c: Color) {
        self.computed_key[c.idx()] = self.record.key();
    }
}

/// AccumulatorCaches provides per-thread accumulator caches, where each
/// cache contains multiple entries for each of the possible king squares.
/// When the accumulator needs to be refreshed, the cached entry is used to
/// more efficiently update the accumulator, instead of rebuilding it from
/// scratch. This idea was first described by Luecx (author of Koivisto) and
/// is commonly referred to as "Finny Tables".
///
/// For each perspective and half of the board its king is on, which orients
/// the pawn pairs, Atomic's refreshes also keep the pairs' sums of the pawns
/// last refreshed there, which a refresh brings up to date with the pairs of
/// the pawns that differ.
pub struct AccumulatorCaches {
    /// The entries by the perspective's piece-square block, then by king
    /// square
    entries: [[[Entry; COLOR_NB]; SQUARE_NB]; K32H3::NUM_BLOCKS],
    pairs: [[PairEntry; 2]; COLOR_NB],
}

#[repr(C, align(64))]
struct Entry {
    accumulation: [i16; L1],
    pieces: [Piece; SQUARE_NB],
    piece_bb: Bitboard,
}

impl Entry {
    /// To initialize a refresh entry, we set all its bitboards empty, so we
    /// put the biases in the accumulation, without any weights on top
    fn clear(&mut self, biases: &[i16; L1]) {
        self.accumulation = *biases;
        self.pieces = [NO_PIECE; SQUARE_NB];
        self.piece_bb = Bitboard(0);
    }
}

/// The sums of the pawn pairs' rows over the pairs of the pawns it holds of
/// each color: no biases, which the piece-square entries hold.
#[repr(C, align(64))]
struct PairEntry {
    accumulation: [i16; L1],
    pawns: [Bitboard; COLOR_NB],
}

impl PairEntry {
    /// An entry of a board without pawns, which make no pairs.
    fn clear(&mut self) {
        self.accumulation = [0; L1];
        self.pawns = [Bitboard(0); COLOR_NB];
    }
}

/// The half of the board, files a to d or e to h, that a king on `ksq` is
/// on, which orients its side's pawn pairs as ORIENT_TBL does.
#[inline(always)]
fn king_half(ksq: Square) -> usize {
    usize::from(ksq.0 & 0b100 != 0)
}

impl AccumulatorCaches {
    pub fn new<const H: u32>(network: &Network<H>) -> LargePageBox<AccumulatorCaches> {
        let mut caches = AccumulatorCaches::empty();
        caches.clear(network);
        caches
    }

    /// Caches of zeros, to be cleared with a network before they are used.
    pub fn empty() -> LargePageBox<AccumulatorCaches> {
        // SAFETY: zero bytes make entries.
        unsafe { LargePageBox::<AccumulatorCaches>::zeroed() }
    }

    pub fn clear<const H: u32>(&mut self, network: &Network<H>) {
        self.clear_with_biases(&network.feature_transformer.biases.0);
    }

    /// Empties the caches with the given feature-transformer biases.
    pub fn clear_with_biases(&mut self, biases: &[i16; L1]) {
        for entries in self.entries.as_flattened_mut() {
            for entry in entries {
                entry.clear(biases);
            }
        }
        for entry in self.pairs.as_flattened_mut() {
            entry.clear();
        }
    }
}

impl AsMut<AccumulatorCaches> for AccumulatorCaches {
    #[inline(always)]
    fn as_mut(&mut self) -> &mut AccumulatorCaches {
        self
    }
}

/// The states of the positions along the line being searched, the root
/// first.
pub struct AccumulatorStack<R: MoveRecord = Dirties> {
    accumulators: [AccumulatorState<R>; MAX_STACK_SIZE],
    size: usize,
    /// The rows of the update at hand: here, not on the program's stack,
    /// every update finds them in the same lines of the cache.
    lists: RowLists,
}

const MAX_STACK_SIZE: usize = MAX_PLY as usize + 1;

impl<R: MoveRecord> AccumulatorStack<R> {
    pub const MAX_SIZE: usize = MAX_STACK_SIZE;

    /// A stack holding only the root.
    pub fn new() -> LargePageBox<AccumulatorStack<R>> {
        // SAFETY: zero bytes make a stack, which reset() then empties.
        let mut stack = unsafe { LargePageBox::<AccumulatorStack<R>>::zeroed() };
        stack.reset();
        stack
    }

    #[inline(always)]
    pub fn latest(&self) -> &AccumulatorState<R> {
        &self.accumulators[self.size - 1]
    }

    /// Empties the stack but for the root, and forgets every accumulation,
    /// as the network may have changed.
    pub fn reset(&mut self) {
        for st in &mut self.accumulators {
            st.computed_key = [0; COLOR_NB];
        }
        self.accumulators[0].record.reset();
        self.size = 1;
    }

    /// Adds the state of the position after a move from `pos`, whose
    /// changes the move records in the dirties returned.
    #[inline(always)]
    pub fn push<V: crate::variant::Variant>(&mut self, pos: &Position<V>) -> &mut R::Dirties {
        debug_assert!(self.size < Self::MAX_SIZE);
        let st = &mut self.accumulators[self.size];
        st.block_before = k32h3::block_state(pos);
        self.size += 1;
        st.record.push(pos)
    }

    #[inline(always)]
    pub fn pop(&mut self) {
        debug_assert!(self.size > 1);
        self.size -= 1;
    }

    /// Brings the latest state up to date for both perspectives.
    pub fn evaluate<V: crate::variant::Variant>(
        &mut self,
        pos: &Position<V>,
        feature_transformer: &FeatureTransformer,
        cache: &mut AccumulatorCaches,
    ) {
        let last_white = self.find_last_usable_accumulator(WHITE, pos);
        let last_black = self.find_last_usable_accumulator(BLACK, pos);

        if self.accumulators[last_white].computed(WHITE)
            && self.accumulators[last_black].computed(BLACK)
        {
            self.forward_update_incremental_both(pos, feature_transformer, last_white, last_black);
        } else {
            self.evaluate_side(WHITE, pos, feature_transformer, cache, last_white);
            self.evaluate_side(BLACK, pos, feature_transformer, cache, last_black);
        }
    }

    fn evaluate_side<V: crate::variant::Variant>(
        &mut self,
        perspective: Color,
        pos: &Position<V>,
        feature_transformer: &FeatureTransformer,
        cache: &mut AccumulatorCaches,
        last_usable_accum: usize,
    ) {
        if self.accumulators[last_usable_accum].computed(perspective)
            || self.try_hybrid_update(
                perspective,
                pos,
                feature_transformer,
                cache,
                last_usable_accum,
            )
        {
            self.forward_update_incremental(
                perspective,
                pos,
                feature_transformer,
                last_usable_accum,
            );
        } else {
            update_accumulator_refresh_cache(
                perspective,
                feature_transformer,
                pos,
                &mut self.accumulators[self.size - 1],
                cache,
                &mut self.lists,
            );
            self.backward_update_incremental(
                perspective,
                pos,
                feature_transformer,
                last_usable_accum,
            );
        }
    }

    /// Updates accumulator for a king move or a block change, and also updates
    /// the accumulator cache for the old and new king position and block.
    fn try_hybrid_update<V: crate::variant::Variant>(
        &mut self,
        perspective: Color,
        pos: &Position<V>,
        feature_transformer: &FeatureTransformer,
        cache: &mut AccumulatorCaches,
        idx: usize,
    ) -> bool {
        const MIN_PC_COUNT_HYBRID: i32 = 15;

        if idx == 0 || pos.count_both(ALL_PIECES) < MIN_PC_COUNT_HYBRID {
            return false;
        }

        let p = perspective.idx();
        let dirty_piece = *self.accumulators[idx].record.dirty_piece();
        let ksq = pos.king_square(perspective);
        let psq_block = k32h3::block_of(pos, perspective);
        let old_ksq = if dirty_piece.pc == make_piece(perspective, KING) {
            dirty_piece.from
        } else {
            ksq
        };
        let old_block = usize::from(self.accumulators[idx].block_before[p]);

        if ((old_ksq.0 ^ ksq.0) & FILE_E) != 0 || (old_ksq == ksq && old_block == psq_block) {
            return false;
        }

        if !self.accumulators[idx - 1].computed(perspective) {
            let begin = self.find_last_usable_accumulator_from(perspective, old_block, idx - 1);

            if !self.accumulators[begin].computed(perspective) {
                return false;
            }

            self.forward_update_incremental_range::<V>(
                perspective,
                old_ksq,
                old_block,
                feature_transformer,
                begin,
                idx,
            );
        }

        let mut pieces = *pos.piece_array();
        let mut piece_bb = pos.pieces();

        for i in (idx + 1..self.size).rev() {
            self.accumulators[i]
                .record
                .undo_move_pieces(&mut pieces, &mut piece_bb);
        }

        debug_assert!(self.accumulators[idx - 1].computed(perspective));
        debug_assert!(!self.accumulators[idx].computed(perspective));
        #[cfg(test)]
        count_update(2);

        let mut previous_pieces = pieces; // copies 64 bytes!
        let mut previous_piece_bb = piece_bb;
        self.accumulators[idx]
            .record
            .undo_move_pieces(&mut previous_pieces, &mut previous_piece_bb);

        let (old_entry, new_entry) = if old_block == psq_block {
            let [old_sq, new_sq] = cache.entries[psq_block]
                .get_disjoint_mut([old_ksq.idx(), ksq.idx()])
                .expect("same block implies distinct king squares");
            (&mut old_sq[p], &mut new_sq[p])
        } else {
            let [old_blk, new_blk] = cache
                .entries
                .get_disjoint_mut([old_block, psq_block])
                .expect("distinct blocks");
            (&mut old_blk[old_ksq.idx()][p], &mut new_blk[ksq.idx()][p])
        };
        update_cache_entry(
            old_entry,
            perspective,
            old_ksq,
            &previous_pieces,
            previous_piece_bb,
            feature_transformer.psq_weights(old_block),
            &mut self.lists,
        );
        update_cache_entry(
            new_entry,
            perspective,
            ksq,
            &pieces,
            piece_bb,
            feature_transformer.psq_weights(psq_block),
            &mut self.lists,
        );

        // Changing the threats and pp features of the old accumulator gives
        // all the threats and pp weights that we need
        let (target, computed) = target_and_source(&mut self.accumulators, idx, idx - 1);
        let to_acc = &mut target.accumulation[p];
        let lists = &mut self.lists;
        lists.clear();
        target.record.list_changed_threat_rows(
            perspective,
            ksq,
            feature_transformer.threat_and_pp_weights().as_ptr(),
            lists,
            false,
        );
        // SAFETY: two accumulations, and rows of the weights.
        unsafe {
            update_accumulator(
                computed.accumulation[p].as_ptr(),
                to_acc.as_mut_ptr(),
                lists,
            );
        }

        // But it has a whole bunch of psq weights for the wrong king bucket
        // or block, which we need to replace, with the help of the cached
        // psq accumulations of both
        exchange_psq(to_acc, &old_entry.accumulation, &new_entry.accumulation);

        target.set_computed(perspective);

        true
    }

    /// Find the earliest usable accumulator, this can either be a computed
    /// accumulator or the accumulator state just after a change that
    /// requires full refresh.
    fn find_last_usable_accumulator<V: crate::variant::Variant>(
        &self,
        perspective: Color,
        pos: &Position<V>,
    ) -> usize {
        self.find_last_usable_accumulator_from(
            perspective,
            k32h3::block_of(pos, perspective),
            self.size - 1,
        )
    }

    fn find_last_usable_accumulator_from(
        &self,
        perspective: Color,
        psq_block: usize,
        idx: usize,
    ) -> usize {
        // All traversed states must use the same block.
        for curr_idx in (1..=idx).rev() {
            let state = &self.accumulators[curr_idx];
            if state.computed(perspective) {
                return curr_idx;
            }

            let before = usize::from(state.block_before[perspective.idx()]);
            if state
                .record
                .requires_refresh(perspective, before, psq_block)
            {
                return curr_idx;
            }
        }

        0
    }

    fn forward_update_incremental<V: crate::variant::Variant>(
        &mut self,
        perspective: Color,
        pos: &Position<V>,
        feature_transformer: &FeatureTransformer,
        begin: usize,
    ) {
        self.forward_update_incremental_range::<V>(
            perspective,
            pos.king_square(perspective),
            k32h3::block_of(pos, perspective),
            feature_transformer,
            begin,
            self.size,
        );

        debug_assert!(self.latest().computed(perspective));
    }

    fn forward_update_incremental_range<V: crate::variant::Variant>(
        &mut self,
        perspective: Color,
        ksq: Square,
        psq_block: usize,
        feature_transformer: &FeatureTransformer,
        begin: usize,
        end: usize,
    ) {
        debug_assert!(begin < self.accumulators.len());
        debug_assert!(end <= self.size);
        debug_assert!(self.accumulators[begin].computed(perspective));

        for next in begin + 1..end {
            let (target, computed) = target_and_source(&mut self.accumulators, next, next - 1);
            update_accumulator_incremental::<true, V, R>(
                perspective,
                feature_transformer,
                ksq,
                psq_block,
                target,
                computed,
                &mut self.lists,
            );
        }
    }

    fn backward_update_incremental<V: crate::variant::Variant>(
        &mut self,
        perspective: Color,
        pos: &Position<V>,
        feature_transformer: &FeatureTransformer,
        end: usize,
    ) {
        debug_assert!(end < self.size);
        debug_assert!(self.latest().computed(perspective));

        let ksq = pos.king_square(perspective);
        let psq_block = k32h3::block_of(pos, perspective);

        for next in (end..self.size - 1).rev() {
            let (target, computed) = target_and_source(&mut self.accumulators, next, next + 1);
            update_accumulator_incremental::<false, V, R>(
                perspective,
                feature_transformer,
                ksq,
                psq_block,
                target,
                computed,
                &mut self.lists,
            );
        }

        debug_assert!(self.accumulators[end].computed(perspective));
    }

    fn forward_update_incremental_both<V: crate::variant::Variant>(
        &mut self,
        pos: &Position<V>,
        feature_transformer: &FeatureTransformer,
        white_begin: usize,
        black_begin: usize,
    ) {
        debug_assert!(white_begin < self.size);
        debug_assert!(black_begin < self.size);
        debug_assert!(self.accumulators[white_begin].computed(WHITE));
        debug_assert!(self.accumulators[black_begin].computed(BLACK));

        let ksq = [WHITE, BLACK].map(|c| pos.king_square(c));
        let psq_block = [WHITE, BLACK].map(|c| k32h3::block_of(pos, c));
        let shared_begin = white_begin.max(black_begin);

        // Catch up the lagging perspective, then traverse the common suffix
        // once.
        for next in white_begin + 1..=shared_begin {
            let (target, computed) = target_and_source(&mut self.accumulators, next, next - 1);
            update_accumulator_incremental::<true, V, R>(
                WHITE,
                feature_transformer,
                ksq[WHITE.idx()],
                psq_block[WHITE.idx()],
                target,
                computed,
                &mut self.lists,
            );
        }
        for next in black_begin + 1..=shared_begin {
            let (target, computed) = target_and_source(&mut self.accumulators, next, next - 1);
            update_accumulator_incremental::<true, V, R>(
                BLACK,
                feature_transformer,
                ksq[BLACK.idx()],
                psq_block[BLACK.idx()],
                target,
                computed,
                &mut self.lists,
            );
        }

        for next in shared_begin + 1..self.size {
            let (target, computed) = target_and_source(&mut self.accumulators, next, next - 1);
            update_accumulator_incremental_both::<V, R>(
                feature_transformer,
                ksq,
                psq_block,
                target,
                computed,
                &mut self.lists,
            );
        }

        debug_assert!(self.latest().computed(WHITE));
        debug_assert!(self.latest().computed(BLACK));
    }
}

/// The state at `target`, to update, and the one at `source`, to update it
/// from.
#[inline(always)]
fn target_and_source<R: MoveRecord>(
    states: &mut [AccumulatorState<R>],
    target: usize,
    source: usize,
) -> (&mut AccumulatorState<R>, &AccumulatorState<R>) {
    let [target, source] = states
        .get_disjoint_mut([target, source])
        .expect("two states of the stack");
    (target, source)
}

impl<V: crate::variant::Variant, R: MoveRecord<Dirties = V::Dirties>> crate::nnue::Accumulators<V>
    for AccumulatorStack<R>
{
    type Dirties = R::Dirties;

    #[inline(always)]
    fn new() -> LargePageBox<Self> {
        AccumulatorStack::new()
    }

    #[inline(always)]
    fn reset(&mut self) {
        AccumulatorStack::reset(self);
    }

    #[inline(always)]
    fn push(&mut self, pos: &Position<V>) -> &mut R::Dirties {
        AccumulatorStack::push(self, pos)
    }

    #[inline(always)]
    fn pop(&mut self) {
        AccumulatorStack::pop(self);
    }
}

impl<const H: u32> crate::nnue::Caches<Network<H>> for AccumulatorCaches {
    fn new(network: Option<&Network<H>>) -> LargePageBox<Self> {
        match network {
            Some(network) => AccumulatorCaches::new(network),
            None => AccumulatorCaches::empty(),
        }
    }

    fn clear(&mut self, network: &Network<H>) {
        AccumulatorCaches::clear(self, network);
    }
}

// The accumulations are updated a tile at a time, the vectors of each kept
// in registers while every row of weights is applied to it. The functions on
// tiles take the index `j` of the tile's first value, a multiple of
// TILE_HEIGHT below DIMENSIONS, and pointers to accumulations or rows of
// DIMENSIONS values.

const _: () = assert!(DIMENSIONS.is_multiple_of(TILE_HEIGHT));
const _: () = assert!(DIMENSIONS == RowLists::ROW_SIZE);

type Tile = [VecT; NUM_REGS];

#[inline(always)]
unsafe fn load_tile(j: usize, data: *const i16) -> Tile {
    std::array::from_fn(|k| unsafe { vec_load(data.add(j + k * LANES)) })
}

#[inline(always)]
unsafe fn store_tile(j: usize, dest: *mut i16, acc: &Tile) {
    for (k, &value) in acc.iter().enumerate() {
        unsafe { vec_store(dest.add(j + k * LANES), value) };
    }
}

/// Adds (SIGN 1) or subtracts (SIGN -1) the tile of a row that `column`
/// points at.
#[cfg(not(use_paired_widening_add))]
#[inline(always)]
unsafe fn apply_feature_single<const SIGN: i32>(acc: &mut Tile, column: *const i8) {
    const { assert!(SIGN == 1 || SIGN == -1) };

    // A vector of 16 weights widens into two of the accumulators'.
    #[cfg(use_neon)]
    for pair in 0..NUM_REGS / 2 {
        let k = 2 * pair;
        unsafe {
            let weight = vld1q_s8(column.add(k * LANES));
            if SIGN == 1 {
                acc[k] = vaddw_s8(acc[k], vget_low_s8(weight));
                acc[k + 1] = vaddw_high_s8(acc[k + 1], weight);
            } else {
                acc[k] = vsubw_s8(acc[k], vget_low_s8(weight));
                acc[k + 1] = vsubw_high_s8(acc[k + 1], weight);
            }
        }
    }

    // Plain SSE2: one compare gives the sign bytes for both halves
    #[cfg(use_sse2)]
    {
        const { assert!(NUM_REGS.is_multiple_of(2)) };
        unrolled::<{ NUM_REGS / 2 }>(|pair| {
            let k = 2 * pair;
            let weight = unsafe { vec_load(column.add(k * LANES).cast()) };
            let signs = unsafe { _mm_cmpgt_epi8(vec_zero(), weight) };
            let lo = vec_unpacklo_8(weight, signs);
            let hi = vec_unpackhi_8(weight, signs);
            if SIGN == 1 {
                acc[k] = vec_add_16(acc[k], lo);
                acc[k + 1] = vec_add_16(acc[k + 1], hi);
            } else {
                acc[k] = vec_sub_16(acc[k], lo);
                acc[k + 1] = vec_sub_16(acc[k + 1], hi);
            }
        });
    }

    #[cfg(not(any(use_neon, use_sse2)))]
    for (k, acc) in acc.iter_mut().enumerate() {
        let weight = unsafe { vec_load_convert_8_16(column.add(k * LANES)) };
        *acc = if SIGN == 1 {
            vec_add_16(*acc, weight)
        } else {
            vec_sub_16(*acc, weight)
        };
    }
}

/// The signs of the rows `i` and `i + 1` of an update are at MAX_ROWS -
/// removed + i, `removed` the number of rows to subtract, which come first.
/// One byte for each, and both twice: then the load alone spreads them over
/// a vector.
#[cfg(use_paired_widening_add)]
static ROW_SIGNS: Aligned<[i32; 2 * RowLists::MAX_ROWS + 1]> = {
    let mut signs = [0; 2 * RowLists::MAX_ROWS + 1];
    let mut n = 0;
    while n < signs.len() {
        signs[n] = if n + 1 < RowLists::MAX_ROWS {
            -1
        } else if n < RowLists::MAX_ROWS {
            0x01FF_01FF
        } else {
            0x0101_0101
        };
        n += 1;
    }
    Aligned(signs)
};

/// Weights of zero, stored like all others: makes the number of rows even.
#[cfg(use_paired_widening_add)]
static ZERO_ROW: Aligned<[i8; DIMENSIONS]> = Aligned([WEIGHT_OFFSET; DIMENSIONS]);

/// Adds two rows with their signs, one unpack and one maddubs for each half.
/// maddubs wants one unsigned operand, so the weights are stored with an
/// offset of 128.
#[cfg(use_paired_widening_add)]
#[inline(always)]
unsafe fn apply_row_pair(acc: &mut Tile, row0: *const i8, row1: *const i8, signs: VecT) {
    const { assert!(NUM_REGS.is_multiple_of(2)) };
    unrolled::<{ NUM_REGS / 2 }>(|pair| {
        let k = 2 * pair;
        let (w0, w1) = unsafe {
            (
                vec_load(row0.add(k * LANES).cast()),
                vec_load(row1.add(k * LANES).cast()),
            )
        };
        acc[k] = vec_add_16(acc[k], vec_maddubs_16(vec_unpacklo_8(w0, w1), signs));
        acc[k + 1] = vec_add_16(acc[k + 1], vec_maddubs_16(vec_unpackhi_8(w0, w1), signs));
    });
}

/// How many tiles ahead an update requests each row, 0 for none. The
/// hardware prefetcher doesn't keep up with that many rows, so a tile to
/// come of each of them can be requested meanwhile: the next one with AVX2,
/// and with Apple's cores, whose cache lines hold a tile each, the one after
/// it. Rows of only two tiles (AVX-512) get no lead time from prefetches and
/// are faster without.
const TILES_AHEAD: usize = if cfg!(use_avx2) && DIMENSIONS / TILE_HEIGHT > 2 {
    1
} else if cfg!(all(use_neon_dotprod, target_vendor = "apple")) {
    2
} else {
    0
};

/// Requests the tile that comes TILES_AHEAD of the one at `column`.
#[inline(always)]
fn prefetch_ahead(column: *const i8) {
    const LINE: usize = if cfg!(target_vendor = "apple") {
        128
    } else {
        64
    };
    for k in (0..TILE_HEIGHT).step_by(LINE) {
        prefetch(column.wrapping_add(TILES_AHEAD * TILE_HEIGHT + k));
    }
}

/// The rows of an update, with paired widening in pairs, with the signs of
/// each pair and what takes back the offsets of all rows, else those to
/// subtract and those to add.
#[cfg(use_paired_widening_add)]
type Rows<'a> = (&'a [[*const i8; 2]], &'a [[i32; 2]], VecT);
#[cfg(not(use_paired_widening_add))]
type Rows<'a> = (&'a [*const i8], &'a [*const i8]);

/// Adds the rows to the tile `j`, and requests the tiles ahead if AHEAD.
#[inline(always)]
unsafe fn update_tile<const AHEAD: bool>(j: usize, from: *const i16, to: *mut i16, rows: Rows) {
    // SAFETY: the tile lies in the accumulations and in every row.
    unsafe {
        let mut acc = load_tile(j, from);

        #[cfg(use_paired_widening_add)]
        {
            let (pairs, signs, offset) = rows;
            for value in &mut acc {
                *value = vec_add_16(*value, offset);
            }
            for (&[row0, row1], signs) in pairs.iter().zip(signs) {
                if AHEAD {
                    prefetch_ahead(row0.add(j));
                    prefetch_ahead(row1.add(j));
                }
                let signs = vec_broadcast_32(signs[0]);
                apply_row_pair(&mut acc, row0.add(j), row1.add(j), signs);
            }
        }

        #[cfg(not(use_paired_widening_add))]
        {
            let (removed, added) = rows;
            for &row in removed {
                if AHEAD {
                    prefetch_ahead(row.add(j));
                }
                apply_feature_single::<-1>(&mut acc, row.add(j));
            }
            for &row in added {
                if AHEAD {
                    prefetch_ahead(row.add(j));
                }
                apply_feature_single::<1>(&mut acc, row.add(j));
            }
        }

        store_tile(j, to, &acc);
    }
}

/// Calls `f` for each of `0..N`, N at most 16, in a sequence of calls
/// rather than a loop: LLVM leaves the loops over the pairs of an AVX-512
/// tile rolled, which keeps the tile in memory instead of in registers.
#[cfg(use_sse2)]
#[inline(always)]
fn unrolled<const N: usize>(mut f: impl FnMut(usize)) {
    const { assert!(N <= 16) };
    macro_rules! calls {
        ($($k:literal)*) => {
            $(if $k < N {
                f($k);
            })*
        };
    }
    calls!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15);
}

/// Writes the accumulation `from` with the rows listed subtracted and added
/// to `to`, which may be the same one. All changes of accumulations go
/// through this one function: its code is large, and there is nothing to
/// gain from copies for the different kinds of updates, which would push
/// each other and the rest of the search out of the instruction cache.
///
/// # Safety
///
/// `from` and `to` point at accumulations, and every row listed at
/// `RowLists::ROW_SIZE` weights.
#[inline(never)]
pub(super) unsafe fn update_accumulator(from: *const i16, to: *mut i16, lists: &mut RowLists) {
    #[cfg(use_paired_widening_add)]
    let rows = {
        let (removed, pairs) = lists.pairs(ZERO_ROW.0.as_ptr());
        let signs = ROW_SIGNS.0[RowLists::MAX_ROWS - removed..]
            .as_chunks::<2>()
            .0;
        // Takes back what the offsets of 128 of all rows add up to
        let offset = 128 * (2 * removed as i32 - 2 * pairs.len() as i32);
        (pairs, signs, vec_set_16(offset as i16))
    };
    #[cfg(not(use_paired_widening_add))]
    let rows = lists.listed();

    // Behind the last tile lies another row, and lines of it in the cache
    // would only be in the way.
    let ahead = if TILES_AHEAD != 0 {
        DIMENSIONS - TILES_AHEAD * TILE_HEIGHT
    } else {
        0
    };
    for j in (0..ahead).step_by(TILE_HEIGHT) {
        // SAFETY: a tile of the accumulations and of the rows.
        unsafe { update_tile::<true>(j, from, to, rows) };
    }
    for j in (ahead..DIMENSIONS).step_by(TILE_HEIGHT) {
        // SAFETY: as above.
        unsafe { update_tile::<false>(j, from, to, rows) };
    }
}

/// acc += added - removed
fn exchange_psq(acc: &mut [i16; L1], removed: &[i16; L1], added: &[i16; L1]) {
    for ((acc, &removed), &added) in acc.iter_mut().zip(removed).zip(added) {
        *acc = acc.wrapping_add(added).wrapping_sub(removed);
    }
}

/// Updates one perspective from the state before the move, or from the one
/// after it if not FORWARD.
fn update_accumulator_incremental<
    const FORWARD: bool,
    V: crate::variant::Variant,
    R: MoveRecord,
>(
    perspective: Color,
    feature_transformer: &FeatureTransformer,
    ksq: Square,
    psq_block: usize,
    target_state: &mut AccumulatorState<R>,
    computed: &AccumulatorState<R>,
    lists: &mut RowLists,
) {
    let p = perspective.idx();
    debug_assert!(computed.computed(perspective));
    debug_assert!(!target_state.computed(perspective));
    #[cfg(test)]
    count_update(0);

    let record = if FORWARD {
        &target_state.record
    } else {
        &computed.record
    };
    let psq_weights = feature_transformer.psq_weights(psq_block).as_ptr();
    let thr_weights = feature_transformer.threat_and_pp_weights().as_ptr();

    lists.clear();
    record.list_changed_psq_rows::<V>(perspective, ksq, psq_weights, lists, !FORWARD);
    record.list_changed_threat_rows(perspective, ksq, thr_weights, lists, !FORWARD);

    // SAFETY: two accumulations, and rows of the weights.
    unsafe {
        update_accumulator(
            computed.accumulation[p].as_ptr(),
            target_state.accumulation[p].as_mut_ptr(),
            lists,
        );
    }

    target_state.set_computed(perspective);
}

/// Updates both perspectives from the state before the move. First the side
/// of the player who moved: most of the threats that change are those of
/// their own pieces, and the first row of a block is the one for the side of
/// the attacker.
fn update_accumulator_incremental_both<V: crate::variant::Variant, R: MoveRecord>(
    feature_transformer: &FeatureTransformer,
    ksq: [Square; COLOR_NB],
    psq_block: [usize; COLOR_NB],
    target_state: &mut AccumulatorState<R>,
    computed: &AccumulatorState<R>,
    lists: &mut RowLists,
) {
    debug_assert!(computed.computed(WHITE));
    debug_assert!(computed.computed(BLACK));
    debug_assert!(!target_state.computed(WHITE));
    debug_assert!(!target_state.computed(BLACK));
    #[cfg(test)]
    count_update(1);

    let AccumulatorState {
        accumulation,
        record,
        ..
    } = target_state;
    let mut update = |c: Color, lists: &mut RowLists| {
        let psq_weights = feature_transformer.psq_weights(psq_block[c.idx()]).as_ptr();
        record.list_changed_psq_rows::<V>(c, ksq[c.idx()], psq_weights, lists, false);
        // SAFETY: two accumulations, and rows of the weights.
        unsafe {
            update_accumulator(
                computed.accumulation[c.idx()].as_ptr(),
                accumulation[c.idx()].as_mut_ptr(),
                lists,
            );
        }
    };

    let first = record.dirty_piece().pc.color();
    let thr_weights = feature_transformer.threat_and_pp_weights().as_ptr();
    lists.clear();
    record.list_changed_threat_rows(first, ksq[first.idx()], thr_weights, lists, false);
    let threats = lists.mark();
    update(first, lists);

    // The same threats and pawn pairs as the other side sees them, and its
    // own rows of the pieces
    lists.restore(threats);
    let half = |c: Color| ORIENT_TBL[ksq[c.idx()].idx()];
    lists.turn(half(WHITE) == half(BLACK));
    update(!first, lists);

    target_state.set_computed(WHITE);
    target_state.set_computed(BLACK);
}

/// The squares whose pieces differ between two boards.
#[inline(always)]
pub(super) fn get_changed_pieces(
    old_pieces: &[Piece; SQUARE_NB],
    new_pieces: &[Piece; SQUARE_NB],
) -> Bitboard {
    const { assert!(size_of::<Piece>() == 1) };

    #[cfg(use_avx2)]
    // SAFETY: each load reads 32 of the 64 bytes.
    unsafe {
        let mut same_bb = 0u64;
        for i in [0, 32] {
            let old_v = _mm256_loadu_si256(old_pieces.as_ptr().add(i).cast());
            let new_v = _mm256_loadu_si256(new_pieces.as_ptr().add(i).cast());
            let cmp_equal = _mm256_cmpeq_epi8(old_v, new_v);
            let equal_mask = _mm256_movemask_epi8(cmp_equal) as u32;
            same_bb |= u64::from(equal_mask) << i;
        }
        Bitboard(!same_bb)
    }

    #[cfg(use_neon)]
    // SAFETY: the loads read the 64 bytes, de-interleaved by 4.
    unsafe {
        let old_v = vld4q_u8(old_pieces.as_ptr().cast());
        let new_v = vld4q_u8(new_pieces.as_ptr().cast());

        let cmp0_1 = vsriq_n_u8::<1>(vceqq_u8(old_v.1, new_v.1), vceqq_u8(old_v.0, new_v.0));
        let cmp2_3 = vsriq_n_u8::<1>(vceqq_u8(old_v.3, new_v.3), vceqq_u8(old_v.2, new_v.2));
        let merged = vsriq_n_u8::<2>(cmp2_3, cmp0_1);
        let merged = vsriq_n_u8::<4>(merged, merged);
        let same_bb = vshrn_n_u16::<4>(vreinterpretq_u16_u8(merged));

        Bitboard(!vget_lane_u64::<0>(vreinterpret_u64_u8(same_bb)))
    }

    #[cfg(all(target_arch = "x86_64", not(use_avx2)))]
    // SAFETY: x86-64 has SSE2; each load reads 16 of the 64 bytes.
    unsafe {
        let mut same_bb = 0u64;
        for i in [0, 16, 32, 48] {
            let old_v = _mm_loadu_si128(old_pieces.as_ptr().add(i).cast());
            let new_v = _mm_loadu_si128(new_pieces.as_ptr().add(i).cast());
            let same = _mm_cmpeq_epi8(old_v, new_v);
            same_bb |= u64::from(_mm_movemask_epi8(same) as u32) << i;
        }
        Bitboard(!same_bb)
    }

    #[cfg(use_simd128)]
    // SAFETY: each load reads 16 of the 64 bytes.
    unsafe {
        use std::arch::wasm32::{i8x16_bitmask, i8x16_eq, v128_load};
        let mut same_bb = 0u64;
        for i in [0, 16, 32, 48] {
            let old_v = v128_load(old_pieces.as_ptr().add(i).cast());
            let new_v = v128_load(new_pieces.as_ptr().add(i).cast());
            let mask = u32::from(i8x16_bitmask(i8x16_eq(old_v, new_v)));
            same_bb |= u64::from(mask) << i;
        }
        Bitboard(!same_bb)
    }

    #[cfg(not(any(use_avx2, use_neon, use_simd128, target_arch = "x86_64")))]
    get_changed_pieces_scalar(old_pieces, new_pieces)
}

#[cfg(any(
    test,
    not(any(use_avx2, use_neon, use_simd128, target_arch = "x86_64"))
))]
fn get_changed_pieces_scalar(
    old_pieces: &[Piece; SQUARE_NB],
    new_pieces: &[Piece; SQUARE_NB],
) -> Bitboard {
    let mut changed = 0u64;
    for sq in 0..SQUARE_NB {
        changed |= u64::from(old_pieces[sq] != new_pieces[sq]) << sq;
    }
    Bitboard(changed)
}

/// Brings an entry of the cache up to date with a board, given the rows of
/// weights of its block.
fn update_cache_entry(
    entry: &mut Entry,
    perspective: Color,
    ksq: Square,
    pieces: &[Piece; SQUARE_NB],
    piece_bb: Bitboard,
    weights: &[i8],
    lists: &mut RowLists,
) {
    let changed_bb = get_changed_pieces(&entry.pieces, pieces);
    if changed_bb.is_empty() {
        return;
    }

    let removed_bb = changed_bb & entry.piece_bb;
    let added_bb = changed_bb & piece_bb;
    lists.clear();
    let mut push = |index: u16, add: bool| {
        let row = RowLists::fetched_row(weights.as_ptr(), usize::from(index));
        lists.push(row, add, true);
    };

    #[cfg(use_avx512icl)]
    {
        let mut removed = k32h3::IndexList::new();
        let mut added = k32h3::IndexList::new();
        k32h3::write_indices(
            &entry.pieces,
            pieces,
            removed_bb,
            added_bb,
            perspective,
            ksq,
            &mut removed,
            &mut added,
        );
        for &index in &removed {
            push(index, false);
        }
        for &index in &added {
            push(index, true);
        }
    }
    #[cfg(not(use_avx512icl))]
    {
        for sq in removed_bb {
            let pc = entry.pieces[sq.idx()];
            push(k32h3::make_index(perspective, sq, pc, ksq), false);
        }
        for sq in added_bb {
            let pc = pieces[sq.idx()];
            push(k32h3::make_index(perspective, sq, pc, ksq), true);
        }
    }

    let accumulation = entry.accumulation.as_mut_ptr();
    // SAFETY: the entry's accumulation, and rows of the weights.
    unsafe { update_accumulator(accumulation, accumulation, lists) };

    entry.pieces = *pieces;
    entry.piece_bb = piece_bb;
}

/// HalfKA data comes from the Finny table entry, while the threats are
/// built from the active threat features. Atomic's pawn pairs' sums come
/// from the cache entry of the perspective and its king's half of the
/// board, brought up to date with the pairs of the pawns that differ: a pawn
/// move changes a few pairs of the dozens a board holds.
fn update_accumulator_refresh_cache<V: crate::variant::Variant, R: MoveRecord>(
    perspective: Color,
    feature_transformer: &FeatureTransformer,
    pos: &Position<V>,
    accumulator: &mut AccumulatorState<R>,
    cache: &mut AccumulatorCaches,
    lists: &mut RowLists,
) {
    let p = perspective.idx();
    #[cfg(test)]
    count_update(3);
    let psq_block = k32h3::block_of(pos, perspective);
    let ksq = pos.king_square(perspective);
    let entry = &mut cache.entries[psq_block][ksq.idx()][p];
    let to_acc = &mut accumulator.accumulation[p];
    let thr_weights = feature_transformer.threat_and_pp_weights().as_ptr();

    update_cache_entry(
        entry,
        perspective,
        ksq,
        pos.piece_array(),
        pos.pieces(),
        feature_transformer.psq_weights(psq_block),
        lists,
    );

    lists.clear();
    full_threats::list_active_rows(perspective, pos, thr_weights, lists);
    if !V::ATOMIC {
        pp_3wide::list_active_rows(perspective, pos, thr_weights, lists);
    }
    // SAFETY: two accumulations, and rows of the weights.
    unsafe {
        update_accumulator(entry.accumulation.as_ptr(), to_acc.as_mut_ptr(), lists);
    }

    // A board without pawns has no pairs, and leaves its entry as it is.
    if V::ATOMIC && pos.pieces_pt(PAWN).any() {
        let entry = &mut cache.pairs[p][king_half(ksq)];
        let pawns = [pos.pieces_cpt(WHITE, PAWN), pos.pieces_cpt(BLACK, PAWN)];
        if entry.pawns != pawns {
            let diff = DirtyPawnPairs {
                before: entry.pawns,
                after: pawns,
            };
            lists.clear();
            pp_3wide::list_changed_rows(perspective, ksq, &diff, thr_weights, lists, false);
            let accumulation = entry.accumulation.as_mut_ptr();
            // SAFETY: the entry's accumulation, and rows of the weights.
            unsafe { update_accumulator(accumulation, accumulation, lists) };
            entry.pawns = pawns;
        }
        for (value, &pairs) in to_acc.iter_mut().zip(&entry.accumulation) {
            *value = value.wrapping_add(pairs);
        }
    }

    accumulator.set_computed(perspective);
}

// How many times each way of updating ran on the thread, for the tests to
// see that they cover each: the paths of `UPDATE_PATHS`.
#[cfg(test)]
thread_local! {
    pub(super) static UPDATES: std::cell::Cell<[usize; 4]> =
        const { std::cell::Cell::new([0; 4]) };
}

#[cfg(test)]
pub(super) const UPDATE_PATHS: [&str; 4] = ["one side", "both sides", "king move", "refresh"];

#[cfg(test)]
fn count_update(path: usize) {
    UPDATES.with(|updates| {
        let mut counts = updates.get();
        counts[path] += 1;
        updates.set(counts);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::misc::Prng;
    use crate::movegen::{ALL, MoveList};
    use crate::nnue::common::WEIGHT_OFFSET;
    use crate::nnue::feature_transformer::{FileParameters, PACKUS_EPI16_ORDER, permute};

    /// A network whose feature transformer has random parameters, and these
    /// as they lie in its file.
    fn random_network(rng: &mut Prng) -> (LargePageBox<Network>, FileParameters) {
        let mut network = Network::zeroed();
        let file = FileParameters::random(rng);
        file.load(&mut network.feature_transformer);
        (network, file)
    }

    /// The accumulation of a perspective, summed anew from the biases and
    /// the weights of the active features.
    fn summed(file: &FileParameters, pos: &Position, perspective: Color) -> [i16; L1] {
        let ksq = pos.king_square(perspective);
        let block = K32H3::block_offset(k32h3::block_of(pos, perspective));
        let index = |sq| k32h3::make_index(perspective, sq, pos.piece_on(sq), ksq);
        let psq: Vec<usize> = pos
            .pieces()
            .into_iter()
            .map(|sq| block + usize::from(index(sq)))
            .collect();

        let mut active = full_threats::IndexList::new();
        full_threats::append_active_indices(perspective, pos, &mut active);
        pp_3wide::append_active_indices(perspective, pos, &mut active);
        file.sum(&psq, active.as_slice())
    }

    /// Middlegames, where king moves update by the hybrid path, endgames,
    /// where kings move often, crossing the board's halves, and positions
    /// where a queen is taken, by the king among them, or made, which refresh
    /// the other side's features.
    const STARTS: [(&str, bool); 9] = [
        (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            false,
        ),
        (
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            false,
        ),
        (
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            false,
        ),
        (
            "1rqbkrbn/1ppppp1p/1n6/p1N3p1/8/2P4P/PP1PPPP1/1RQBKRBN w FBfb - 0 9",
            true,
        ),
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", false),
        ("8/8/4k3/2pp4/3P4/2P1K3/8/8 w - - 0 1", false),
        (
            "rnb1kbnr/pppp1ppp/8/4p3/8/5P2/PPPPPqPP/RNBQKBNR w KQkq - 0 3",
            false,
        ),
        (
            "rnb1kbnr/ppp2ppp/8/3qp3/3Q4/8/PPP1PPPP/RNB1KBNR w KQkq - 0 4",
            false,
        ),
        ("8/1P6/8/3k4/8/8/6p1/4K3 w - - 0 1", false),
    ];

    #[test]
    fn incremental_updates_match_sums_from_scratch() {
        let mut rng = Prng::new(20261012);
        let (network, file) = random_network(&mut rng);
        let ft = &network.feature_transformer;
        let mut caches = AccumulatorCaches::new(&network);
        let mut stack = <AccumulatorStack>::new();

        let mut check = |stack: &mut AccumulatorStack, pos: &Position| {
            stack.evaluate(pos, ft, &mut caches);
            for perspective in [WHITE, BLACK] {
                let accumulation = &stack.latest().accumulation[perspective.idx()];
                assert!(
                    *accumulation == summed(&file, pos, perspective),
                    "the accumulation of {} in {}",
                    ["white", "black"][perspective.idx()],
                    pos.fen()
                );
            }
        };

        // As a search does, the walks evaluate some positions along a line,
        // updating from the last one evaluated, and some a move away.
        for _ in 0..2 {
            for (fen, chess960) in STARTS {
                let mut pos = Position::from_fen(fen, chess960).unwrap();
                stack.reset();
                for _ in 0..80 {
                    let moves = MoveList::new::<ALL>(&pos);
                    if moves.is_empty() {
                        break;
                    }
                    if rng.rand64().is_multiple_of(3) {
                        check(&mut stack, &pos);
                    }
                    for &m in &moves {
                        if rng.rand64().is_multiple_of(4) {
                            let gives_check = pos.gives_check(m);
                            pos.do_move(m, gives_check, stack.push(&pos));
                            check(&mut stack, &pos);
                            pos.undo_move(m);
                            stack.pop();
                        }
                    }
                    let m = moves.as_slice()[(rng.rand64() % moves.len() as u64) as usize];
                    let gives_check = pos.gives_check(m);
                    pos.do_move(m, gives_check, stack.push(&pos));
                }
            }
        }
    }

    /// A position that comes back to a state of the stack still has its
    /// accumulations there, unless they have been another's since, and none
    /// is left after a reset, when the network may have changed.
    #[test]
    fn accumulations_last_until_another_position_or_a_reset() {
        let (network, _) = random_network(&mut Prng::new(20261229));
        let mut caches = AccumulatorCaches::new(&network);
        let mut stack = <AccumulatorStack>::new();
        let mut pos = <Position>::new();
        let computed =
            |stack: &AccumulatorStack| [WHITE, BLACK].map(|c| stack.latest().computed(c));

        // Whether a move's state is computed before it is evaluated, if it is
        let mut visit = |stack: &mut AccumulatorStack, uci: &str, evaluate: bool| {
            let m = crate::uci::to_move(&pos, uci);
            pos.do_move(m, pos.gives_check(m), stack.push(&pos));
            let before = computed(stack);
            if evaluate {
                stack.evaluate(&pos, &network.feature_transformer, &mut caches);
                assert_eq!(computed(stack), [true; 2], "{uci}");
            }
            pos.undo_move(m);
            stack.pop();
            before
        };

        assert_eq!(computed(&stack), [false; 2]);
        assert_eq!(visit(&mut stack, "e2e4", true), [false; 2]);
        assert_eq!(visit(&mut stack, "d2d4", false), [false; 2]);
        assert_eq!(visit(&mut stack, "e2e4", false), [true; 2]);
        assert_eq!(visit(&mut stack, "d2d4", true), [false; 2]);
        assert_eq!(visit(&mut stack, "e2e4", false), [false; 2]);
        assert_eq!(visit(&mut stack, "d2d4", false), [true; 2]);
        stack.reset();
        assert_eq!(computed(&stack), [false; 2]);
        assert_eq!(visit(&mut stack, "d2d4", false), [false; 2]);
    }

    #[test]
    fn heavy_pieces_taken_or_made_update_both_sides() {
        let mut rng = Prng::new(20261014);
        let (network, file) = random_network(&mut rng);
        let ft = &network.feature_transformer;
        let mut caches = AccumulatorCaches::new(&network);
        let mut stack = <AccumulatorStack>::new();

        // Each position is evaluated after the one before it, so that the
        // king taking the queen among 31 pieces, or the last rook among 26,
        // would update by the hybrid path but for the piece-square blocks
        // that change, and the king's return does. Queens, and the last
        // rooks or queens, taken or made change the blocks.
        for (fen, line) in [
            (
                "rnb1kbnr/pppp1ppp/8/4p3/8/5P2/PPPPPqPP/RNBQKBNR w KQkq - 0 3",
                "e1f2 b8c6 f2e1",
            ),
            (
                "rnb1kbnr/ppp2ppp/8/3qp3/3Q4/8/PPP1PPPP/RNB1KBNR w KQkq - 0 4",
                "d4d5 g8f6 d5b7 c8b7",
            ),
            (
                "8/1P6/8/3k4/8/8/6p1/4K3 w - - 0 1",
                "b7b8q g2g1q e1e2 g1b1 b8b1",
            ),
            (
                "4k3/1P6/8/8/8/8/1p2r3/4K3 w - - 0 1",
                "e1e2 b2b1r b7b8q b1b8 e2d3",
            ),
            (
                "1nb1kbn1/pppppppp/8/8/8/8/PPPPPrPP/1NB1KBN1 w - - 0 1",
                "e1f2 b8c6 f2e1",
            ),
        ] {
            let mut pos = Position::from_fen(fen, false).unwrap();
            stack.reset();
            stack.evaluate(&pos, ft, &mut caches);
            for uci in line.split(' ') {
                let m = crate::uci::to_move(&pos, uci);
                assert!(m != Move::none(), "{uci} in {}", pos.fen());
                let gives_check = pos.gives_check(m);
                pos.do_move(m, gives_check, stack.push(&pos));
                stack.evaluate(&pos, ft, &mut caches);
                for perspective in [WHITE, BLACK] {
                    let accumulation = &stack.latest().accumulation[perspective.idx()];
                    assert!(
                        *accumulation == summed(&file, &pos, perspective),
                        "the accumulation of {} after {uci} in {}",
                        ["white", "black"][perspective.idx()],
                        pos.fen()
                    );
                }
            }
        }
    }

    #[test]
    fn delayed_hybrid_updates_handle_block_changes_and_castling() {
        let mut rng = Prng::new(20261211);
        let (network, file) = random_network(&mut rng);
        let ft = &network.feature_transformer;
        let mut caches = AccumulatorCaches::new(&network);
        let mut stack = <AccumulatorStack>::new();

        for (fen, chess960, line) in [
            (
                "rnb1kbnr/ppp2ppp/8/3qp3/3Q4/8/PPP1PPPP/RNB1KBNR w KQkq - 0 4",
                false,
                "b1c3 g8f6 d4d5 f8b4 c1d2",
            ),
            (
                "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 0 1",
                false,
                "a2a3 h7h6 e1g1 e8c8 d2e2 d7e7",
            ),
            (
                "1r3kr1/pppppppp/8/8/8/8/PPPPPPPP/1R3KR1 w GBgb - 0 1",
                true,
                "a2a3 h7h6 f1g1 f8g8 d2d3 d7d6",
            ),
        ] {
            for skip in [1usize, 2, 3] {
                let mut pos = Position::from_fen(fen, chess960).unwrap();
                stack.reset();
                stack.evaluate(&pos, ft, &mut caches);
                for (step, uci) in line.split(' ').enumerate() {
                    let m = crate::uci::to_move(&pos, uci);
                    assert!(m != Move::none(), "{uci} in {}", pos.fen());
                    let gives_check = pos.gives_check(m);
                    pos.do_move(m, gives_check, stack.push(&pos));
                    if (step + 1).is_multiple_of(skip) {
                        stack.evaluate(&pos, ft, &mut caches);
                        for perspective in [WHITE, BLACK] {
                            assert!(
                                stack.latest().accumulation[perspective.idx()]
                                    == summed(&file, &pos, perspective),
                                "skip={skip} {} after {uci} in {}",
                                ["white", "black"][perspective.idx()],
                                pos.fen()
                            );
                        }
                    }
                }
                stack.evaluate(&pos, ft, &mut caches);
                for perspective in [WHITE, BLACK] {
                    assert!(
                        stack.latest().accumulation[perspective.idx()]
                            == summed(&file, &pos, perspective),
                        "final skip={skip} {} in {}",
                        ["white", "black"][perspective.idx()],
                        pos.fen()
                    );
                }
            }
        }
    }

    #[test]
    fn changed_pieces_are_the_squares_that_differ() {
        let mut rng = crate::misc::Prng::new(1070372);
        for _ in 0..1000 {
            let old: [Piece; SQUARE_NB] = std::array::from_fn(|_| Piece(rng.rand64() as u8 & 15));
            let mut new = old;
            let mask = rng.rand64() & rng.rand64();
            for sq in Bitboard(mask) {
                new[sq.idx()] = Piece(new[sq.idx()].0 ^ (1 + rng.rand64() as u8 % 15));
            }
            assert_eq!(get_changed_pieces(&old, &new), Bitboard(mask));
            assert_eq!(get_changed_pieces_scalar(&old, &new), Bitboard(mask));
        }
    }

    /// An update adds and subtracts every row listed, for up to four rows of
    /// each sign and for many, with weights over their whole range, whether
    /// it writes its result over the accumulation it starts from or not.
    #[test]
    fn updates_add_up_the_rows_listed() {
        const ROWS: usize = 8;
        let mut rng = Prng::new(20261107);
        // The weights, and as they are in memory
        let mut weights = vec![[0i8; DIMENSIONS]; ROWS];
        for (i, weight) in weights.as_flattened_mut().iter_mut().enumerate() {
            *weight = match i % 5 {
                0 => i8::MIN,
                1 => i8::MAX,
                _ => rng.rand64() as i8,
            };
        }
        let mut rows = weights.clone();
        for weight in rows.as_flattened_mut() {
            *weight ^= WEIGHT_OFFSET;
        }
        let start: Vec<i16> = (0..DIMENSIONS).map(|_| rng.rand64() as i16).collect();
        let mut order = vec![0i8; DIMENSIONS];

        let small = (0..5).flat_map(|removed| (0..5).map(move |added| (removed, added)));
        let large = [(0, 31), (32, 0), (47, 30), (320, 256), (511, 511)];
        for (removed, added) in small.chain(large) {
            let mut lists = RowLists::new();
            let mut expected = start.clone();
            for (count, add) in [(removed, false), (added, true)] {
                for _ in 0..count {
                    let index = (rng.rand64() % ROWS as u64) as usize;
                    lists.push(rows[index].as_ptr(), add, true);
                    // One that isn't valid leaves no trace.
                    lists.push(std::ptr::null(), add, false);
                    order.copy_from_slice(&weights[index]);
                    permute(&mut order, &PACKUS_EPI16_ORDER);
                    for (value, &weight) in expected.iter_mut().zip(&order) {
                        *value = if add {
                            value.wrapping_add(i16::from(weight))
                        } else {
                            value.wrapping_sub(i16::from(weight))
                        };
                    }
                }
            }

            let mut apart = vec![0; DIMENSIONS];
            let mut in_place = start.clone();
            // SAFETY: accumulations, and rows of weights.
            unsafe {
                update_accumulator(start.as_ptr(), apart.as_mut_ptr(), &mut lists);
                let accumulation = in_place.as_mut_ptr();
                update_accumulator(accumulation, accumulation, &mut lists);
            }
            assert_eq!(apart, expected, "{removed} rows removed, {added} added");
            assert_eq!(in_place, expected, "{removed} rows removed, {added} added");
        }
    }
}
