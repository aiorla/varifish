//! Atomic's networks: chess's, in Stockfish's design, SFNNv20, under
//! Atomic's rules, which chess's network code reads with Atomic's hash, and
//! chess's accumulators update with the record of Atomic's moves. Their
//! features are chess's: kings, which never capture, attack nothing and are
//! attacked by nothing, as in chess's features; a pawn's pushes are not
//! threats; a capture a pin or a blast next to its own king makes illegal is
//! still a threat; and pawns, which blasts spare, leave the board only when
//! they capture or are captured. Their hash is chess's with its feature
//! sets' xored with "Atom", so that no chess network reads as an Atomic one.
//! A capture removes the capturing piece, the captured one and the pieces
//! it explodes: their piece-square changes are those pieces', their threats
//! are those the move records, as chess's moves record theirs, in a longer
//! list, and their pawn pairs come from the pawns before the move, which
//! the record keeps, and the move's dirty piece, since blasts spare pawns.

use crate::bitboard::{Bitboard, square_bb};
use crate::memory::LargePageBox;
use crate::nnue::accumulator::{AccumulatorStack, MoveRecord, PsqIndexList};
use crate::nnue::eval_file::NetworkFile;
use crate::nnue::features::k32h3;
use crate::nnue::features::{full_threats, pp_3wide};
use crate::nnue::network::Network;
use crate::position::Position;
use crate::types::*;

pub use crate::nnue::feature_transformer::{PSQ_DIMENSIONS, THREAT_AND_PP_DIMENSIONS};

/// The network varifish's Atomic evaluates with by default, its own, in
/// Stockfish's design, which is not embedded; named `atomic-` and the start
/// of its SHA-256, as Stockfish names its networks
pub const EVAL_FILE_DEFAULT_NAME: &str = "atomic-73d9477660ed.nnue";

/// What sets the features of Atomic's networks apart from chess's: "Atom"
pub const ATOMIC_HASH: u32 = 0x4174_6F6D;

/// An Atomic network: chess's, with Atomic's hash.
pub type AtomicNetwork = Network<ATOMIC_HASH>;

impl NetworkFile for AtomicNetwork {
    const DEFAULT_NAME: &'static str = EVAL_FILE_DEFAULT_NAME;

    fn read(bytes: &[u8]) -> Option<(LargePageBox<AtomicNetwork>, Vec<u8>)> {
        AtomicNetwork::read(bytes)
    }

    fn write(&self, description: &[u8]) -> Vec<u8> {
        AtomicNetwork::write(self, description)
    }

    fn kind(&self) -> &'static str {
        "Atomic FullThreats+PP_3Wide+K32H3 SFNNv20 "
    }

    fn size_and_dimensions(&self) -> String {
        AtomicNetwork::size_and_dimensions(self)
    }
}

/// The threat and pawn-pair features an Atomic move removes or adds: at
/// most one for each threat it records, and the pairs of at most two pawns.
pub type AtomicChangedThreats = crate::misc::ValueList<u16, MAX_ATOMIC_DIRTY_THREATS>;

/// What a state of the stack records of an Atomic move: what it changed,
/// the threats among them, in a list of the state's own that the dirties
/// point the move to, and the pawns of each color before it, for the pawn
/// pairs it changed. In this order, the dirties first, as an update reads
/// them.
#[repr(C)]
pub struct AtomicRecord {
    pub dirties: AtomicDirties,
    pub threats: AtomicDirtyThreats,
    pub pawns_before: [Bitboard; COLOR_NB],
}

impl AtomicRecord {
    /// The pawns before the move and after it, which differ only where the
    /// dirty piece says: the pawn that moved, or that a capture exploded or
    /// a promotion took off the board, and the pawn captured. A blast
    /// spares the pawns next to it, kings never take pawns' squares, and
    /// castling moves no pawn.
    #[inline(always)]
    pub fn pawn_pairs(&self) -> DirtyPawnPairs {
        let dp = &self.dirties.dirty_piece;
        let before = self.pawns_before;
        let mut after = before;
        if dp.pc.type_of() == PAWN {
            let pawns = &mut after[dp.pc.color().idx()];
            *pawns ^= square_bb(dp.from);
            if dp.to != Square::NONE {
                *pawns |= square_bb(dp.to);
            }
        }
        if dp.remove_sq != Square::NONE && dp.remove_pc.type_of() == PAWN {
            after[dp.remove_pc.color().idx()] ^= square_bb(dp.remove_sq);
        }
        DirtyPawnPairs { before, after }
    }
}

impl MoveRecord for AtomicRecord {
    type Dirties = AtomicDirties;
    type ChangedThreats = AtomicChangedThreats;

    #[inline(always)]
    fn reset(&mut self) {
        self.dirties = AtomicDirties::default();
        self.threats.clear();
    }

    /// Records the pawns of `pos`, for the pawn pairs, and points the move
    /// to the record's list for its threats.
    #[inline(always)]
    fn push<V: crate::variant::Variant>(&mut self, pos: &Position<V>) -> &mut AtomicDirties {
        self.pawns_before = [pos.pieces_cpt(WHITE, PAWN), pos.pieces_cpt(BLACK, PAWN)];
        self.threats.clear();
        self.dirties.threats = ThreatRecord::new(&mut self.threats);
        &mut self.dirties
    }

    #[inline(always)]
    fn dirty_piece(&self) -> &DirtyPiece {
        &self.dirties.dirty_piece
    }

    #[inline(always)]
    fn undo_move_pieces(&self, pieces: &mut [Piece; SQUARE_NB], piece_bb: &mut Bitboard) {
        let dp = &self.dirties.dirty_piece;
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
        pieces[dp.from.idx()] = dp.pc;
        *piece_bb |= square_bb(dp.from);
        for (pc, sq) in self.dirties.blast.iter() {
            pieces[sq.idx()] = pc;
            *piece_bb |= square_bb(sq);
        }
    }

    /// A move of the perspective's king, which also covers the threats,
    /// whose features change only when the king crosses the center, its
    /// king captured or exploded, or a change of its piece-square block.
    #[inline(always)]
    fn requires_refresh(
        &self,
        perspective: Color,
        block_before: usize,
        block_after: usize,
    ) -> bool {
        let king = make_piece(perspective, KING);
        let dp = &self.dirties.dirty_piece;
        dp.pc == king
            || (dp.remove_sq != Square::NONE && dp.remove_pc == king)
            || self.dirties.blast.iter().any(|(pc, _)| pc == king)
            || block_before != block_after
    }

    /// The moved piece, from its square to its destination unless a capture
    /// explodes it, the captured piece, the pieces the capture explodes, and
    /// the rook of castling or the piece a pawn promotes to.
    #[inline(always)]
    fn append_changed_psq_indices<V: crate::variant::Variant>(
        &self,
        perspective: Color,
        ksq: Square,
        removed: &mut PsqIndexList,
        added: &mut PsqIndexList,
    ) {
        let dp = &self.dirties.dirty_piece;
        removed.push(k32h3::make_index(perspective, dp.from, dp.pc, ksq));
        if dp.to != Square::NONE {
            added.push(k32h3::make_index(perspective, dp.to, dp.pc, ksq));
        }
        if dp.remove_sq != Square::NONE {
            removed.push(k32h3::make_index(
                perspective,
                dp.remove_sq,
                dp.remove_pc,
                ksq,
            ));
        }
        if dp.add_sq != Square::NONE {
            added.push(k32h3::make_index(perspective, dp.add_sq, dp.add_pc, ksq));
        }
        for (pc, s) in self.dirties.blast.iter() {
            removed.push(k32h3::make_index(perspective, s, pc, ksq));
        }
    }

    #[inline(always)]
    fn append_changed_threat_indices(
        &self,
        perspective: Color,
        ksq: Square,
        removed: &mut AtomicChangedThreats,
        added: &mut AtomicChangedThreats,
        prefetch_base: *const i8,
        prefetch_stride: usize,
    ) {
        full_threats::append_changed_indices(
            perspective,
            ksq,
            &self.threats,
            removed,
            added,
            prefetch_base,
            prefetch_stride,
        );
        let dp = &self.dirties.dirty_piece;
        if dp.pc.type_of() == PAWN
            || (dp.remove_sq != Square::NONE && dp.remove_pc.type_of() == PAWN)
        {
            pp_3wide::append_changed_indices(
                perspective,
                ksq,
                &self.pawn_pairs(),
                removed,
                added,
                prefetch_base,
                prefetch_stride,
            );
        }
    }

    #[inline(always)]
    fn append_changed_threat_indices_both(
        &self,
        white_ksq: Square,
        black_ksq: Square,
        removed: &mut [AtomicChangedThreats; COLOR_NB],
        added: &mut [AtomicChangedThreats; COLOR_NB],
        prefetch_base: *const i8,
        prefetch_stride: usize,
    ) {
        let [white_removed, black_removed] = removed;
        let [white_added, black_added] = added;
        full_threats::append_changed_indices_both(
            white_ksq,
            black_ksq,
            &self.threats,
            white_removed,
            white_added,
            black_removed,
            black_added,
            prefetch_base,
            prefetch_stride,
        );
        let dp = &self.dirties.dirty_piece;
        if dp.pc.type_of() == PAWN
            || (dp.remove_sq != Square::NONE && dp.remove_pc.type_of() == PAWN)
        {
            pp_3wide::append_changed_indices_both(
                white_ksq,
                black_ksq,
                &self.pawn_pairs(),
                white_removed,
                white_added,
                black_removed,
                black_added,
                prefetch_base,
                prefetch_stride,
            );
        }
    }
}

/// The accumulators along a search's line: chess's, of Atomic's moves.
pub type AtomicAccumulators = AccumulatorStack<AtomicRecord>;

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::misc::Prng;
    use crate::movegen::{ALL, MoveList};
    use crate::nnue::accumulator::{AccumulatorCaches, UPDATE_PATHS, UPDATES};
    use crate::nnue::architecture::L1;
    use crate::nnue::feature_transformer::FeatureTransformer;
    use crate::nnue::features::full_threats::ThreatBoard;
    use crate::variant::Atomic;

    type ActiveThreatList = full_threats::IndexList;

    /// A network whose feature transformer has random biases and weights,
    /// over their whole range, so that a feature missed or counted twice
    /// shows in the accumulations.
    fn random_network(rng: &mut Prng) -> LargePageBox<AtomicNetwork> {
        let mut network = AtomicNetwork::zeroed_with_stacks(1);
        let ft = &mut network.feature_transformer;
        for values in ft.biases.0.chunks_mut(4) {
            let bits = rng.rand64();
            for (i, value) in values.iter_mut().enumerate() {
                *value = (bits >> (16 * i)) as i16;
            }
        }
        for values in ft
            .weights
            .0
            .chunks_mut(8)
            .chain(ft.threat_and_pp_weights.0.chunks_mut(8))
        {
            for (value, byte) in values.iter_mut().zip(rng.rand64().to_le_bytes()) {
                *value = byte as i8;
            }
        }
        network
    }

    use crate::nnue::feature_transformer::in_accumulation_order;

    /// The accumulation of a perspective, summed anew from the biases and
    /// the weights of the active features.
    fn summed(ft: &FeatureTransformer, pos: &Position<Atomic>, perspective: Color) -> [i16; L1] {
        let mut accumulation = ft.biases.0;
        let mut add = |row: &[i8]| {
            for (value, &weight) in accumulation.iter_mut().zip(&in_accumulation_order(row)) {
                *value = value.wrapping_add(i16::from(weight));
            }
        };
        let ksq = pos.king_square(perspective);
        let psq_block = k32h3::block_of(pos, perspective);
        for sq in pos.pieces() {
            let index = usize::from(k32h3::make_index(perspective, sq, pos.piece_on(sq), ksq));
            add(&ft.psq_weights(psq_block)[index * L1..][..L1]);
        }
        let mut active = ActiveThreatList::new();
        full_threats::append_active_indices_of(perspective, pos, &mut active);
        pp_3wide::append_active_indices_of(perspective, pos, &mut active);
        for &index in &active {
            add(&ft.threat_and_pp_weights.0[usize::from(index) * L1..][..L1]);
        }
        accumulation
    }

    /// Starts, from openings full of captures to endgames
    /// where kings move often, through captures that explode queens and
    /// rooks, promotions, castling and en passant; then middlegames of many
    /// pieces where kings step within their half of the board, which updates
    /// by the king-move path, and crowds of sliders, whose captures change
    /// the most threats.
    const STARTS: [(&str, bool); 14] = [
        (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            false,
        ),
        (
            "rn2kb1r/1pp1p2p/p2q1pp1/3P4/2P3b1/4PN2/PP3PPP/R2QKB1R b KQkq - 0 1",
            false,
        ),
        (
            "r4b1r/2kb1N2/p2Bpnp1/8/2Pp3p/1P1PPP2/P5PP/R3K2R b KQ - 0 1",
            false,
        ),
        (
            "bbqnnrkr/pppppppp/8/8/8/8/PPPPPPPP/BBQNNRKR w HFhf - 0 1",
            true,
        ),
        ("8/8/8/8/8/8/NkN5/1K6 w - - 0 1", false),
        ("7k/8/8/3pP3/8/8/8/K7 w - d6 0 1", false),
        ("4K1R1/RR6/8/8/8/8/qqq3p1/7k b - - 0 1", false),
        ("3qk3/8/8/3Q4/8/8/8/4K3 w - - 0 1", false),
        ("4k3/1P6/8/8/8/8/1p2r3/4K3 w - - 0 1", false),
        ("r3k2r/8/8/3q4/3Q4/8/8/R3K2R w KQkq - 0 1", false),
        (
            "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 1",
            false,
        ),
        (
            "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 0 1",
            false,
        ),
        (
            "q2rr1k1/1b1n1pbp/1p1p1np1/8/8/1P1P1NP1/1B1N1PBP/Q2RR1K1 w - - 0 1",
            false,
        ),
        ("1k6/2qqq3/2rbr3/8/8/3RBR2/3QQQ2/6K1 w - - 0 1", false),
    ];

    /// Positions without both kings end the game, and are never evaluated.
    fn evaluable(pos: &Position<Atomic>) -> bool {
        pos.has_king(WHITE) && pos.has_king(BLACK)
    }

    /// Along random games, every way of updating gives each perspective's
    /// sums from scratch.
    #[test]
    fn incremental_updates_match_sums_from_scratch() {
        let mut rng = Prng::new(20261104);
        let network = random_network(&mut rng);
        let ft = &network.feature_transformer;
        let mut caches = AccumulatorCaches::new(&network);
        let mut stack = AtomicAccumulators::new();
        let mut explosions = 0;
        UPDATES.with(|updates| updates.set([0; 4]));

        let mut check = |stack: &mut AtomicAccumulators, pos: &Position<Atomic>| {
            stack.evaluate(pos, ft, &mut caches);
            for perspective in [WHITE, BLACK] {
                assert!(
                    stack.latest().accumulation[perspective.idx()] == summed(ft, pos, perspective),
                    "the accumulation of {} in {}",
                    ["white", "black"][perspective.idx()],
                    pos.fen()
                );
            }
        };

        // As a search does, the walks evaluate some positions along a line,
        // updating from the last one evaluated, and some a move away; half
        // the walks evaluate every position, which updates both sides at
        // once.
        for walk in 0..4 {
            for (fen, chess960) in STARTS {
                let mut pos = Position::<Atomic>::from_fen(fen, chess960).unwrap();
                stack.reset();
                for _ in 0..80 {
                    let moves = MoveList::new::<ALL>(&pos);
                    if moves.is_empty() || !evaluable(&pos) {
                        break;
                    }
                    if walk % 2 == 1 || rng.rand64().is_multiple_of(3) {
                        check(&mut stack, &pos);
                    }
                    for &m in &moves {
                        if rng.rand64().is_multiple_of(4) {
                            let gives_check = pos.gives_check(m);
                            pos.do_move(m, gives_check, stack.push(&pos));
                            if evaluable(&pos) {
                                explosions += usize::from(
                                    stack.latest().record.dirties.blast.squares().any(),
                                );
                                check(&mut stack, &pos);
                            }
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

        let updates = UPDATES.with(|updates| updates.get());
        for (path, count) in UPDATE_PATHS.iter().zip(updates) {
            assert!(count > 0, "no {path} updates: {updates:?}");
        }
        assert!(explosions > 0);
    }

    /// Each position of the lines is evaluated after the one before it.
    fn lines_update_both_sides(lines: &[(&str, &str)]) {
        let mut rng = Prng::new(20261105);
        let network = random_network(&mut rng);
        let ft = &network.feature_transformer;
        let mut caches = AccumulatorCaches::new(&network);
        let mut stack = AtomicAccumulators::new();

        for &(fen, line) in lines {
            let mut pos = Position::<Atomic>::from_fen(fen, false).unwrap();
            stack.reset();
            stack.evaluate(&pos, ft, &mut caches);
            for uci in line.split(' ') {
                let m = crate::uci::to_move(&pos, uci);
                assert!(m != Move::none(), "{uci} in {}", pos.fen());
                let gives_check = pos.gives_check(m);
                pos.do_move(m, gives_check, stack.push(&pos));
                assert!(evaluable(&pos), "{uci} in {}", pos.fen());
                stack.evaluate(&pos, ft, &mut caches);
                for perspective in [WHITE, BLACK] {
                    assert!(
                        stack.latest().accumulation[perspective.idx()]
                            == summed(ft, &pos, perspective),
                        "the accumulation of {} after {uci} in {}",
                        ["white", "black"][perspective.idx()],
                        pos.fen()
                    );
                }
            }
        }
    }

    /// Kings step within their half among many pieces (the king-move path),
    /// or across it, captures explode queens and rooks, which changes the
    /// other side's block, and queens are made and exploded.
    const KING_AND_BLAST_LINES: [(&str, &str); 5] = [
        (
            "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 1",
            "g1h1 g8h8 h1g1 c6d4 f3d4",
        ),
        (
            "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 0 1",
            "e1f1 e8f8 f1e1 f8e8 e1d1 e8d8 c4e6",
        ),
        (
            "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R w KQkq - 0 1",
            "e1g1 e8c8 e3c5 f6e4",
        ),
        (
            "1k6/2qqq3/2rbr3/8/8/3RBR2/3QQQ2/6K1 w - - 0 1",
            "e3g5 b8a8 d3d6 a8b8",
        ),
        (
            "8/1P6/8/3k4/8/8/6p1/4K3 w - - 0 1",
            "b7b8q g2g1q e1e2 g1b1 b8b1",
        ),
    ];

    /// Pawns pushed two squares, taking pawns and taken by pawns and by
    /// pieces, en passant, beside blasts that spare them and take a knight,
    /// and promoted, with a capture and without.
    const PAWN_LINES: [(&str, &str); 4] = [
        (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "e2e4 e7e5 g1f3 b8c6 f3e5 d7d5 e4d5 c7c5 d2d4 c5d4",
        ),
        (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "e2e4 a7a6 e4e5 d7d5 e5d6 e7e5 d2d4 e5d4",
        ),
        (
            "r3k3/1P6/8/8/8/8/6p1/4K2R w - - 0 1",
            "b7a8q g2h1q e1d2 e8d7",
        ),
        ("8/1P6/8/3k4/8/8/6p1/4K3 w - - 0 1", "b7b8n g2g1r"),
    ];

    #[test]
    fn lines_of_kings_blasts_and_pawns_update_both_sides() {
        lines_update_both_sides(&KING_AND_BLAST_LINES);
        lines_update_both_sides(&PAWN_LINES);
    }

    /// Delayed evaluations across queen/rook blasts (block changes), castling
    /// and uncomputed predecessors exercise `try_hybrid_update` with Atomic's
    /// blast undo and match from-scratch sums.
    #[test]
    fn delayed_hybrid_updates_match_sums_from_scratch() {
        let mut rng = Prng::new(20261211);
        let network = random_network(&mut rng);
        let ft = &network.feature_transformer;
        let mut caches = AccumulatorCaches::new(&network);
        let mut stack = AtomicAccumulators::new();

        for (fen, line) in KING_AND_BLAST_LINES {
            for skip in [1usize, 2, 3] {
                let mut pos = Position::<Atomic>::from_fen(fen, false).unwrap();
                stack.reset();
                stack.evaluate(&pos, ft, &mut caches);
                for (step, uci) in line.split(' ').enumerate() {
                    let m = crate::uci::to_move(&pos, uci);
                    assert!(m != Move::none(), "{uci} in {}", pos.fen());
                    let gives_check = pos.gives_check(m);
                    pos.do_move(m, gives_check, stack.push(&pos));
                    assert!(evaluable(&pos), "{uci} in {}", pos.fen());
                    if (step + 1).is_multiple_of(skip) {
                        stack.evaluate(&pos, ft, &mut caches);
                        for perspective in [WHITE, BLACK] {
                            assert!(
                                stack.latest().accumulation[perspective.idx()]
                                    == summed(ft, &pos, perspective),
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
                            == summed(ft, &pos, perspective),
                        "final skip={skip} {} in {}",
                        ["white", "black"][perspective.idx()],
                        pos.fen()
                    );
                }
            }
        }
    }

    /// Caches cleared for another network forget the pawn pairs' sums of the
    /// one before, which the same pawns would otherwise reuse.
    #[test]
    fn caches_cleared_for_another_network_forget_its_pairs() {
        let mut rng = Prng::new(20261107);
        let before = random_network(&mut rng);
        let network = random_network(&mut rng);
        let ft = &network.feature_transformer;
        let mut caches = AccumulatorCaches::new(&before);
        let mut stack = AtomicAccumulators::new();
        let pos = Position::<Atomic>::from_fen(STARTS[0].0, false).unwrap();

        stack.evaluate(&pos, &before.feature_transformer, &mut caches);
        caches.clear(&network);
        stack.reset();
        stack.evaluate(&pos, ft, &mut caches);
        for perspective in [WHITE, BLACK] {
            assert!(
                stack.latest().accumulation[perspective.idx()] == summed(ft, &pos, perspective)
            );
        }
    }

    /// `pos` as the features read it with the kings on the squares given,
    /// which orient the features.
    struct KingsOn<'a>(&'a Position<Atomic>, [Square; COLOR_NB]);

    impl ThreatBoard for KingsOn<'_> {
        fn king_square(&self, c: Color) -> Square {
            self.1[c.idx()]
        }

        fn pieces(&self) -> Bitboard {
            self.0.pieces()
        }

        fn pieces_pt(&self, pt: PieceType) -> Bitboard {
            self.0.pieces_pt(pt)
        }

        fn pieces_pt2(&self, pt1: PieceType, pt2: PieceType) -> Bitboard {
            self.0.pieces_pt2(pt1, pt2)
        }

        fn pieces_cpt(&self, c: Color, pt: PieceType) -> Bitboard {
            self.0.pieces_cpt(c, pt)
        }

        fn piece_on(&self, s: Square) -> Piece {
            self.0.piece_on(s)
        }
    }

    /// How many times each threat feature of `perspective` is active.
    fn active(board: &KingsOn, perspective: Color) -> HashMap<u16, i32> {
        let mut list = ActiveThreatList::new();
        full_threats::append_active_indices_of(perspective, board, &mut list);
        let mut counts = HashMap::new();
        for &index in &list {
            *counts.entry(index).or_insert(0) += 1;
        }
        counts
    }

    #[test]
    fn moves_record_the_threats_and_pawns_they_change() {
        let mut rng = Prng::new(20261106);
        let mut stack = AtomicAccumulators::new();
        let mut most = 0;
        // Moves that changed the pawns, without a capture and with one
        let mut pawn_moves = [0; 2];

        for _ in 0..4 {
            for (fen, chess960) in STARTS {
                let mut pos = Position::<Atomic>::from_fen(fen, chess960).unwrap();
                stack.reset();
                for _ in 0..80 {
                    let moves = MoveList::new::<ALL>(&pos);
                    if moves.is_empty() || !evaluable(&pos) {
                        break;
                    }
                    for &m in &moves {
                        let gives_check = pos.gives_check(m);
                        let before = pos.clone();
                        pos.do_move(m, gives_check, stack.push(&pos));
                        // The pawns before the move and after it
                        let pawns = |pos: &Position<Atomic>| {
                            [pos.pieces_cpt(WHITE, PAWN), pos.pieces_cpt(BLACK, PAWN)]
                        };
                        let pairs = stack.latest().record.pawn_pairs();
                        assert_eq!(pairs.before, pawns(&before), "{m:?} in {}", before.fen());
                        assert_eq!(pairs.after, pawns(&pos), "{m:?} in {}", before.fen());
                        let changed = pairs.before != pairs.after;
                        pawn_moves[usize::from(pos.captured_piece().is_some())] +=
                            usize::from(changed);
                        let threats = &stack.latest().record.threats;
                        most = most.max(threats.len());
                        // A capture changes at most 320, as the list counts.
                        assert!(threats.len() <= 320, "{} after {m:?}", threats.len());
                        if evaluable(&pos) {
                            // The features of both sides, oriented by the
                            // kings after the move, before and after it
                            let kings = [WHITE, BLACK].map(|c| pos.king_square(c));
                            for perspective in [WHITE, BLACK] {
                                let mut counts = active(&KingsOn(&before, kings), perspective);
                                let mut removed = AtomicChangedThreats::new();
                                let mut added = AtomicChangedThreats::new();
                                let row = [0i8; 1];
                                full_threats::append_changed_indices(
                                    perspective,
                                    kings[perspective.idx()],
                                    threats,
                                    &mut removed,
                                    &mut added,
                                    row.as_ptr(),
                                    0,
                                );
                                for &index in &removed {
                                    *counts.entry(index).or_insert(0) -= 1;
                                }
                                for &index in &added {
                                    *counts.entry(index).or_insert(0) += 1;
                                }
                                counts.retain(|_, n| *n != 0);
                                assert_eq!(
                                    counts,
                                    active(&KingsOn(&pos, kings), perspective),
                                    "{} after {m:?} from {}",
                                    ["white", "black"][perspective.idx()],
                                    before.fen()
                                );
                            }
                        }
                        pos.undo_move(m);
                        stack.pop();
                    }
                    let m = moves.as_slice()[(rng.rand64() % moves.len() as u64) as usize];
                    let gives_check = pos.gives_check(m);
                    pos.do_move(m, gives_check, stack.push(&pos));
                }
            }
        }
        // Blasts that change many threats were among the moves: 26 at most
        // in these walks once batch removal skips canceled intermediate
        // slider threats (38 before), far below the list's bound.
        assert!(most > 20, "at most {most} threats changed");
        assert!(pawn_moves.iter().all(|&n| n > 100), "{pawn_moves:?}");
    }

    #[test]
    fn moves_without_accumulators_record_no_threats() {
        let mut pos = Position::<Atomic>::from_fen(STARTS[13].0, false).unwrap();
        let m = crate::uci::to_move(&pos, "d3d6");
        let mut dirties = AtomicDirties::default();
        pos.do_move(m, pos.gives_check(m), &mut dirties);
        assert!(dirties.threats == ThreatRecord::default());
        assert!(dirties.blast.squares().any());
    }
}
