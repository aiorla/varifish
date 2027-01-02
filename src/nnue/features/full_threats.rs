//! The input features FullThreats: each piece attacking another, by the
//! types, colors and squares of both, the board mirrored as for HalfKAv2_hm.
//!
//! In memory the rows of weights are numbered by what is on the board and not
//! by feature. Every threat has a block of four rows: for the perspective
//! whose piece attacks and for the other one, and the same two for the mirror
//! image. So the number of a row for Black is the one for White ^ 1, or ^ 3
//! if the kings stand on different halves of the board, and need not be
//! worked out again. And the accumulator that is updated second mostly finds
//! its rows right behind those of the first one, where the hardware
//! prefetchers have been already. Numbers are those for White: 4 * threat +
//! 2 * ((attacker on the files e to h) ^ (threat is odd)) + (attacker is
//! black). A block fills one way of a first level cache of 32 KB. With the
//! odd threats the other way round, the rows of all the threats of a piece do
//! not compete for the same quarter of it. Two pieces of the same type
//! threaten each other: both threats have rows, and they are the same.
//!
//! A translation into Rust, modified for varifish in 2026, of Stockfish's
//! `nnue/features/full_threats.h` and `.cpp`: Stockfish, a UCI chess playing
//! engine derived from Glaurung 2.1, Copyright (C) 2004-2026 The Stockfish
//! developers (see AUTHORS), under the GNU General Public License, version 3
//! or later.

use crate::attacks::{PSEUDO_ATTACKS, attacks_bb};
use crate::bitboard::{Bitboard, shift};
use crate::misc::ValueList;
use crate::nnue::common::{ORIENT_TBL, RowLists};
use crate::position::Position;
use crate::types::*;
use crate::variant::Variant;

/// Pawn diagonal threats only target knights and rooks (pawn-pawn
/// relationships are handled by the PP_3Wide feature set), so pawns have 4
/// valid targets.
const NUM_VALID_TARGETS: [i32; PIECE_NB] = [0, 4, 10, 8, 8, 10, 0, 0, 0, 4, 10, 8, 8, 10, 0, 0];

pub struct FullThreats;

impl FullThreats {
    /// Hash value embedded in the evaluation file
    pub const HASH_VALUE: u32 = 0x2c41_eaea;

    /// Number of feature dimensions
    pub const DIMENSIONS: u32 = 59808;
}

/// The place of each attacked piece type among an attacker type's targets,
/// or -1 where no feature exists.
#[rustfmt::skip]
const MAP: [[i32; PIECE_TYPE_NB - 2]; PIECE_TYPE_NB - 2] = [
    [-1,  0, -1,  1, -1, -1],
    [ 0,  1,  2,  3,  4, -1],
    [ 0,  1,  2,  3, -1, -1],
    [ 0,  1,  2,  3, -1, -1],
    [ 0,  1,  2,  3,  4, -1],
    [-1, -1, -1, -1, -1, -1],
];

/// Maximum number of simultaneously active features.
pub const MAX_ACTIVE_DIMENSIONS: usize = 256;
pub type IndexList = ValueList<u16, MAX_ACTIVE_DIMENSIONS>;

/// What the features read of a board: its pieces, by square and by type and
/// color, and the kings' squares. Positions of every variant are such
/// boards.
pub trait ThreatBoard {
    fn king_square(&self, c: Color) -> Square;
    fn pieces(&self) -> Bitboard;
    fn pieces_pt(&self, pt: PieceType) -> Bitboard;
    fn pieces_pt2(&self, pt1: PieceType, pt2: PieceType) -> Bitboard;
    fn pieces_cpt(&self, c: Color, pt: PieceType) -> Bitboard;
    fn piece_on(&self, s: Square) -> Piece;
}

impl<V: Variant> ThreatBoard for Position<V> {
    #[inline(always)]
    fn king_square(&self, c: Color) -> Square {
        Position::<V>::king_square(self, c)
    }

    #[inline(always)]
    fn pieces(&self) -> Bitboard {
        Position::<V>::pieces(self)
    }

    #[inline(always)]
    fn pieces_pt(&self, pt: PieceType) -> Bitboard {
        Position::<V>::pieces_pt(self, pt)
    }

    #[inline(always)]
    fn pieces_pt2(&self, pt1: PieceType, pt2: PieceType) -> Bitboard {
        Position::<V>::pieces_pt2(self, pt1, pt2)
    }

    #[inline(always)]
    fn pieces_cpt(&self, c: Color, pt: PieceType) -> Bitboard {
        Position::<V>::pieces_cpt(self, c, pt)
    }

    #[inline(always)]
    fn piece_on(&self, s: Square) -> Piece {
        Position::<V>::piece_on(self, s)
    }
}

/// The attacks a piece makes from a square on an empty board, pawns by
/// color.
fn piece_attacks(piece: Piece, from: Square) -> Bitboard {
    if piece.type_of() == PAWN {
        PSEUDO_ATTACKS[piece.color().idx()][from.idx()]
    } else {
        PSEUDO_ATTACKS[piece.type_of().idx()][from.idx()]
    }
}

/// The final index is calculated from summing data found in these two LUTs
#[repr(C, align(64))]
struct ThreatLuts {
    /// [attacker][attacked][from < to]
    lut1: [[[u32; 2]; PIECE_NB]; PIECE_NB],
    /// [pt][from][to]: the number of attacks a piece of type `pt` makes from
    /// the squares before `from`, then from `from` on squares below `to`. A
    /// pawn's attacks are Black's where `to` is below `from`, else White's.
    lut2: [[[u16; SQUARE_NB]; SQUARE_NB]; PIECE_TYPE_NB],
    /// [pt][from]: the number of attacks a piece of type `pt` makes from the
    /// squares of files a to d before `from`
    before: [[u16; SQUARE_NB]; PIECE_TYPE_NB],
}

const fn init_threat_luts() -> ThreatLuts {
    let mut tables = ThreatLuts {
        lut1: [[[0; 2]; PIECE_NB]; PIECE_NB],
        lut2: [[[0; SQUARE_NB]; SQUARE_NB]; PIECE_TYPE_NB],
        before: [[0; SQUARE_NB]; PIECE_TYPE_NB],
    };
    let mut offsets = [0; PIECE_TYPE_NB];

    let mut pt = PAWN.idx();
    while pt <= KING.idx() {
        let mut offset = 0;
        let mut before = 0;
        let mut from = 0;
        while from < SQUARE_NB {
            let mut to = 0;
            while to < SQUARE_NB {
                let attacks = if pt != PAWN.idx() {
                    PSEUDO_ATTACKS[pt][from].0
                } else if to < from {
                    PSEUDO_ATTACKS[BLACK.idx()][from].0
                } else {
                    PSEUDO_ATTACKS[WHITE.idx()][from].0
                };
                tables.lut2[pt][from][to] =
                    offset + (((1u64 << to) - 1) & attacks).count_ones() as u16;
                to += 1;
            }

            tables.before[pt][from] = before;

            let attacks = if pt != PAWN.idx() {
                PSEUDO_ATTACKS[pt][from].0
            } else if from >= Square::A2.idx() && from <= Square::H7.idx() {
                PSEUDO_ATTACKS[WHITE.idx()][from].0
            } else {
                0
            };
            offset += attacks.count_ones() as u16;
            if Square(from as u8).file() < FILE_E {
                before += attacks.count_ones() as u16;
            }
            from += 1;
        }

        offsets[pt] = offset;
        pt += 1;
    }

    let mut cumulative_offset = 0;
    let mut i = 0;
    while i < PIECES.len() {
        let attacker = PIECES[i];
        let attacker_type = attacker.type_of().0 as usize;
        let cumulative_piece_offset = offsets[attacker_type] as i32;
        let valid_targets = NUM_VALID_TARGETS[attacker.idx()];

        let mut j = 0;
        while j < PIECES.len() {
            let attacked = PIECES[j];
            let enemy = (attacker.0 ^ attacked.0) == 8;
            let attacked_type = attacked.type_of().0 as usize;

            let map = MAP[attacker_type - 1][attacked_type - 1];
            let semi_excluded =
                attacker_type == attacked_type && (enemy || attacker_type != PAWN.0 as usize);
            let feature = cumulative_offset
                + (attacked.color().0 as i32 * (valid_targets / 2) + map) * cumulative_piece_offset;

            let excluded = map < 0;
            tables.lut1[attacker.idx()][attacked.idx()][0] = if excluded {
                FullThreats::DIMENSIONS
            } else {
                feature as u32
            };
            tables.lut1[attacker.idx()][attacked.idx()][1] = if excluded || semi_excluded {
                FullThreats::DIMENSIONS
            } else {
                feature as u32
            };
            j += 1;
        }

        cumulative_offset += valid_targets * cumulative_piece_offset;
        i += 1;
    }

    tables
}

static THREAT_LUTS: ThreatLuts = init_threat_luts();

/// Index of a feature for a given king position: DIMENSIONS or more for a
/// threat that has no feature.
#[inline(always)]
pub fn make_index(
    perspective: Color,
    attacker: Piece,
    from: Square,
    to: Square,
    attacked: Piece,
    ksq: Square,
) -> u32 {
    let orientation = usize::from(ORIENT_TBL[ksq.idx()]) ^ (56 * perspective.idx());
    let from_oriented = from.idx() ^ orientation;
    let to_oriented = to.idx() ^ orientation;

    let swap = 8 * perspective.idx();
    let attacker_oriented = attacker.idx() ^ swap;
    let attacked_oriented = attacked.idx() ^ swap;

    THREAT_LUTS.lut1[attacker_oriented][attacked_oriented][usize::from(from_oriented < to_oriented)]
        + u32::from(THREAT_LUTS.lut2[attacker.type_of().idx()][from_oriented][to_oriented])
}

/// The number of the row of the same threat for White with her king on the
/// files e to h
fn row_index(attacker: Piece, from: Square, to: Square, attacked: Piece) -> usize {
    let us = attacker.color().idx();
    let pt = attacker.type_of().idx();
    let mirror = usize::from(from.file() >= FILE_E);
    let turn = (56 * us) ^ (7 * mirror);
    let (from, to) = (from.idx() ^ turn, to.idx() ^ turn);

    // Half of the features of two pieces have the attacker on the files a to
    // d.
    let first = THREAT_LUTS.lut1[attacker.idx() ^ (8 * us)][attacked.idx() ^ (8 * us)][0] / 2;
    let row = &THREAT_LUTS.lut2[pt][from];
    let threat = first as usize + usize::from(THREAT_LUTS.before[pt][from] + row[to] - row[0]);

    4 * threat + 2 * (mirror ^ (threat & 1)) + us
}

/// The feature whose weights each row holds, DIMENSIONS of them
pub fn features_of_rows() -> Vec<u16> {
    // For White with her king on the files e to h
    let feature =
        |attacker, from, to, attacked| make_index(WHITE, attacker, from, to, attacked, Square::E1);
    let mut features = vec![0; FullThreats::DIMENSIONS as usize];

    for attacker in PIECES {
        for attacked in PIECES {
            let pt = attacker.type_of();
            if MAP[pt.idx() - 1][attacked.type_of().idx() - 1] < 0 {
                continue;
            }

            for from in (0..64).map(Square) {
                if pt == PAWN && !(Square::A2..=Square::H7).contains(&from) {
                    continue;
                }
                for to in piece_attacks(attacker, from) {
                    // Of two threats that are the same, one is a feature.
                    let index = feature(attacker, from, to, attacked);
                    features[row_index(attacker, from, to, attacked)] =
                        if index < FullThreats::DIMENSIONS {
                            index
                        } else {
                            feature(attacked, to, from, attacker)
                        } as u16;
                }
            }
        }
    }

    features
}

/// The number of a row is that of the first one for the two pieces and that
/// of the squares among those of the attacking piece. Both parts are stored
/// times 4, and what is left over says whether there is such a row: not if
/// the sum has bit 1 set. Two pieces of the same type threaten each other,
/// and one of these two threats stands for both: that of the white piece or,
/// if they have the same color, the one downwards.
#[repr(C, align(64))]
struct RowTables {
    /// [16 * attacked + attacker]
    pieces: [u32; PIECE_NB * PIECE_NB],
    /// [(64 * type of the attacker + from) * 64 + to], the squares as the
    /// side of the attacker sees them
    squares: [u16; PIECE_TYPE_NB * SQUARE_NB * SQUARE_NB],
}

const fn init_row_tables(luts: &ThreatLuts) -> RowTables {
    let mut tables = RowTables {
        pieces: [0; PIECE_NB * PIECE_NB],
        squares: [0; PIECE_TYPE_NB * SQUARE_NB * SQUARE_NB],
    };

    let mut i = 0;
    while i < PIECES.len() * PIECES.len() {
        let attacker = PIECES[i / PIECES.len()];
        let attacked = PIECES[i % PIECES.len()];
        let us = attacker.color().idx();
        let first = &luts.lut1[attacker.idx() ^ (8 * us)][attacked.idx() ^ (8 * us)];
        let mutual = first[0] != first[1];
        let enemy = attacked.color().idx() != us;
        let none = first[0] == FullThreats::DIMENSIONS || (mutual && enemy && us == BLACK.idx());

        tables.pieces[attacked.idx() * PIECE_NB + attacker.idx()] = if none {
            2
        } else {
            4 * (2 * first[0] + us as u32) + (mutual && !enemy) as u32
        };
        i += 1;
    }

    let mut pt = PAWN.idx();
    while pt <= QUEEN.idx() {
        let mut from = 0;
        while from < SQUARE_NB {
            let mirror = (from % 8 >= FILE_E as usize) as u32;
            let turn = 7 * mirror as usize;
            let row = &luts.lut2[pt][from ^ turn];
            let before = luts.before[pt][from ^ turn] as u32;

            let mut to = 0;
            while to < SQUARE_NB {
                // The number of the first threat of two pieces is even.
                let threat = before + row[to ^ turn] as u32 - row[0] as u32;
                let number = 4 * threat + 2 * (mirror ^ (threat & 1));
                tables.squares[(pt * SQUARE_NB + from) * SQUARE_NB + to] =
                    (4 * number + (from < to) as u32) as u16;
                to += 1;
            }
            from += 1;
        }
        pt += 1;
    }

    tables
}

static ROW_TABLES: RowTables = init_row_tables(&THREAT_LUTS);

/// Four times the number of the row of a threat for White, with bit 1 set if
/// there is no such row. The squares and pieces of the threat lie as in a
/// DirtyThreat.
#[inline(always)]
fn row_number(threat: u32) -> u32 {
    // Black attackers
    let turn = (threat >> (DirtyThreat::PC_OFFSET + 3) & 1) * SQUARES_TURNED;
    let squares = (threat ^ turn) & 0x7fff;
    let pieces = (threat >> DirtyThreat::PC_OFFSET) as u8;

    u32::from(ROW_TABLES.squares[squares as usize]) + ROW_TABLES.pieces[usize::from(pieces)]
}

/// What to change in a threat to see its squares from the other side
const SQUARES_TURNED: u32 = both_squares(56);

const fn both_squares(change: u32) -> u32 {
    change << DirtyThreat::PC_SQ_OFFSET | change << DirtyThreat::THREATENED_SQ_OFFSET
}

// `row_number` reads the squares, the type of the attacker and the two pieces
// as they lie in a threat.
const _: () = assert!(
    DirtyThreat::THREATENED_SQ_OFFSET == 0
        && DirtyThreat::PC_SQ_OFFSET == 6
        && DirtyThreat::PC_OFFSET == 12
        && DirtyThreat::THREATENED_PC_OFFSET == 16
);

/// What to change in a threat if the king of the perspective stands on the
/// files a to d
#[inline(always)]
fn mirror_of(ksq: Square) -> u32 {
    both_squares(ORIENT_TBL[ksq.idx()] as u32)
}

/// Lists the row of a threat of those at `weights`, if it has one: the row
/// that `find` finds from their address and its number.
#[inline(always)]
fn list_row(
    perspective: Color,
    threat: u32,
    add: bool,
    lists: &mut RowLists,
    find: impl FnOnce(usize) -> *const i8,
) {
    let number = row_number(threat);
    let row = find((number / 4) as usize ^ perspective.idx());
    lists.push(row, add, number & 2 == 0);
}

/// Lists the rows of all active features, as rows to add.
#[inline(always)]
pub fn list_active_rows<V: Variant>(
    perspective: Color,
    pos: &Position<V>,
    weights: *const i8,
    lists: &mut RowLists,
) {
    let mirror = mirror_of(pos.king_square(perspective));
    for_each_threat(pos, |from, to| {
        let (attacker, attacked) = (pos.piece_on(from), pos.piece_on(to));
        let threat = DirtyThreat::new(attacker, attacked, from, to, false).raw() ^ mirror;
        list_row(perspective, threat, true, lists, |index| {
            RowLists::row(weights, index)
        });
    });
}

/// Lists the rows of recently changed features: the other way round if the
/// move is taken back. There are no branches but the loop itself, as what is
/// listed where is a surprise. Atomic's captures, whose blasts change more
/// threats than a chess move, record them in longer lists.
#[inline(always)]
pub fn list_changed_rows<const N: usize>(
    perspective: Color,
    ksq: Square,
    diff: &ValueList<DirtyThreat, N>,
    weights: *const i8,
    lists: &mut RowLists,
    take_back: bool,
) {
    let mirror = mirror_of(ksq);
    for dirty in diff {
        let add = dirty.add() != take_back;
        list_row(perspective, dirty.raw() ^ mirror, add, lists, |index| {
            RowLists::fetched_row(weights, index)
        });
    }
}

/// Calls `found` with the squares of the attacker and of the attacked piece
/// of each threat on a board between pieces that features can stand for.
#[inline(always)]
fn for_each_threat<B: ThreatBoard>(board: &B, mut found: impl FnMut(Square, Square)) {
    let occupied = board.pieces();
    let pawn_targets = board.pieces_pt2(KNIGHT, ROOK);

    let mut pawns = |c: Color, direction: Direction| {
        let mut attacks = shift(board.pieces_cpt(c, PAWN), direction) & pawn_targets;
        while attacks.any() {
            let to = attacks.pop_lsb();
            found(to - direction, to);
        }
    };
    pawns(WHITE, NORTH_EAST);
    pawns(WHITE, NORTH_WEST);
    pawns(BLACK, SOUTH_WEST);
    pawns(BLACK, SOUTH_EAST);

    let minor_slider_targets = board.pieces_pt2(PAWN, KNIGHT) | board.pieces_pt2(BISHOP, ROOK);
    let queen_targets = minor_slider_targets | board.pieces_pt(QUEEN);

    // Spelled out, so that each piece type gets its own loop.
    let mut pieces = |pt: PieceType, targets: Bitboard| {
        let mut attackers = board.pieces_pt(pt);
        while attackers.any() {
            let from = attackers.pop_lsb();
            let mut attacks = attacks_bb(pt, from, occupied) & targets;
            while attacks.any() {
                found(from, attacks.pop_lsb());
            }
        }
    };
    pieces(KNIGHT, queen_targets);
    pieces(BISHOP, minor_slider_targets);
    pieces(ROOK, minor_slider_targets);
    pieces(QUEEN, queen_targets);
}

/// Appends the indices of the active features of a board, as the network's
/// file numbers them, for the trainer.
pub fn append_active_indices<B: ThreatBoard>(
    perspective: Color,
    board: &B,
    active: &mut IndexList,
) {
    let ksq = board.king_square(perspective);
    for_each_threat(board, |from, to| {
        let (attacker, attacked) = (board.piece_on(from), board.piece_on(to));
        let index = make_index(perspective, attacker, from, to, attacked, ksq);
        active.push_back_if_lt(index as u16, FullThreats::DIMENSIONS as u16);
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_feature_is_one_attack() {
        // Every attack of every pair of pieces on an empty board, from
        // White's side with its king on e1.
        let mut seen = vec![0u8; FullThreats::DIMENSIONS as usize];
        for attacker in PIECES {
            for attacked in PIECES {
                for from in 0..64 {
                    let from = Square(from);
                    if attacker.type_of() == PAWN && !(8..56).contains(&from.0) {
                        continue;
                    }
                    for to in piece_attacks(attacker, from) {
                        let index = make_index(WHITE, attacker, from, to, attacked, Square::E1);
                        if index < FullThreats::DIMENSIONS {
                            seen[index as usize] += 1;
                        }
                    }
                }
            }
        }
        assert!(seen.iter().all(|&n| n <= 1));

        // Pieces of the same type attack each other alike, so only attacks
        // from the higher square have features: half of the attacks of
        // knights, bishops, rooks and queens, on pieces of either color.
        let attacks = |pt: PieceType| -> usize {
            (0..64)
                .map(|s| PSEUDO_ATTACKS[pt.idx()][s].popcount() as usize)
                .sum()
        };
        let unused = 2 * [KNIGHT, BISHOP, ROOK, QUEEN]
            .map(attacks)
            .iter()
            .sum::<usize>();
        let used = seen.iter().filter(|&&n| n == 1).count();
        assert_eq!(used + unused, FullThreats::DIMENSIONS as usize);
    }

    /// Every attack of every pair of pieces, for White and for Black with
    /// their kings on either half of the board, added or removed and taken
    /// back: the rows listed hold the features that make_index gives, and
    /// turned to the other side those it gives for that one.
    #[test]
    fn rows_hold_the_features_of_the_threats() {
        let of_rows = features_of_rows();
        // The features of the rows listed to subtract and to add, sorted
        let listed = |lists: &RowLists| {
            let (removed, added) = lists.listed();
            [removed, added].map(|rows| {
                let feature = |row: &*const i8| of_rows[row.addr() / RowLists::ROW_SIZE];
                let mut found: Vec<u16> = rows.iter().map(feature).collect();
                found.sort_unstable();
                found
            })
        };
        let kings = [
            [Square::E1, Square::G7],
            [Square::E1, Square::D8],
            [Square::B2, Square::G7],
            [Square::B2, Square::D8],
        ];

        for (attacker, attacked) in PIECES.map(|a| PIECES.map(|b| (a, b))).concat() {
            for from in (0..64).map(Square) {
                if attacker.type_of() == PAWN && !(Square::A2..=Square::H7).contains(&from) {
                    continue;
                }
                for to in piece_attacks(attacker, from) {
                    // Two pieces of the same type threaten each other: a move
                    // changes both threats, and one of them is a feature.
                    let mut threats = vec![(attacker, attacked, from, to)];
                    if attacker.type_of() == attacked.type_of() {
                        threats.push((attacked, attacker, to, from));
                    }

                    for ksq in kings {
                        let features = [WHITE, BLACK].map(|us| {
                            let ksq = ksq[us.idx()];
                            let mut features: Vec<u16> = threats
                                .iter()
                                .map(|&(pc, target, s, t)| make_index(us, pc, s, t, target, ksq))
                                .filter(|&index| index < FullThreats::DIMENSIONS)
                                .map(|index| index as u16)
                                .collect();
                            features.sort_unstable();
                            assert!(features.len() <= 1);
                            features
                        });
                        let same_half = (ksq[0].file() < FILE_E) == (ksq[1].file() < FILE_E);

                        for us in [WHITE, BLACK] {
                            for (add, take_back) in [(true, false), (true, true), (false, false)] {
                                let mut diff = DirtyThreats::new();
                                for &(pc, target, s, t) in &threats {
                                    diff.push(DirtyThreat::new(pc, target, s, t, add));
                                }
                                let mut lists = RowLists::new();
                                let (ksq, weights) = (ksq[us.idx()], std::ptr::null());
                                list_changed_rows(us, ksq, &diff, weights, &mut lists, take_back);

                                let mut expected = [vec![], vec![]];
                                expected[usize::from(add != take_back)] =
                                    features[us.idx()].clone();
                                assert_eq!(listed(&lists), expected, "{threats:?} for {us:?}");

                                lists.turn(same_half);
                                expected[usize::from(add != take_back)] =
                                    features[(!us).idx()].clone();
                                assert_eq!(listed(&lists), expected, "{threats:?} from {us:?}");
                            }
                        }
                    }
                }
            }
        }
    }

    /// A board's active threats and their rows are the same features.
    #[test]
    fn active_rows_hold_the_active_features() {
        use crate::variant::Chess;

        let of_rows = features_of_rows();
        for fen in [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "1k1rr3/pp1q1p2/2n1b2p/3pN1p1/3P1nP1/1BP2Q1P/PP3P2/2KRR3 w - - 0 1",
        ] {
            let pos = Position::<Chess>::from_fen(fen, false).unwrap();
            for us in [WHITE, BLACK] {
                let mut active = IndexList::new();
                append_active_indices(us, &pos, &mut active);
                active.as_mut_slice().sort_unstable();

                let mut lists = RowLists::new();
                list_active_rows(us, &pos, std::ptr::null(), &mut lists);
                let (removed, added) = lists.listed();
                assert!(removed.is_empty() && added.len() > 20);
                let feature = |row: &*const i8| of_rows[row.addr() / RowLists::ROW_SIZE];
                let mut found: Vec<u16> = added.iter().map(feature).collect();
                found.sort_unstable();
                assert_eq!(found, active.as_slice(), "{us:?} in {fen}");
            }
        }
    }

    /// Any squares and pieces, though no position holds most of them: a row
    /// listed starts within the weights, whose unused rows come after the
    /// threats' and the pawn pairs'.
    #[test]
    fn no_threat_leads_out_of_the_weights() {
        use crate::nnue::feature_transformer::THREAT_AND_PP_ROWS;

        for threat in 0..1 << 20 {
            let number = row_number(threat);
            let last = (number / 4) as usize | 3;
            assert!(number & 2 != 0 || last < THREAT_AND_PP_ROWS);
        }
    }
}
