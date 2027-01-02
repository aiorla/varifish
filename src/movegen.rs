//! Legal move generation, in Stockfish's order.
//!
//! A translation into Rust, modified for varifish in 2026, of Stockfish's
//! `movegen.h` and `movegen.cpp`: Stockfish, a UCI chess playing engine
//! derived from Glaurung 2.1, Copyright (C) 2004-2026 The Stockfish developers
//! (see AUTHORS), under the GNU General Public License, version 3 or later.

use crate::attacks::*;
use crate::bitboard::*;
use crate::misc::ValueList;
use crate::position::Position;
use crate::types::*;
use crate::variant::Variant;

/// Which legal moves to generate. Atomic's CAPTURES and QUIETS are legal in
/// check too.
pub type GenType = u8;

/// Captures and queen promotions
pub const CAPTURES: GenType = 0;
/// Non-captures and underpromotions
pub const QUIETS: GenType = 1;
/// Check evasions
pub const EVASIONS: GenType = 2;
/// All legal moves
pub const ALL: GenType = 3;

/// Space for all legal moves, including drops. Crazyhouse can reach 462
/// moves in a single position (shakmaty's `zh-max-legals`).
pub const MOVE_LIST_SIZE: usize = 512;

pub type Moves = ValueList<Move, MOVE_LIST_SIZE>;

/// What a generator writes its moves to: a list of them, or of groups.
pub trait MoveSink {
    /// How many moves, or groups, it holds
    fn written(&self) -> usize;

    /// A move of a piece of type `pt`
    fn push(&mut self, pt: PieceType, m: Move);

    /// The moves of a piece of type `pt` from `from` to the squares of
    /// `to_bb`, which may be empty
    fn push_all(&mut self, pt: PieceType, from: Square, to_bb: Bitboard);

    /// The pawn moves to the squares of `to_bb`, which may be empty, from
    /// `offset` behind each
    fn push_pawns<V: Variant>(&mut self, to_bb: Bitboard, offset: Direction);

    /// The drops of a piece of type `pt` on the squares of `to_bb`
    fn push_drops(&mut self, pt: PieceType, to_bb: Bitboard);
}

impl MoveSink for Moves {
    #[inline(always)]
    fn written(&self) -> usize {
        self.len()
    }

    #[inline(always)]
    fn push(&mut self, _: PieceType, m: Move) {
        ValueList::push(self, m);
    }

    #[inline(always)]
    fn push_all(&mut self, _: PieceType, from: Square, to_bb: Bitboard) {
        splat_moves(self, from, to_bb);
    }

    #[inline(always)]
    fn push_pawns<V: Variant>(&mut self, to_bb: Bitboard, offset: Direction) {
        splat_pawn_moves::<V>(self, to_bb, offset);
    }

    #[inline(always)]
    fn push_drops(&mut self, pt: PieceType, to_bb: Bitboard) {
        for to in to_bb {
            ValueList::push(self, Move::make_drop(to, pt));
        }
    }
}

/// Moves of one type of piece: those of a piece, the pushes of all pawns by
/// one square or by two, or the drops of a piece.
#[derive(Clone, Copy)]
pub struct MoveGroup {
    pub targets: Bitboard,
    /// The square a piece leaves, and none for pushes and drops
    pub from: Bitboard,
    /// The move to a square is `first + step * square`.
    first: u32,
    step: u32,
    pub pt: PieceType,
}

impl MoveGroup {
    /// The move to `to`, one of the targets
    #[inline(always)]
    pub fn to(&self, to: Square) -> Move {
        Move(self.first.wrapping_add(self.step * to.0 as u32) as u16)
    }
}

/// The groups of quiet moves of a position. A side has at most two of
/// pushes, two of castling, five of drops, 40 of promotions, which Antichess
/// has five of a pawn, and one for each of its other pieces, in Crazyhouse
/// at most 31 less its promoting pawns.
pub type MoveGroups = ValueList<MoveGroup, 64>;

impl MoveSink for MoveGroups {
    #[inline(always)]
    fn written(&self) -> usize {
        self.len()
    }

    #[inline(always)]
    fn push(&mut self, pt: PieceType, m: Move) {
        ValueList::push(
            self,
            MoveGroup {
                targets: square_bb(m.to_sq()),
                from: square_bb(m.from_sq()),
                first: m.raw() as u32,
                step: 0,
                pt,
            },
        );
    }

    // Most pieces of an opening have no quiet moves. The next group then
    // takes the place of an empty one, which needs no branch.
    #[inline(always)]
    fn push_all(&mut self, pt: PieceType, from: Square, to_bb: Bitboard) {
        let group = MoveGroup {
            targets: to_bb,
            from: square_bb(from),
            first: Move::new(from, Square(0)).raw() as u32,
            step: 1,
            pt,
        };
        self.push_if(group, to_bb.any());
    }

    #[inline(always)]
    fn push_pawns<V: Variant>(&mut self, to_bb: Bitboard, offset: Direction) {
        // Move::new(to - offset, to) is 64 * (to - offset) + to.
        let group = MoveGroup {
            targets: to_bb,
            from: Bitboard::EMPTY,
            first: (-64 * offset as i32) as u32,
            step: 65,
            pt: PAWN,
        };
        self.push_if(group, to_bb.any());
    }

    #[inline(always)]
    fn push_drops(&mut self, pt: PieceType, to_bb: Bitboard) {
        let group = MoveGroup {
            targets: to_bb,
            from: Bitboard::EMPTY,
            first: Move::make_drop(Square(0), pt).raw() as u32,
            step: 1,
            pt,
        };
        self.push_if(group, to_bb.any());
    }
}

/// The legal moves of a kind in a position, in the order Stockfish generates
/// them in chess.
pub struct MoveList {
    moves: Moves,
}

impl MoveList {
    #[inline(always)]
    pub fn new<const T: GenType>(pos: &Position<impl Variant>) -> MoveList {
        let mut moves = Moves::new();
        pos.generate::<T>(&mut moves);
        MoveList { moves }
    }

    /// An empty list, for `generate` to fill where it lies, as the move
    /// picker does: a list returned from `new` may be copied whole.
    #[inline(always)]
    pub fn empty() -> MoveList {
        MoveList {
            moves: Moves::new(),
        }
    }

    /// Appends the legal moves of kind `T`.
    #[inline(always)]
    pub fn generate<const T: GenType>(&mut self, pos: &Position<impl Variant>) {
        pos.generate::<T>(&mut self.moves);
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.moves.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.moves.is_empty()
    }

    #[inline(always)]
    pub fn contains(&self, m: Move) -> bool {
        self.moves.contains(&m)
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[Move] {
        self.moves.as_slice()
    }

    #[inline(always)]
    pub fn iter(&self) -> std::slice::Iter<'_, Move> {
        self.moves.iter()
    }
}

impl<'a> IntoIterator for &'a MoveList {
    type Item = &'a Move;
    type IntoIter = std::slice::Iter<'a, Move>;

    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

/// Appends the legal chess moves of kind `T` to `moves`: CAPTURES (captures
/// and queen promotions), QUIETS (non-captures and underpromotions) or
/// EVASIONS, of which the side to move must be in check for EVASIONS only,
/// or ALL.
#[inline]
pub fn generate<const T: GenType, V: Variant>(pos: &Position<V>, moves: &mut impl MoveSink) {
    if T == ALL {
        if pos.checkers().any() {
            generate_all::<EVASIONS, V>(pos, moves);
        } else {
            generate_all::<CAPTURES, V>(pos, moves);
            generate_all::<QUIETS, V>(pos, moves);
        }
    } else {
        debug_assert!((T == EVASIONS) == pos.checkers().any());
        generate_all::<T, V>(pos, moves);
    }
}

/// The pawn moves to the squares of `to_bb` from `offset` behind each. With
/// Ice Lake's AVX-512, as Stockfish's avx512icl builds splat them, all in one
/// vector store: the squares compressed, widened to the moves' 16 bits, and
/// each origin made from its square. A side has at most 8 pawns, or 16 in
/// Crazyhouse, whose drops add more.
#[inline(always)]
#[cfg_attr(not(use_avx512icl), allow(clippy::extra_unused_type_parameters))]
fn splat_pawn_moves<V: Variant>(moves: &mut Moves, to_bb: Bitboard, offset: Direction) {
    #[cfg(use_avx512icl)]
    {
        use std::arch::x86_64::*;
        // One move for each pawn of a side
        let count = to_bb.popcount() as usize;
        // SAFETY: the build targets Ice Lake's AVX-512, and the store writes
        // eight moves, or 16 in Crazyhouse, the first `count` those of
        // `to_bb`.
        unsafe {
            let to = _mm512_castsi512_si128(compress_squares(to_bb));
            if V::CRAZYHOUSE {
                debug_assert!(count <= 16);
                let to = _mm256_cvtepi8_epi16(to);
                let from = _mm256_sub_epi16(to, _mm256_set1_epi16(offset as i16));
                let m = _mm256_or_si256(_mm256_slli_epi16::<6>(from), to);
                moves.extend_by_store(16, count, |p| _mm256_storeu_si256(p.cast(), m));
            } else {
                debug_assert!(count <= 8);
                let to = _mm_cvtepi8_epi16(to);
                let from = _mm_sub_epi16(to, _mm_set1_epi16(offset as i16));
                let m = _mm_or_si128(_mm_slli_epi16::<6>(from), to);
                moves.extend_by_store(8, count, |p| _mm_storeu_si128(p.cast(), m));
            }
        }
    }
    #[cfg(not(use_avx512icl))]
    for to in to_bb {
        moves.push(Move::new(to - offset, to));
    }
}

/// The moves from `from` to the squares of `to_bb`, with Ice Lake's AVX-512
/// in one vector store, as for pawns.
#[inline(always)]
fn splat_moves(moves: &mut Moves, from: Square, to_bb: Bitboard) {
    #[cfg(use_avx512icl)]
    {
        use std::arch::x86_64::*;
        // A queen has at most 27 moves.
        debug_assert!(to_bb.popcount() <= 32);
        let count = to_bb.popcount() as usize;
        // SAFETY: the build targets Ice Lake's AVX-512, and the store writes
        // 32 moves, the first `count` those of `to_bb`.
        unsafe {
            let to = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(compress_squares(to_bb)));
            let from = _mm512_set1_epi16(Move::new(from, Square(0)).0 as i16);
            let m = _mm512_or_si512(from, to);
            moves.extend_by_store(32, count, |p| _mm512_storeu_si512(p.cast(), m));
        }
    }
    #[cfg(not(use_avx512icl))]
    for to in to_bb {
        moves.push(Move::new(from, to));
    }
}

#[inline(always)]
fn make_promotions<const T: GenType, const ENEMY: bool>(
    moves: &mut impl MoveSink,
    to: Square,
    d: Direction,
) {
    let all = T == EVASIONS || T == ALL;
    let from = to - d;

    if T == CAPTURES || all {
        moves.push(PAWN, Move::make(PROMOTION, from, to, QUEEN));
    }

    if (T == CAPTURES && ENEMY) || (T == QUIETS && !ENEMY) || all {
        moves.push(PAWN, Move::make(PROMOTION, from, to, ROOK));
        moves.push(PAWN, Move::make(PROMOTION, from, to, BISHOP));
        moves.push(PAWN, Move::make(PROMOTION, from, to, KNIGHT));
    }
}

/// The pawn moves of the side `US` (0 for White, 1 for Black) to `target`.
#[inline(always)]
fn generate_pawn_moves<const US: u8, const T: GenType, V: Variant>(
    pos: &Position<V>,
    moves: &mut impl MoveSink,
    target: Bitboard,
) {
    debug_assert!(T != ALL);

    let us = Color(US);
    let them = !us;
    let t_rank7_bb = if US == WHITE.0 { RANK_7_BB } else { RANK_2_BB };
    let t_rank3_bb = if US == WHITE.0 { RANK_3_BB } else { RANK_6_BB };
    let up = pawn_push(us);
    let up_right = if US == WHITE.0 {
        NORTH_EAST
    } else {
        SOUTH_WEST
    };
    let up_left = if US == WHITE.0 {
        NORTH_WEST
    } else {
        SOUTH_EAST
    };

    let empty_squares = !pos.pieces();
    let enemies = if T == EVASIONS {
        pos.checkers()
    } else {
        pos.pieces_c(them)
    };
    let pinned = pos.blockers_for_king(us);
    let ksq = pos.king_square(us);

    let pawns_on_7 = pos.pieces_cpt(us, PAWN) & t_rank7_bb;
    let pawns_not_on_7 = pos.pieces_cpt(us, PAWN) & !t_rank7_bb;
    let pushable = !pinned | file_bb(ksq.file());
    let can_capture_left = !pinned | antidiag_mask_bb(ksq);
    let can_capture_right = !pinned | diag_mask_bb(ksq);

    // Single and double pawn pushes, no promotions
    if T != CAPTURES {
        let mut b1 = shift(pawns_not_on_7 & pushable, up) & empty_squares;
        let mut b2 = shift(b1 & t_rank3_bb, up) & empty_squares;

        // Consider only blocking squares
        if T == EVASIONS {
            b1 &= target;
            b2 &= target;
        }

        moves.push_pawns::<V>(b1, up);
        moves.push_pawns::<V>(b2, up + up);
    }

    // Promotions and underpromotions
    if pawns_on_7.any() {
        if T != QUIETS {
            let b1 = shift(pawns_on_7 & can_capture_right, up_right) & enemies;
            let b2 = shift(pawns_on_7 & can_capture_left, up_left) & enemies;

            for to in b1 {
                make_promotions::<T, true>(moves, to, up_right);
            }

            for to in b2 {
                make_promotions::<T, true>(moves, to, up_left);
            }
        }

        let mut b3 = shift(pawns_on_7 & pushable, up) & empty_squares;

        if T == EVASIONS {
            b3 &= target;
        }

        for to in b3 {
            make_promotions::<T, false>(moves, to, up);
        }
    }

    // Standard and en passant captures
    if T == CAPTURES || T == EVASIONS {
        let b1 = shift(pawns_not_on_7 & can_capture_right, up_right) & enemies;
        let b2 = shift(pawns_not_on_7 & can_capture_left, up_left) & enemies;

        moves.push_pawns::<V>(b1, up_right);
        moves.push_pawns::<V>(b2, up_left);

        let ep_sq = pos.ep_square();

        if ep_sq != Square::NONE {
            debug_assert!(ep_sq.rank() == relative_rank(us, RANK_6));

            let b1 = pawns_not_on_7
                & ((can_capture_right & shift(square_bb(ep_sq), -up_right))
                    | (can_capture_left & shift(square_bb(ep_sq), -up_left)));
            debug_assert!(b1.any());

            for from in b1 {
                moves.push(PAWN, Move::make(EN_PASSANT, from, ep_sq, KNIGHT));
            }
        }
    }
}

/// The moves of the pieces of type `PT`, neither pawns nor kings, to
/// `target`.
#[inline(always)]
fn generate_moves<const PT: u8, V: Variant>(
    pos: &Position<V>,
    moves: &mut impl MoveSink,
    target: Bitboard,
    us: Color,
) {
    let pt = PieceType(PT);
    debug_assert!(pt != KING && pt != PAWN);

    let ksq = pos.king_square(us);
    let pinned = pos.blockers_for_king(us);

    for from in pos.pieces_cpt(us, pt) & !pinned {
        let b = attacks_bb(pt, from, pos.pieces()) & target;
        moves.push_all(pt, from, b);
    }

    // Pinned knights cannot move.
    if pt != KNIGHT {
        for from in pos.pieces_cpt(us, pt) & pinned {
            let b = attacks_bb(pt, from, pos.pieces()) & target & line_bb(ksq, from);
            moves.push_all(pt, from, b);
        }
    }
}

#[inline(always)]
fn generate_all<const T: GenType, V: Variant>(pos: &Position<V>, moves: &mut impl MoveSink) {
    debug_assert!(T != ALL);

    let us = pos.side_to_move();
    let ksq = pos.king_square(us);
    let mut target = Bitboard::EMPTY;

    // Skip generating non-king moves when in double check
    if T != EVASIONS || !pos.checkers().more_than_one() {
        target = if T == EVASIONS {
            between_bb(ksq, pos.checkers().lsb())
        } else if T == CAPTURES {
            pos.pieces_c(!us)
        } else {
            !pos.pieces()
        };

        if us == WHITE {
            generate_pawn_moves::<{ WHITE.0 }, T, V>(pos, moves, target);
        } else {
            generate_pawn_moves::<{ BLACK.0 }, T, V>(pos, moves, target);
        }
        generate_moves::<{ KNIGHT.0 }, V>(pos, moves, target, us);
        generate_moves::<{ BISHOP.0 }, V>(pos, moves, target, us);
        generate_moves::<{ ROOK.0 }, V>(pos, moves, target, us);
        generate_moves::<{ QUEEN.0 }, V>(pos, moves, target, us);
    }

    if T == EVASIONS {
        target = !pos.pieces_c(us);
    }

    let b = pseudo_attacks(KING, ksq) & target;
    if b.any() {
        moves.push_all(KING, ksq, b & !pos.threats_by(ALL_PIECES));
    }

    if T == QUIETS && pos.can_castle(castling_rights_of(us, ANY_CASTLING)) {
        for cr in [
            castling_rights_of(us, KING_SIDE),
            castling_rights_of(us, QUEEN_SIDE),
        ] {
            if !pos.can_castle(cr) || pos.castling_impeded(cr) {
                continue;
            }

            let rook_square = pos.castling_rook_square(cr);
            let to = (if rook_square > ksq {
                Square::G1
            } else {
                Square::C1
            })
            .relative(us);

            if (between_bb(ksq, to) & pos.threats_by(ALL_PIECES)).is_empty()
                && !pos.blockers_for_king(us).has(rook_square)
            {
                moves.push(KING, Move::make(CASTLING, ksq, rook_square, KNIGHT));
            }
        }
    }
}
