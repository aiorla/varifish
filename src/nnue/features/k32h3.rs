//! The input features K32H3: the position of a perspective's own king (32
//! buckets) and a block of the heavy pieces on the board (3 states),
//! combined with the position of each piece, the board mirrored so that the
//! king is always on files e to h.
//!
//! A translation into Rust, modified for varifish in 2026, of Stockfish's
//! `nnue/features/k32h3.h` and `.cpp`: Stockfish, a UCI chess playing engine
//! derived from Glaurung 2.1, Copyright (C) 2004-2026 The Stockfish
//! developers (see AUTHORS), under the GNU General Public License, version 3
//! or later.

#[cfg(use_avx512icl)]
use crate::bitboard::{Bitboard, compress_squares};
#[cfg(use_avx512icl)]
use crate::misc::ValueList;
use crate::nnue::common::{ORIENT_TBL, RowLists};
use crate::position::Position;
use crate::types::*;
use crate::variant::Variant;

// Unique number for each piece type on each square
const PS_NONE: u16 = 0;
const PS_W_PAWN: u16 = 0;
const PS_B_PAWN: u16 = 64;
const PS_W_KNIGHT: u16 = 2 * 64;
const PS_B_KNIGHT: u16 = 3 * 64;
const PS_W_BISHOP: u16 = 4 * 64;
const PS_B_BISHOP: u16 = 5 * 64;
const PS_W_ROOK: u16 = 6 * 64;
const PS_B_ROOK: u16 = 7 * 64;
const PS_W_QUEEN: u16 = 8 * 64;
const PS_B_QUEEN: u16 = 9 * 64;
const PS_KING: u16 = 10 * 64;
const PS_NB: u16 = 11 * 64;

#[rustfmt::skip]
const PIECE_SQUARE_INDEX: [[u16; PIECE_NB]; COLOR_NB] = [
    // Convention: W - us, B - them
    // Viewed from other side, W and B are reversed
    [PS_NONE, PS_W_PAWN, PS_W_KNIGHT, PS_W_BISHOP, PS_W_ROOK, PS_W_QUEEN, PS_KING, PS_NONE,
     PS_NONE, PS_B_PAWN, PS_B_KNIGHT, PS_B_BISHOP, PS_B_ROOK, PS_B_QUEEN, PS_KING, PS_NONE],
    [PS_NONE, PS_B_PAWN, PS_B_KNIGHT, PS_B_BISHOP, PS_B_ROOK, PS_B_QUEEN, PS_KING, PS_NONE,
     PS_NONE, PS_W_PAWN, PS_W_KNIGHT, PS_W_BISHOP, PS_W_ROOK, PS_W_QUEEN, PS_KING, PS_NONE],
];

const fn b(v: u16) -> u16 {
    v * PS_NB
}

#[rustfmt::skip]
const KING_BUCKETS: [u16; SQUARE_NB] = [
    b(28), b(29), b(30), b(31), b(31), b(30), b(29), b(28),
    b(24), b(25), b(26), b(27), b(27), b(26), b(25), b(24),
    b(20), b(21), b(22), b(23), b(23), b(22), b(21), b(20),
    b(16), b(17), b(18), b(19), b(19), b(18), b(17), b(16),
    b(12), b(13), b(14), b(15), b(15), b(14), b(13), b(12),
    b( 8), b( 9), b(10), b(11), b(11), b(10), b( 9), b( 8),
    b( 4), b( 5), b( 6), b( 7), b( 7), b( 6), b( 5), b( 4),
    b( 0), b( 1), b( 2), b( 3), b( 3), b( 2), b( 1), b( 0),
];

pub struct K32H3;

/// Maximum number of simultaneously active features.
#[cfg(use_avx512icl)]
pub const MAX_ACTIVE_DIMENSIONS: usize = 32;
#[cfg(use_avx512icl)]
pub type IndexList = ValueList<u16, MAX_ACTIVE_DIMENSIONS>;

/// The piece-square block of each perspective.
pub type BlockState = [u8; COLOR_NB];

impl K32H3 {
    /// Hash value embedded in the evaluation file
    pub const HASH_VALUE: u32 = 0xab00_5cef;

    /// Piece-square block of a perspective, in order of increasing heavy
    /// material:
    ///   0: no rook or queen on the board,
    ///   1: some rook or queen on the board, but the opponent has no queen,
    ///   2: the opponent has a queen.
    pub const NUM_BLOCKS: usize = 3;

    /// Number of features per block (22,528 piece-squares)
    pub const BLOCK_DIMENSIONS: usize = SQUARE_NB / 2 * PS_NB as usize;

    /// Number of feature dimensions (67,584 piece-squares)
    pub const DIMENSIONS: usize = Self::NUM_BLOCKS * Self::BLOCK_DIMENSIONS;

    pub const fn block_offset(block: usize) -> usize {
        block * Self::BLOCK_DIMENSIONS
    }
}

/// The block of `perspective`'s features in a position of any variant: the
/// blocks count pieces only, shared by chess, Atomic, Three-check and
/// Crazyhouse.
#[inline(always)]
pub fn block_of<V: Variant>(pos: &Position<V>, perspective: Color) -> usize {
    if pos.count(!perspective, QUEEN) != 0 {
        2
    } else {
        pos.pieces_pt2(ROOK, QUEEN).any() as usize
    }
}

#[inline(always)]
pub fn block_state<V: Variant>(pos: &Position<V>) -> BlockState {
    [block_of(pos, WHITE) as u8, block_of(pos, BLACK) as u8]
}

#[repr(align(64))]
struct Offsets([[[u16; PIECE_NB]; SQUARE_NB]; COLOR_NB]);

static OFFSETS: Offsets = {
    let mut table = [[[0; PIECE_NB]; SQUARE_NB]; COLOR_NB];
    let mut c = 0;
    while c < COLOR_NB {
        let mut sq = 0;
        while sq < SQUARE_NB {
            let flip = 56 * c as u16;
            let orient = ORIENT_TBL[sq] as u16 ^ flip;
            let king_bucket = KING_BUCKETS[sq ^ flip as usize];
            let mut piece_index = 0;
            while piece_index < PIECE_NB {
                table[c][sq][piece_index] =
                    PIECE_SQUARE_INDEX[c][piece_index] + king_bucket + orient;
                piece_index += 1;
            }
            sq += 1;
        }
        c += 1;
    }
    Offsets(table)
};

/// Index of a feature within its block for a given king position and
/// another piece on some square: always less than BLOCK_DIMENSIONS, as the
/// offsets leave the low six bits to the square.
#[inline(always)]
pub fn make_index(perspective: Color, s: Square, pc: Piece, ksq: Square) -> u16 {
    s.idx() as u16 ^ OFFSETS.0[perspective.idx()][ksq.idx()][pc.idx()]
}

/// Writes the indices of the pieces of `old_pieces` on the squares of
/// `removed_bb` to `removed`, and of those of `new_pieces` on the squares of
/// `added_bb` to `added`, each list in one vector store: Stockfish's
/// `write_indices` for Ice Lake's AVX-512.
#[cfg(use_avx512icl)]
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn write_indices(
    old_pieces: &[Piece; SQUARE_NB],
    new_pieces: &[Piece; SQUARE_NB],
    removed_bb: Bitboard,
    added_bb: Bitboard,
    perspective: Color,
    ksq: Square,
    removed: &mut IndexList,
    added: &mut IndexList,
) {
    use std::arch::x86_64::*;

    let offsets = &OFFSETS.0[perspective.idx()][ksq.idx()];
    // SAFETY: the build targets Ice Lake's AVX-512, the boards are 64 bytes
    // and the offsets 16 u16, and each store writes 32 indices, the first
    // those of its bitboard's squares, at most 32 as the pieces are.
    unsafe {
        // Each piece's offset, which leaves the low six bits to the square
        let offsets = _mm512_castsi256_si512(_mm256_loadu_si256(offsets.as_ptr().cast()));
        let indices = |bb: Bitboard, pieces: &[Piece; SQUARE_NB]| {
            let pieces = _mm512_loadu_si512(pieces.as_ptr().cast());
            let squares = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(compress_squares(bb)));
            let pieces = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(_mm512_maskz_compress_epi8(
                bb.0, pieces,
            )));
            _mm512_xor_si512(squares, _mm512_permutexvar_epi16(pieces, offsets))
        };
        let removed_indices = indices(removed_bb, old_pieces);
        let added_indices = indices(added_bb, new_pieces);
        removed.extend_by_store(32, removed_bb.popcount() as usize, |p| {
            _mm512_storeu_si512(p.cast(), removed_indices)
        });
        added.extend_by_store(32, added_bb.popcount() as usize, |p| {
            _mm512_storeu_si512(p.cast(), added_indices)
        });
    }
}

/// Lists the row of a piece, of those of its block at `weights`.
#[inline(always)]
pub fn list_row(
    perspective: Color,
    ksq: Square,
    (s, pc): (Square, Piece),
    weights: *const i8,
    lists: &mut RowLists,
    add: bool,
) {
    let index = make_index(perspective, s, pc, ksq);
    let row = RowLists::fetched_row(weights, usize::from(index));
    lists.push(row, add, true);
}

/// Lists the rows of recently changed features, of those of their block at
/// `weights`: the other way round if the move is taken back.
#[inline(always)]
pub fn list_changed_rows<V: Variant>(
    perspective: Color,
    ksq: Square,
    diff: &DirtyPiece,
    weights: *const i8,
    lists: &mut RowLists,
    take_back: bool,
) {
    let mut push = |s: Square, pc: Piece, add: bool| {
        list_row(perspective, ksq, (s, pc), weights, lists, add != take_back);
    };

    if !V::CRAZYHOUSE || diff.from != Square::NONE {
        push(diff.from, diff.pc, false);
    }
    if diff.to != Square::NONE {
        push(diff.to, diff.pc, true);
    }

    if diff.remove_sq != Square::NONE {
        push(diff.remove_sq, diff.remove_pc, false);
    }

    if diff.add_sq != Square::NONE {
        push(diff.add_sq, diff.add_pc, true);
    }
}

/// Returns whether the change stored in this DirtyPiece means that a full
/// accumulator refresh is required: a move of the perspective's king, or a
/// change of its block from `block_before` to `block_after`.
#[inline(always)]
pub fn requires_refresh(
    diff: &DirtyPiece,
    perspective: Color,
    block_before: usize,
    block_after: usize,
) -> bool {
    diff.pc == make_piece(perspective, KING) || block_before != block_after
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn indices_fill_a_block_and_mirror_the_board() {
        let mut seen = vec![false; K32H3::BLOCK_DIMENSIONS];
        for c in [WHITE, BLACK] {
            for ksq in 0..64 {
                for pc in PIECES {
                    for s in 0..64 {
                        let index = make_index(c, Square(s), pc, Square(ksq));
                        assert!(usize::from(index) < K32H3::BLOCK_DIMENSIONS);
                        seen[usize::from(index)] = true;
                        // Mirroring the board and swapping colors for Black
                        // leaves the index unchanged.
                        let mirrored = make_index(!c, Square(s ^ 56), !pc, Square(ksq ^ 56));
                        assert_eq!(index, mirrored);
                        let flipped = make_index(c, Square(s ^ 7), pc, Square(ksq ^ 7));
                        assert_eq!(index, flipped);
                    }
                }
            }
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn blocks_grow_with_the_heavy_pieces() {
        for (fen, white, black) in [
            ("4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3 w - - 0 1", 0, 0),
            ("4k3/8/8/8/8/8/8/R3K3 w - - 0 1", 1, 1),
            ("4k3/8/8/8/8/8/8/3QK3 w - - 0 1", 1, 2),
            ("3qk3/8/8/8/8/8/8/3QK3 w - - 0 1", 2, 2),
        ] {
            let pos = Position::<crate::variant::Chess>::from_fen(fen, false).unwrap();
            assert_eq!(
                [block_of(&pos, WHITE), block_of(&pos, BLACK)],
                [white, black]
            );
        }
    }
}
