//! Attack tables and sliding attacks.
//!
//! Every table is built during compilation. Sliding attacks are Stockfish's,
//! by hyperbola quintessence on every target, with AVX2 or WebAssembly's
//! SIMD128 where the build has them.
//!
//! A translation into Rust, modified for varifish in 2026, of Stockfish's
//! `attacks.h` and `attacks.cpp`: Stockfish, a UCI chess playing engine
//! derived from Glaurung 2.1, Copyright (C) 2004-2026 The Stockfish developers
//! (see AUTHORS), under the GNU General Public License, version 3 or later.

use crate::bitboard::*;
use crate::types::*;

/// The target square `step` away from `s`, or no square if the step leaves the
/// board.
const fn safe_destination(s: u8, step: i8) -> u64 {
    let to = s.wrapping_add(step as u8);
    let file_distance = (s & 7).abs_diff(to & 7);
    if to < 64 && file_distance <= 2 {
        1 << to
    } else {
        0
    }
}

const ROOK_DIRECTIONS: [Direction; 4] = [NORTH, SOUTH, EAST, WEST];
const BISHOP_DIRECTIONS: [Direction; 4] = [NORTH_EAST, SOUTH_EAST, SOUTH_WEST, NORTH_WEST];

/// The squares a rook or bishop on `sq` attacks with the board occupied as in
/// `occupied`: the slow reference the fast methods are built from.
pub const fn sliding_attack(pt: PieceType, sq: Square, occupied: u64) -> u64 {
    let directions = if pt.0 == ROOK.0 {
        ROOK_DIRECTIONS
    } else {
        BISHOP_DIRECTIONS
    };
    let mut attacks = 0;
    let mut i = 0;
    while i < 4 {
        let d = directions[i];
        let mut s = sq.0;
        loop {
            let dest = safe_destination(s, d);
            if dest == 0 {
                break;
            }
            attacks |= dest;
            if occupied & dest != 0 {
                break;
            }
            s = s.wrapping_add(d as u8);
        }
        i += 1;
    }
    attacks
}

const fn steps_attack(sq: u8, steps: [i8; 8]) -> u64 {
    let mut b = 0;
    let mut i = 0;
    while i < 8 {
        b |= safe_destination(sq, steps[i]);
        i += 1;
    }
    b
}

/// The squares from `sq` along directions `d1` and `d2` to the edges, without
/// `sq`.
const fn line_mask(sq: u8, d1: Direction, d2: Direction) -> u64 {
    let mut mask = 0;
    let directions = [d1, d2];
    let mut i = 0;
    while i < 2 {
        let d = directions[i];
        let mut s = sq;
        loop {
            let dest = safe_destination(s, d);
            if dest == 0 {
                break;
            }
            mask |= dest;
            s = s.wrapping_add(d as u8);
        }
        i += 1;
    }
    mask
}

/// The attacks of each piece type from each square on an empty board. Pawns
/// use the first two rows, indexed by color.
pub static PSEUDO_ATTACKS: [[Bitboard; SQUARE_NB]; PIECE_TYPE_NB] = {
    let mut attacks = [[Bitboard::EMPTY; SQUARE_NB]; PIECE_TYPE_NB];
    let mut s = 0;
    while s < SQUARE_NB {
        let sq = Square(s as u8);
        attacks[WHITE.0 as usize][s] = pawn_attacks_bb(WHITE, square_bb(sq));
        attacks[BLACK.0 as usize][s] = pawn_attacks_bb(BLACK, square_bb(sq));
        attacks[KING.idx()][s] = Bitboard(steps_attack(s as u8, [-9, -8, -7, -1, 1, 7, 8, 9]));
        attacks[KNIGHT.idx()][s] =
            Bitboard(steps_attack(s as u8, [-17, -15, -10, -6, 6, 10, 15, 17]));
        let bishop = sliding_attack(BISHOP, sq, 0);
        let rook = sliding_attack(ROOK, sq, 0);
        attacks[BISHOP.idx()][s] = Bitboard(bishop);
        attacks[ROOK.idx()][s] = Bitboard(rook);
        attacks[QUEEN.idx()][s] = Bitboard(bishop | rook);
        s += 1;
    }
    attacks
};

struct Lines {
    line: [[Bitboard; SQUARE_NB]; SQUARE_NB],
    between: [[Bitboard; SQUARE_NB]; SQUARE_NB],
    inverse_ray_pass: [[Bitboard; SQUARE_NB]; SQUARE_NB],
}

static LINES: Lines = {
    let mut lines = Lines {
        line: [[Bitboard::EMPTY; SQUARE_NB]; SQUARE_NB],
        between: [[Bitboard::EMPTY; SQUARE_NB]; SQUARE_NB],
        inverse_ray_pass: [[Bitboard::EMPTY; SQUARE_NB]; SQUARE_NB],
    };
    let mut s1 = 0;
    while s1 < SQUARE_NB {
        let sq1 = Square(s1 as u8);
        let pts = [BISHOP, ROOK];
        let mut i = 0;
        while i < 2 {
            let pt = pts[i];
            let empty1 = sliding_attack(pt, sq1, 0);
            let mut s2 = 0;
            while s2 < SQUARE_NB {
                let sq2 = Square(s2 as u8);
                if empty1 & (1 << s2) != 0 {
                    lines.line[s1][s2] =
                        Bitboard((empty1 & sliding_attack(pt, sq2, 0)) | (1 << s1) | (1 << s2));
                    lines.between[s1][s2] = Bitboard(
                        sliding_attack(pt, sq1, 1 << s2) & sliding_attack(pt, sq2, 1 << s1),
                    );
                    lines.inverse_ray_pass[s2][s1] =
                        Bitboard(empty1 & (sliding_attack(pt, sq2, 1 << s1) | (1 << s2)));
                }
                lines.between[s1][s2].0 |= 1 << s2;
                s2 += 1;
            }
            i += 1;
        }
        s1 += 1;
    }
    lines
};

/// The whole line through `s1` and `s2`, a rank, file or diagonal, or no
/// squares when they are not aligned.
#[inline(always)]
pub fn line_bb(s1: Square, s2: Square) -> Bitboard {
    LINES.line[s1.idx()][s2.idx()]
}

/// The segment from `s1` to `s2` without `s1` but with `s2`; just `s2` when
/// they are not aligned.
#[inline(always)]
pub fn between_bb(s1: Square, s2: Square) -> Bitboard {
    LINES.between[s1.idx()][s2.idx()]
}

/// The ray from `s1` through `s2` and beyond, without `s1`.
#[inline(always)]
pub fn ray_pass_bb(s1: Square, s2: Square) -> Bitboard {
    LINES.inverse_ray_pass[s2.idx()][s1.idx()]
}

/// The diagonal through `s`, without `s`.
#[inline(always)]
pub fn diag_mask_bb(s: Square) -> Bitboard {
    Bitboard(sliders::DUAL_MAGICS[s.idx()].mask_diag)
}

/// The anti-diagonal through `s`, without `s`.
#[inline(always)]
pub fn antidiag_mask_bb(s: Square) -> Bitboard {
    Bitboard(sliders::DUAL_MAGICS[s.idx()].mask_antidiag)
}

/// The attacks of piece type `pt` (not a pawn) from `s` on an empty board.
#[inline(always)]
pub fn pseudo_attacks(pt: PieceType, s: Square) -> Bitboard {
    PSEUDO_ATTACKS[pt.idx()][s.idx()]
}

/// The squares a pawn of color `c` on `s` attacks.
#[inline(always)]
pub fn pawn_attacks(c: Color, s: Square) -> Bitboard {
    PSEUDO_ATTACKS[c.idx()][s.idx()]
}

/// Bishop and rook attacks from `s` with the board occupied as in `occupied`,
/// both at once.
#[inline(always)]
pub fn both_attacks_bb(s: Square, occupied: Bitboard) -> (Bitboard, Bitboard) {
    let (bishop, rook) = sliders::both_attacks(s, occupied.0);
    (Bitboard(bishop), Bitboard(rook))
}

#[inline(always)]
pub fn bishop_attacks(s: Square, occupied: Bitboard) -> Bitboard {
    Bitboard(sliders::bishop_attacks(s, occupied.0))
}

#[inline(always)]
pub fn rook_attacks(s: Square, occupied: Bitboard) -> Bitboard {
    Bitboard(sliders::rook_attacks(s, occupied.0))
}

/// The attacks of piece type `pt` (not a pawn) from `s` with the board
/// occupied as in `occupied`. Sliding attacks stop at the first occupied
/// square.
#[inline(always)]
pub fn attacks_bb(pt: PieceType, s: Square, occupied: Bitboard) -> Bitboard {
    debug_assert!(pt != PAWN);
    match pt {
        BISHOP => bishop_attacks(s, occupied),
        ROOK => rook_attacks(s, occupied),
        QUEEN => {
            let (bishop, rook) = both_attacks_bb(s, occupied);
            bishop | rook
        }
        _ => pseudo_attacks(pt, s),
    }
}

/// The attacks of piece `pc` from `s`, pawns included.
#[inline(always)]
pub fn piece_attacks_bb(pc: Piece, s: Square, occupied: Bitboard) -> Bitboard {
    if pc.type_of() == PAWN {
        pawn_attacks(pc.color(), s)
    } else {
        attacks_bb(pc.type_of(), s, occupied)
    }
}

/// Sliding attacks by hyperbola quintessence, see
/// <https://www.chessprogramming.org/Hyperbola_Quintessence>. Files and both
/// diagonals reverse by a byte swap, since each of those lines has one square
/// per byte. Ranks, which a byte swap cannot reverse, come from a table
/// indexed by the rank's six inner squares (the edge squares never change the
/// attacks) and the slider's file. With AVX2 the three lines go in one
/// vector, and with WebAssembly's SIMD128 the diagonals in one and the file
/// in another; elsewhere they are computed one by one.
mod sliders {
    #[cfg(use_simd128)]
    use std::arch::wasm32::*;
    #[cfg(use_avx2)]
    use std::arch::x86_64::*;

    use super::{line_mask, sliding_attack};
    use crate::types::*;

    static RANK_ATTACKS: [[u8; FILE_NB]; 64] = {
        let mut table = [[0; FILE_NB]; 64];
        let mut occ6 = 0;
        while occ6 < 64 {
            let mut file = 0;
            while file < FILE_NB {
                table[occ6][file] =
                    sliding_attack(ROOK, Square(file as u8), (occ6 as u64) << 1) as u8;
                file += 1;
            }
            occ6 += 1;
        }
        table
    };

    /// The masks of a square's lines, without the square, and the square.
    /// The masks leave the slider out, so the hyperbola subtracts the square
    /// rather than twice it.
    #[repr(C, align(32))]
    pub(super) struct DualMagic {
        pub(super) mask_diag: u64,
        pub(super) mask_antidiag: u64,
        mask_file: u64,
        square: u64,
    }

    pub(super) static DUAL_MAGICS: [DualMagic; SQUARE_NB] = {
        let mut magics = [const {
            DualMagic {
                mask_diag: 0,
                mask_antidiag: 0,
                mask_file: 0,
                square: 0,
            }
        }; SQUARE_NB];
        let mut s = 0;
        while s < SQUARE_NB {
            let sq = s as u8;
            magics[s] = DualMagic {
                mask_diag: line_mask(sq, NORTH_EAST, SOUTH_WEST),
                mask_antidiag: line_mask(sq, NORTH_WEST, SOUTH_EAST),
                mask_file: line_mask(sq, NORTH, SOUTH),
                square: 1u64 << s,
            };
            s += 1;
        }
        magics
    };

    #[inline(always)]
    fn rank_attacks(s: Square, occupied: u64) -> u64 {
        let shift = s.0 as u32 & 56;
        let occ6 = ((occupied >> shift) & 0x7e) >> 1;
        (RANK_ATTACKS[occ6 as usize][s.idx() & 7] as u64) << shift
    }

    /// Bishop and rook attacks at once. Callers that need one of them leave
    /// the other for the compiler to drop.
    #[cfg(use_avx2)]
    #[inline(always)]
    pub fn both_attacks(s: Square, occupied: u64) -> (u64, u64) {
        let m = &DUAL_MAGICS[s.idx()];
        let rank_attacks = rank_attacks(s, occupied);
        // SAFETY: AVX2 is enabled for the whole build (this function exists
        // only then), and `DualMagic` is 32 bytes, 32-byte aligned, for the
        // aligned load.
        unsafe {
            // Byte swap within each 64-bit lane.
            let bswap = |v: __m256i| {
                _mm256_shuffle_epi8(
                    v,
                    _mm256_set_epi8(
                        8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
                        14, 15, 0, 1, 2, 3, 4, 5, 6, 7,
                    ),
                )
            };
            // Each lane holds a mask, and follows the scalar algorithm below.
            let mask = _mm256_load_si256((m as *const DualMagic).cast::<__m256i>());
            let rs = _mm256_set1_epi64x(m.square as i64);
            let rrs = bswap(rs);

            let o = _mm256_and_si256(mask, _mm256_set1_epi64x(occupied as i64));
            let fwd = _mm256_sub_epi64(o, rs);
            let rev = bswap(_mm256_sub_epi64(bswap(o), rrs));
            let result = _mm256_and_si256(_mm256_xor_si256(fwd, rev), mask);

            // Lanes 0 and 1: bishop attacks; lane 2: rook attacks along the
            // file.
            let diagonals = _mm256_castsi256_si128(result);
            let bishop = _mm_or_si128(diagonals, _mm_srli_si128::<8>(diagonals));
            let file = _mm256_extracti128_si256::<1>(result);

            (
                _mm_cvtsi128_si64(bishop) as u64,
                _mm_cvtsi128_si64(file) as u64 | rank_attacks,
            )
        }
    }

    /// Bishop and rook attacks at once, by WebAssembly's SIMD128, which has
    /// no scalar byte swap: the diagonals in one vector and the file in
    /// another, so that a bishop's or a rook's query computes only one.
    #[cfg(all(use_simd128, not(use_avx2)))]
    #[inline(always)]
    pub fn both_attacks(s: Square, occupied: u64) -> (u64, u64) {
        let m = &DUAL_MAGICS[s.idx()];
        let rank_attacks = rank_attacks(s, occupied);

        // Byte swap within each 64-bit lane.
        let bswap =
            |v: v128| i8x16_shuffle::<7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8>(v, v);

        let occ = i64x2_splat(occupied as i64);
        let rs = i64x2_splat(m.square as i64);
        let rrs = bswap(rs);

        // Two lanes of the scalar algorithm below
        let hyperbola2 = |mask: v128| {
            let o = v128_and(mask, occ);
            let fwd = i64x2_sub(o, rs);
            let rev = bswap(i64x2_sub(bswap(o), rrs));
            v128_and(v128_xor(fwd, rev), mask)
        };

        // Bishop: [diagonal, anti-diagonal]; rook: [file, none].
        let diags = hyperbola2(u64x2(m.mask_diag, m.mask_antidiag));
        let file = hyperbola2(u64x2(m.mask_file, 0));

        (
            u64x2_extract_lane::<0>(diags) | u64x2_extract_lane::<1>(diags),
            u64x2_extract_lane::<0>(file) | rank_attacks,
        )
    }

    /// Bishop and rook attacks at once, one line at a time.
    #[cfg(any(test, not(any(use_avx2, use_simd128))))]
    #[cfg_attr(test, allow(dead_code))]
    #[inline(always)]
    pub fn scalar_both_attacks(s: Square, occupied: u64) -> (u64, u64) {
        let m = &DUAL_MAGICS[s.idx()];
        let rr = m.square.swap_bytes();
        let hyperbola = |mask: u64| {
            let o = occupied & mask;
            (o.wrapping_sub(m.square) ^ o.swap_bytes().wrapping_sub(rr).swap_bytes()) & mask
        };
        (
            hyperbola(m.mask_diag) | hyperbola(m.mask_antidiag),
            hyperbola(m.mask_file) | rank_attacks(s, occupied),
        )
    }

    #[cfg(not(any(use_avx2, use_simd128)))]
    pub use scalar_both_attacks as both_attacks;

    #[inline(always)]
    pub fn bishop_attacks(s: Square, occupied: u64) -> u64 {
        both_attacks(s, occupied).0
    }

    #[inline(always)]
    pub fn rook_attacks(s: Square, occupied: u64) -> u64 {
        both_attacks(s, occupied).1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::misc::Prng;

    fn check_sliders(
        name: &str,
        bishop: impl Fn(Square, u64) -> u64,
        rook: impl Fn(Square, u64) -> u64,
    ) {
        let mut rng = Prng::new(1070372);
        for s in 0..64 {
            let sq = Square(s);
            for i in 0..1000 {
                // Sparse and dense occupancies, and the empty and full board.
                let occupied = match i {
                    0 => 0,
                    1 => !0,
                    _ if i % 2 == 0 => rng.rand64() & rng.rand64() & rng.rand64(),
                    _ => rng.rand64(),
                };
                assert_eq!(
                    bishop(sq, occupied),
                    sliding_attack(BISHOP, sq, occupied),
                    "{name}"
                );
                assert_eq!(
                    rook(sq, occupied),
                    sliding_attack(ROOK, sq, occupied),
                    "{name}"
                );
            }
        }
    }

    #[test]
    fn every_slider_method_matches_the_reference() {
        check_sliders(
            "scalar",
            |s, o| sliders::scalar_both_attacks(s, o).0,
            |s, o| sliders::scalar_both_attacks(s, o).1,
        );
        check_sliders(
            "active",
            |s, o| bishop_attacks(s, Bitboard(o)).0,
            |s, o| rook_attacks(s, Bitboard(o)).0,
        );
    }

    #[test]
    fn lines_between_and_rays() {
        assert_eq!(
            line_bb(Square::A1, Square::C3),
            diag_mask_bb(Square::A1) | Square::A1
        );
        assert_eq!(line_bb(Square::A1, Square::B3), Bitboard::EMPTY);
        assert_eq!(
            between_bb(Square::A1, Square::D4),
            Square::B2 | Square::C3 | Square::D4
        );
        assert_eq!(between_bb(Square::A1, Square::B3), square_bb(Square::B3));
        assert_eq!(between_bb(Square::E4, Square::E4), square_bb(Square::E4));
        assert_eq!(
            ray_pass_bb(Square::A1, Square::C1),
            pseudo_attacks(ROOK, Square::A1) & RANK_1_BB
        );
        assert_eq!(ray_pass_bb(Square::C3, Square::B2), Square::B2 | Square::A1);
        assert_eq!(
            antidiag_mask_bb(Square::H1),
            between_bb(Square::A8, Square::H1) ^ Square::H1 | Square::A8
        );
    }

    #[test]
    fn pseudo_attacks_count() {
        let total = |pt: PieceType| -> i32 {
            (0..64)
                .map(|s| pseudo_attacks(pt, Square(s)).popcount())
                .sum()
        };
        assert_eq!(total(KNIGHT), 336);
        assert_eq!(total(BISHOP), 560);
        assert_eq!(total(ROOK), 896);
        assert_eq!(total(KING), 420);
        assert_eq!(pawn_attacks(WHITE, Square::E4), Square::D5 | Square::F5);
        assert_eq!(pawn_attacks(BLACK, Square::A5), square_bb(Square::B4));
    }
}
