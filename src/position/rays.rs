//! Ice Lake AVX-512 threat updates, translated from Stockfish's geometry.h
//! and position.cpp, modified for varifish in 2026. Stockfish, a UCI chess
//! playing engine derived from Glaurung 2.1, Copyright (C) 2004-2026 The
//! Stockfish developers (see AUTHORS), GPL version 3 or later.
//!
//! Group the mailbox around one square into eight rays, in clockwise order
//! from north. Each ray holds a knight jump and seven squares in order of
//! distance. Opposite rays are 32 bytes apart.

use std::arch::x86_64::*;

use crate::misc::ValueList;
use crate::types::*;

// A permutation is one full cache line. Never split the load across two.
#[repr(C, align(64))]
struct Permutations([[u8; 64]; 64]);

static SQUARES: Permutations = {
    // (rank, file) for each direction and its knight jump.
    let directions = [
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
        (-1, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
    ];
    let jumps = [
        (2, -1),
        (2, 1),
        (1, 2),
        (-1, 2),
        (-2, 1),
        (-2, -1),
        (-1, -2),
        (1, -2),
    ];
    let mut table = [[Square::NONE.0; 64]; 64];
    let mut s = 0;
    while s < 64 {
        let mut i = 0;
        while i < 64 {
            let d = (i % 8) as i32;
            let (dr, df) = directions[i / 8];
            let (dr, df) = if d == 0 {
                jumps[i / 8]
            } else {
                (dr * d, df * d)
            };
            let r = (s / 8) as i32 + dr;
            let f = (s % 8) as i32 + df;
            if r >= 0 && r < 8 && f >= 0 && f < 8 {
                table[s][i] = (8 * r + f) as u8;
            }
            i += 1;
        }
        s += 1;
    }
    Permutations(table)
};

// One bit per piece type, with the pawns distinguished by color.
const WP: u8 = 1;
const BP: u8 = 2;
const N: u8 = 4;
const B: u8 = 8;
const R: u8 = 16;
const Q: u8 = 32;
const K: u8 = 64;
const NON_KINGS: u8 = WP | BP | N | B | R | Q;
const PIECE_BITS: [u8; 16] = [0, WP, N, B, R, Q, K, 0, 0, BP, N, B, R, Q, K, 0];
const JUMPS: u64 = 0x0101_0101_0101_0101;
const DIAGONALS: u64 = 0xfe00_fe00_fe00_fe00;
const ORTHOGONALS: u64 = 0x00fe_00fe_00fe_00fe;
const ATTACKS: [u64; 16] = [
    0,
    (2 << 8) | (2 << 56),
    JUMPS,
    DIAGONALS,
    ORTHOGONALS,
    !JUMPS,
    0,
    0,
    0,
    (2 << 24) | (2 << 40),
    JUMPS,
    DIAGONALS,
    ORTHOGONALS,
    !JUMPS,
    0,
    0,
];

// Which pairs the network includes, indexed by the piece on the focus square.
const TARGETS: [u8; 7] = [
    0,
    N | R,
    NON_KINGS,
    NON_KINGS ^ Q,
    NON_KINGS ^ Q,
    NON_KINGS,
    0,
];
const ATTACKERS: [u8; 7] = [
    0,
    N | B | R | Q,
    NON_KINGS,
    N | B | R | Q,
    NON_KINGS,
    N | Q,
    0,
];

const SLIDERS: [u8; 64] = {
    let mut mask = [0; 64];
    let mut i = 0;
    while i < 64 {
        if i % 8 != 0 {
            mask[i] = if i % 16 < 8 { R | Q } else { B | Q };
        }
        i += 1;
    }
    mask
};

const INCOMING: [u8; 64] = {
    let mut mask = SLIDERS;
    let mut i = 0;
    while i < 64 {
        mask[i] = N;
        i += 8;
    }
    mask[9] |= BP;
    mask[57] |= BP;
    mask[25] |= WP;
    mask[41] |= WP;
    mask
};

/// Fill bits 1..7 in each byte with a nonempty ray. The input has at most
/// one bit per byte, never the knight bit.
#[inline(always)]
fn fill(mask: u64) -> u64 {
    let high = (mask + 0x7e7e_7e7e_7e7e_7e7e) & 0x8080_8080_8080_8080;
    high - (high >> 7)
}

struct Rays {
    squares: __m512i,
    pieces: __m512i,
    bits: __m512i,
    closest: u64,
}

impl Rays {
    #[inline(always)]
    fn new(board: __m512i, s: Square) -> Self {
        // SAFETY: this module targets AVX-512 ICL. Each row starts on a
        // 64-byte boundary and spans 64 bytes. The piece table has 16
        // bytes. Off-board lanes are masked out.
        unsafe {
            let squares = _mm512_load_si512(SQUARES.0[s.idx()].as_ptr().cast());
            let pieces = _mm512_permutexvar_epi8(squares, board);
            let valid = _mm512_cmpneq_epi8_mask(squares, _mm512_set1_epi8(Square::NONE.0 as i8));
            let lut = _mm512_broadcast_i32x4(_mm_loadu_si128(PIECE_BITS.as_ptr().cast()));
            let bits = _mm512_maskz_shuffle_epi8(valid, lut, pieces);
            // Sentinels prevent borrows crossing bytes. Keep each occupied
            // knight square and the first blocker on each ray.
            let occupied = _mm512_test_epi8_mask(bits, bits);
            let marked = occupied | 0x8181_8181_8181_8181;
            let closest = occupied & !(marked - 0x0303_0303_0303_0303);
            Self {
                squares,
                pieces,
                bits,
                closest,
            }
        }
    }

    #[inline(always)]
    fn direct<const CAP: usize>(
        &self,
        pc: Piece,
        s: Square,
        add: bool,
        list: &mut ValueList<DirtyThreat, CAP>,
    ) {
        let pt = pc.type_of().idx();
        // SAFETY: INCOMING has one byte per lane.
        unsafe {
            let outgoing = self.closest
                & ATTACKS[pc.idx()]
                & _mm512_test_epi8_mask(self.bits, _mm512_set1_epi8(TARGETS[pt] as i8));
            let attacks = _mm512_and_si512(self.bits, _mm512_loadu_si512(INCOMING.as_ptr().cast()));
            let incoming = self.closest
                & _mm512_test_epi8_mask(attacks, _mm512_set1_epi8(ATTACKERS[pt] as i8));
            self.write::<true, _>(
                outgoing,
                DirtyThreat::new(pc, NO_PIECE, s, Square(0), add),
                list,
            );
            self.write::<false, _>(
                incoming,
                DirtyThreat::new(NO_PIECE, pc, Square(0), s, add),
                list,
            );
        }
    }

    #[inline(always)]
    fn write<const OUTGOING: bool, const CAP: usize>(
        &self,
        mask: u64,
        template: DirtyThreat,
        list: &mut ValueList<DirtyThreat, CAP>,
    ) {
        // At most eight knight jumps and eight rays, with pawns taking
        // the place of sliders on the diagonals.
        let count = mask.count_ones() as usize;
        debug_assert!(count <= 16);
        // SAFETY: the first count packed lanes are threats. The list
        // reserves a full vector for the store.
        unsafe {
            let compress = |v| {
                _mm512_cvtepu8_epi32(_mm512_castsi512_si128(_mm512_maskz_compress_epi8(mask, v)))
            };
            let squares = compress(self.squares);
            let pieces = compress(self.pieces);
            let (squares, pieces) = if OUTGOING {
                (
                    _mm512_slli_epi32::<{ DirtyThreat::THREATENED_SQ_OFFSET }>(squares),
                    _mm512_slli_epi32::<{ DirtyThreat::THREATENED_PC_OFFSET }>(pieces),
                )
            } else {
                (
                    _mm512_slli_epi32::<{ DirtyThreat::PC_SQ_OFFSET }>(squares),
                    _mm512_slli_epi32::<{ DirtyThreat::PC_OFFSET }>(pieces),
                )
            };
            let threats = _mm512_ternarylogic_epi32::<0xfe>(
                _mm512_set1_epi32(template.raw() as i32),
                squares,
                pieces,
            );
            list.extend_by_store(16, count, |p| _mm512_storeu_si512(p.cast(), threats));
        }
    }

    /// Opening a line adds the attack on the opposite blocker. Closing it
    /// removes that attack. Keep the exact feature pairs even when the
    /// blocker is a queen, which only a queen can threaten along a ray.
    #[inline(always)]
    fn through<const CAP: usize>(
        &self,
        exclude: Option<Square>,
        add: bool,
        list: &mut ValueList<DirtyThreat, CAP>,
    ) {
        // SAFETY: SLIDERS has 64 bytes. We write at most one threat per ray.
        unsafe {
            let mut closest = self.closest & !JUMPS;
            if let Some(peer) = exclude {
                closest &= _mm512_cmpneq_epi8_mask(self.squares, _mm512_set1_epi8(peer.0 as i8));
            }
            let queens =
                fill(closest & _mm512_test_epi8_mask(self.bits, _mm512_set1_epi8(Q as i8)));
            let sliders = closest
                & _mm512_test_epi8_mask(self.bits, _mm512_loadu_si512(SLIDERS.as_ptr().cast()));
            let victims = (closest
                & _mm512_test_epi8_mask(self.bits, _mm512_set1_epi8(NON_KINGS as i8)))
            .rotate_left(32);
            let pairs = fill(sliders) & fill(victims) & (!queens.rotate_left(32) | queens);
            if pairs == 0 {
                return;
            }
            let sliders = sliders & pairs;
            let victims = victims & pairs;
            let count = sliders.count_ones() as usize;
            debug_assert_eq!(victims.count_ones() as usize, count);
            debug_assert!(count <= 8);

            let extract = |mask, v| {
                _mm256_cvtepu8_epi32(_mm512_castsi512_si128(_mm512_maskz_compress_epi8(mask, v)))
            };
            let flip = |v| _mm512_shuffle_i64x2::<0x4e>(v, v);
            let from = extract(sliders, self.squares);
            let to = extract(victims, flip(self.squares));
            let pc = extract(sliders, self.pieces);
            let victim = extract(victims, flip(self.pieces));
            let squares = _mm256_or_si256(
                _mm256_slli_epi32::<{ DirtyThreat::PC_SQ_OFFSET as i32 }>(from),
                _mm256_slli_epi32::<{ DirtyThreat::THREATENED_SQ_OFFSET as i32 }>(to),
            );
            let pieces = _mm256_or_si256(
                _mm256_slli_epi32::<{ DirtyThreat::PC_OFFSET as i32 }>(pc),
                _mm256_slli_epi32::<{ DirtyThreat::THREATENED_PC_OFFSET as i32 }>(victim),
            );
            let flag = DirtyThreat::new(NO_PIECE, NO_PIECE, Square(0), Square(0), add);
            let threats = _mm256_or_si256(
                _mm256_or_si256(squares, pieces),
                _mm256_set1_epi32(flag.raw() as i32),
            );
            list.extend_by_store(8, count, |p| _mm256_storeu_si256(p.cast(), threats));
        }
    }
}

#[inline(never)]
pub(super) fn put_or_remove<const CAP: usize>(
    board: &[Piece; 64],
    pc: Piece,
    s: Square,
    put: bool,
    list: &mut ValueList<DirtyThreat, CAP>,
) {
    // SAFETY: the mailbox is exactly 64 initialized bytes.
    let rays = Rays::new(unsafe { _mm512_loadu_si512(board.as_ptr().cast()) }, s);
    if pc.type_of() != KING {
        rays.direct(pc, s, put, list);
    }
    rays.through(None, !put, list);
}

// Only captures that promote still replace a piece separately.
#[inline(never)]
pub(super) fn replace(
    board: &[Piece; 64],
    old: Piece,
    pc: Piece,
    s: Square,
    list: &mut DirtyThreats,
) {
    // The square stays occupied. Its neighbours and blocked rays do not change.
    // SAFETY: the mailbox is exactly 64 initialized bytes.
    let rays = Rays::new(unsafe { _mm512_loadu_si512(board.as_ptr().cast()) }, s);
    rays.direct(old, s, false, list);
    rays.direct(pc, s, true, list);
}

// Use a single mailbox load and store for both quiet moves and captures.
#[inline(always)]
fn relocate(board: &mut [Piece; 64], pc: Piece, from: Square, to: Square) -> (Rays, Rays) {
    // SAFETY: both load and store cover exactly the 64-byte mailbox.
    unsafe {
        let before = _mm512_loadu_si512(board.as_ptr().cast());
        let after = _mm512_mask_mov_epi8(before, 1 << from.0, _mm512_setzero_si512());
        let after = _mm512_mask_mov_epi8(after, 1 << to.0, _mm512_set1_epi8(pc.0 as i8));
        _mm512_storeu_si512(board.as_mut_ptr().cast(), after);
        (Rays::new(before, from), Rays::new(after, to))
    }
}

#[inline(always)]
pub(super) fn capture(
    board: &mut [Piece; 64],
    pc: Piece,
    captured: Piece,
    from: Square,
    to: Square,
    list: &mut DirtyThreats,
) {
    let (src, dst) = relocate(board, pc, from, to);
    // Remove the mover first, including newly opened lines to the victim.
    // Then replace the victim on a square that never becomes empty.
    if pc.type_of() != KING {
        src.direct(pc, from, false, list);
    }
    src.through(None, true, list);
    dst.direct(captured, to, false, list);
    if pc.type_of() != KING {
        dst.direct(pc, to, true, list);
    }
}

#[inline(always)]
pub(super) fn move_piece<const CAP: usize>(
    board: &mut [Piece; 64],
    pc: Piece,
    from: Square,
    to: Square,
    list: &mut ValueList<DirtyThreat, CAP>,
) {
    let (src, dst) = relocate(board, pc, from, to);
    if pc.type_of() != KING {
        src.direct(pc, from, false, list);
        dst.direct(pc, to, true, list);
    }
    src.through(Some(to), true, list);
    dst.through(Some(from), false, list);
}
