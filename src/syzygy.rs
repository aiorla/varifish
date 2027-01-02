//! Syzygy endgame tablebases: the WDL tables that the search probes and the
//! DTZ tables that rank the moves at the root. Each variant reads its own
//! tables: chess the .rtbw and .rtbz files, Atomic the .atbw and .atbz files
//! (in which kings may stand next to each other and a capture may explode a
//! king), and Antichess the .gtbw/.stbw and .gtbz/.stbz files (in which
//! captures are compulsory, kings are ordinary pieces, and losing all pieces
//! or being stalemated wins).
//!
//! A translation into Rust, modified for varifish in 2026, of Stockfish's
//! `syzygy/tbprobe.h` and `.cpp`, with the Atomic changes of
//! Atomic-Stockfish's (https://github.com/Belzedar94/Atomic-Stockfish) and the
//! Antichess encodings of Fairy-Stockfish / `shakmaty-syzygy` (Niklas Fiekas,
//! GPL-3.0-or-later):
//! Stockfish, a UCI chess playing engine derived from Glaurung 2.1, Copyright
//! (C) 2004-2026 The Stockfish developers (see AUTHORS), under the GNU
//! General Public License, version 3 or later.
//!
//! Atomic-Stockfish took this code from an older Stockfish. varifish keeps
//! Stockfish's later checks of the files, which reject a corrupt table when
//! it is mapped rather than read past its end, and stops on a table whose
//! magic is wrong, as Stockfish does, where Atomic-Stockfish takes it for a
//! missing one.

use std::cmp::Ordering;
use std::collections::HashMap;
use std::fs::File;
use std::marker::PhantomData;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use crate::bitboard::{Bitboard, edge_distance};
use crate::movegen::{ALL, MoveList};
use crate::position::{Position, material_key_of};
use crate::search::{RootMove, UpdateInfoString};
use crate::types::*;
use crate::variant::{Antichess, Atomic, Chess, Crazyhouse, ThreeCheck, Variant, VariantKind};
use crate::varibases::Varibases;

/// How a variant's tables are stored and indexed.
pub struct SyzygyFormat {
    /// The suffixes of the WDL and the DTZ files
    pub suffixes: [&'static str; 2],
    /// Alternate suffixes for pawnless tables (Antichess `.stbw`/`.stbz`)
    pub pawnless_suffixes: Option<[&'static str; 2]>,
    /// The first bytes of the WDL and the DTZ files
    pub magics: [[u8; 4]; 2],
    /// Alternate magic bytes for pawnless tables (Antichess `.stbw`/`.stbz`)
    pub pawnless_magics: Option<[[u8; 4]; 2]>,
    /// The most pieces of a table
    pub max_pieces: usize,
    /// Whether the kings may stand next to each other, which places the
    /// kings of a table without other unique pieces in 518 ways, rather
    /// than chess's 462.
    pub connected_kings: bool,
    /// Whether every non-terminal position has exactly one king per side.
    pub one_king: bool,
    /// Whether captures are compulsory (Antichess).
    pub captures_compulsory: bool,
}

/// Chess's tables, of up to 7 pieces
pub const CHESS: SyzygyFormat = SyzygyFormat {
    suffixes: [".rtbw", ".rtbz"],
    pawnless_suffixes: None,
    magics: [[0x71, 0xE8, 0x23, 0x5D], [0xD7, 0x66, 0x0C, 0xA5]],
    pawnless_magics: None,
    max_pieces: 7,
    connected_kings: false,
    one_king: true,
    captures_compulsory: false,
};

/// Atomic's tables, of up to 6 pieces, which are all that were published:
/// a 7-piece Atomic format would place the kings differently.
pub const ATOMIC: SyzygyFormat = SyzygyFormat {
    suffixes: [".atbw", ".atbz"],
    pawnless_suffixes: None,
    magics: [[0x55, 0x8D, 0xA4, 0x49], [0x91, 0xA9, 0x5E, 0xEB]],
    pawnless_magics: None,
    max_pieces: 6,
    connected_kings: true,
    one_king: true,
    captures_compulsory: false,
};

/// Three-check has no Syzygy tablebases.
pub const THREE_CHECK: SyzygyFormat = SyzygyFormat {
    suffixes: ["", ""],
    pawnless_suffixes: None,
    magics: [[0; 4]; 2],
    pawnless_magics: None,
    max_pieces: 0,
    connected_kings: false,
    one_king: true,
    captures_compulsory: false,
};

/// Crazyhouse has no Syzygy tablebases.
pub const CRAZYHOUSE: SyzygyFormat = THREE_CHECK;

/// Antichess's tables, of up to 6 pieces: giveaway (`.gtbw`/`.gtbz`, pawned or
/// pawnless) and suicide (`.stbw`/`.stbz`, pawnless).
pub const ANTICHESS: SyzygyFormat = SyzygyFormat {
    suffixes: [".gtbw", ".gtbz"],
    pawnless_suffixes: Some([".stbw", ".stbz"]),
    magics: [[0xBC, 0x55, 0xBC, 0x21], [0xD6, 0xF5, 0x1B, 0x50]],
    pawnless_magics: Some([[0x7B, 0xF6, 0x93, 0x15], [0xE4, 0xCF, 0xE7, 0x23]]),
    max_pieces: 6,
    connected_kings: true,
    one_king: false,
    captures_compulsory: true,
};

/// The most pieces of the tables of any variant
const TBPIECES: usize = 7;
/// Max DTZ supported times 2, large enough to deal with the syzygy TB limit.
const MAX_DTZ: i32 = 1 << 18;

/// A WDL score, from the point of view of the side to move
pub type WdlScore = i32;
/// Loss
pub const WDL_LOSS: WdlScore = -2;
/// Loss, but draw under 50-move rule
pub const WDL_BLESSED_LOSS: WdlScore = -1;
/// Draw
pub const WDL_DRAW: WdlScore = 0;
/// Win, but draw under 50-move rule
pub const WDL_CURSED_WIN: WdlScore = 1;
/// Win
pub const WDL_WIN: WdlScore = 2;

/// Internal probing state for compulsory-capture variants (Antichess).
#[derive(Clone, Copy, PartialEq, Eq)]
enum AntiState {
    Normal,
    ZeroingBestMove,
    Threat,
}

/// Possible states after a probing operation
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbeState {
    /// Probe failed (missing file table)
    Fail = 0,
    /// Probe successful
    Ok = 1,
    /// DTZ should check the other side
    ChangeStm = -1,
    /// Best move zeroes DTZ (capture or pawn move)
    ZeroingBestMove = 2,
}

/// How the tablebases are probed in a search.
#[derive(Clone, Copy, Debug, Default)]
pub struct TbConfig {
    pub cardinality: i32,
    pub root_in_tb: bool,
    /// A zero probing limit can also mean a WDL draw or loss.
    pub dtz_ranked: bool,
    pub use_rule50: bool,
    pub probe_depth: Depth,
}

/// The options that steer probing: SyzygyProbeDepth, Syzygy50MoveRule and
/// SyzygyProbeLimit.
#[derive(Clone, Copy, Debug)]
pub struct SyzygyOptions {
    pub probe_depth: Depth,
    pub rule50: bool,
    pub probe_limit: i32,
}

impl Default for SyzygyOptions {
    fn default() -> Self {
        SyzygyOptions {
            probe_depth: 1,
            rule50: true,
            probe_limit: 7,
        }
    }
}

/// Whether every legal move from a quiet losing Antichess position either
/// zeroes (pawn move) or leaves the opponent stalemated, so its true DTZ is
/// -1 ply even when `.gtbz` stores a don't-care / `SINGLE_VALUE` value.
fn is_antichess_loss_in_one<V: Variant>(pos: &mut Position<V>) -> bool {
    if !pos.pieces_pt(PAWN).any() {
        return false;
    }
    let mut scratch = V::Dirties::default();
    for &m in &MoveList::new::<ALL>(pos) {
        if pos.capture(m) || pos.moved_piece(m).type_of() == PAWN {
            continue;
        }
        pos.make_move(m, &mut scratch);
        let opp_has_move = pos.antichess_has_legal_move();
        pos.undo_move(m);
        if opp_has_move {
            return false;
        }
    }
    true
}

// Each table has a set of flags: all of them refer to DTZ tables, the last one
// to WDL tables
const STM: u8 = 1;
const MAPPED: u8 = 2;
const WIN_PLIES: u8 = 4;
const LOSS_PLIES: u8 = 8;
const WIDE: u8 = 16;
const SINGLE_VALUE: u8 = 128;

const WDL: usize = 0;
const DTZ: usize = 1;

const PIECE_TO_CHAR: &[u8; 16] = b" PNBRQK  pnbrqk ";

const WDL_TO_VALUE: [Value; 5] = [
    -VALUE_TB,
    VALUE_DRAW - 2,
    VALUE_DRAW,
    VALUE_DRAW + 2,
    VALUE_TB,
];

/// Huffman symbols are 12 bits long.
const SYM_COUNT: usize = 4096;

/// How far above the a1-h8 diagonal `s` stands, in ranks: negative below it.
const fn off_a1h8(s: usize) -> i32 {
    (s >> 3) as i32 - (s & 7) as i32
}

/// Maps every square into the a1-d1-d4 triangle (`0..=9`).
#[rustfmt::skip]
const TRIANGLE: [usize; 64] = [
    6, 0, 1, 2, 2, 1, 0, 6,
    0, 7, 3, 4, 4, 3, 7, 0,
    1, 3, 8, 5, 5, 8, 3, 1,
    2, 4, 5, 9, 9, 5, 4, 2,
    2, 4, 5, 9, 9, 5, 4, 2,
    1, 3, 8, 5, 5, 8, 3, 1,
    0, 7, 3, 4, 4, 3, 7, 0,
    6, 0, 1, 2, 2, 1, 0, 6,
];

/// Inverse of `TRIANGLE`.
const INV_TRIANGLE: [usize; 10] = [1, 2, 3, 10, 11, 19, 0, 9, 18, 27];

/// Twist map for identical-piece leading groups (`min_like_man >= 3`).
#[rustfmt::skip]
const MULT_TWIST: [usize; 64] = [
    15, 63, 55, 47, 40, 48, 56, 12,
    62, 11, 39, 31, 24, 32,  8, 57,
    54, 38,  7, 23, 16,  4, 33, 49,
    46, 30, 22,  3,  0, 17, 25, 41,
    45, 29, 21,  2,  1, 18, 26, 42,
    53, 37,  6, 20, 19,  5, 34, 50,
    61, 10, 36, 28, 27, 35,  9, 58,
    14, 60, 52, 44, 43, 51, 59, 13,
];

const Z0: u64 = u64::MAX;

/// Encoding of a pair of identical pieces (`min_like_man == 2`, Antichess).
#[rustfmt::skip]
const PP_IDX: [[u64; 64]; 10] = [[
      0,  Z0,   1,   2,   3,   4,   5,   6,
      7,   8,   9,  10,  11,  12,  13,  14,
     15,  16,  17,  18,  19,  20,  21,  22,
     23,  24,  25,  26,  27,  28,  29,  30,
     31,  32,  33,  34,  35,  36,  37,  38,
     39,  40,  41,  42,  43,  44,  45,  46,
     Z0,  47,  48,  49,  50,  51,  52,  53,
     54,  55,  56,  57,  58,  59,  60,  61,
], [
     62,  Z0,  Z0,  63,  64,  65,  Z0,  66,
     Z0,  67,  68,  69,  70,  71,  72,  Z0,
     73,  74,  75,  76,  77,  78,  79,  80,
     81,  82,  83,  84,  85,  86,  87,  88,
     89,  90,  91,  92,  93,  94,  95,  96,
     Z0,  97,  98,  99, 100, 101, 102, 103,
     Z0, 104, 105, 106, 107, 108, 109,  Z0,
    110,  Z0, 111, 112, 113, 114,  Z0, 115,
], [
    116,  Z0,  Z0,  Z0, 117,  Z0,  Z0, 118,
     Z0, 119, 120, 121, 122, 123, 124,  Z0,
     Z0, 125, 126, 127, 128, 129, 130,  Z0,
    131, 132, 133, 134, 135, 136, 137, 138,
     Z0, 139, 140, 141, 142, 143, 144, 145,
     Z0, 146, 147, 148, 149, 150, 151,  Z0,
     Z0, 152, 153, 154, 155, 156, 157,  Z0,
    158,  Z0,  Z0, 159, 160,  Z0,  Z0, 161,
], [
    162,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 163,
     Z0, 164,  Z0, 165, 166, 167, 168,  Z0,
     Z0, 169, 170, 171, 172, 173, 174,  Z0,
     Z0, 175, 176, 177, 178, 179, 180,  Z0,
     Z0, 181, 182, 183, 184, 185, 186,  Z0,
     Z0,  Z0, 187, 188, 189, 190, 191,  Z0,
     Z0, 192, 193, 194, 195, 196, 197,  Z0,
    198,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 199,
], [
    200,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 201,
     Z0, 202,  Z0,  Z0, 203,  Z0, 204,  Z0,
     Z0,  Z0, 205, 206, 207, 208,  Z0,  Z0,
     Z0, 209, 210, 211, 212, 213, 214,  Z0,
     Z0,  Z0, 215, 216, 217, 218, 219,  Z0,
     Z0,  Z0, 220, 221, 222, 223,  Z0,  Z0,
     Z0, 224,  Z0, 225, 226,  Z0, 227,  Z0,
    228,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 229,
], [
    230,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 231,
     Z0, 232,  Z0,  Z0,  Z0,  Z0, 233,  Z0,
     Z0,  Z0, 234,  Z0, 235, 236,  Z0,  Z0,
     Z0,  Z0, 237, 238, 239, 240,  Z0,  Z0,
     Z0,  Z0,  Z0, 241, 242, 243,  Z0,  Z0,
     Z0,  Z0, 244, 245, 246, 247,  Z0,  Z0,
     Z0, 248,  Z0,  Z0,  Z0,  Z0, 249,  Z0,
    250,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 251,
], [
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 259,
     Z0, 252,  Z0,  Z0,  Z0,  Z0, 260,  Z0,
     Z0,  Z0, 253,  Z0,  Z0, 261,  Z0,  Z0,
     Z0,  Z0,  Z0, 254, 262,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0, 255,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0, 256,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 257,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 258,
], [
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 268,  Z0,
     Z0,  Z0, 263,  Z0,  Z0, 269,  Z0,  Z0,
     Z0,  Z0,  Z0, 264, 270,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0, 265,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0, 266,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0, 267,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,
], [
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0, 274,  Z0,  Z0,
     Z0,  Z0,  Z0, 271, 275,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0, 272,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0, 273,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,
], [
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0, 277,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0, 276,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,
     Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,  Z0,
]];

/// The a7-a5-c5 triangle mask used in `PP_IDX` tie-breaking.
const TEST45: u64 = 0x1_0307_0000_0000;

/// The tables that map squares and groups of pieces to indices.
struct Maps {
    pawns: [i32; SQUARE_NB],
    b1h1h7: [i32; SQUARE_NB],
    a1d1d4: [i32; SQUARE_NB],
    // [MapA1D1D4][SQUARE_NB]
    kk: [[i32; SQUARE_NB]; 10],
    // [k][n] k elements from a set of n elements
    binomial: [[i32; SQUARE_NB]; 7],
    // [leadPawnsCnt][SQUARE_NB]
    lead_pawn_idx: [[i32; SQUARE_NB]; 7],
    // [leadPawnsCnt][FILE_A..FILE_D]
    lead_pawns_size: [[i32; 4]; 7],
    // [lead_len - 1][TRIANGLE]
    mult_idx: [[u64; 10]; 6],
    // [lead_len - 1]
    mult_factor: [u64; 6],
}

static MAPS: Maps = Maps::new();

impl Maps {
    const fn new() -> Maps {
        let mut m = Maps {
            pawns: [0; SQUARE_NB],
            b1h1h7: [0; SQUARE_NB],
            a1d1d4: [0; SQUARE_NB],
            kk: [[0; SQUARE_NB]; 10],
            binomial: [[0; SQUARE_NB]; 7],
            lead_pawn_idx: [[0; SQUARE_NB]; 7],
            lead_pawns_size: [[0; 4]; 7],
            mult_idx: [[0; 10]; 6],
            mult_factor: [0; 6],
        };

        // MapB1H1H7[] encodes a square below a1-h8 diagonal to 0..27
        let mut code = 0;
        let mut s = 0;
        while s < SQUARE_NB {
            if off_a1h8(s) < 0 {
                m.b1h1h7[s] = code;
                code += 1;
            }
            s += 1;
        }

        // MapA1D1D4[] encodes a square in the a1-d1-d4 triangle to 0..9
        let mut diagonal = [0; 4];
        let mut diagonal_len = 0;
        code = 0;
        s = 0;
        while s <= Square::D4.0 as usize {
            if off_a1h8(s) < 0 && s & 7 <= FILE_D as usize {
                m.a1d1d4[s] = code;
                code += 1;
            } else if off_a1h8(s) == 0 && s & 7 <= FILE_D as usize {
                diagonal[diagonal_len] = s;
                diagonal_len += 1;
            }
            s += 1;
        }

        // Diagonal squares are encoded as last ones
        let mut i = 0;
        while i < diagonal_len {
            m.a1d1d4[diagonal[i]] = code;
            code += 1;
            i += 1;
        }

        // MapKK[] encodes all the 462 possible legal positions of two kings
        // where the first is in the a1-d1-d4 triangle. If the first king is
        // on the a1-d4 diagonal, the other one shall not be above the a1-h8
        // diagonal.
        let mut both_on_diagonal = [(0, 0); 64];
        let mut both_len = 0;
        code = 0;
        let mut idx = 0;
        while idx < 10 {
            let mut s1 = 0;
            while s1 <= Square::D4.0 as usize {
                // SQ_B1 is mapped to 0
                if m.a1d1d4[s1] == idx as i32 && (idx != 0 || s1 == Square::B1.0 as usize) {
                    let mut s2 = 0;
                    while s2 < SQUARE_NB {
                        let near =
                            (s1 & 7).abs_diff(s2 & 7) <= 1 && (s1 >> 3).abs_diff(s2 >> 3) <= 1;
                        if near {
                            // Illegal position
                        } else if off_a1h8(s1) == 0 && off_a1h8(s2) > 0 {
                            // First on diagonal, second above
                        } else if off_a1h8(s1) == 0 && off_a1h8(s2) == 0 {
                            both_on_diagonal[both_len] = (idx, s2);
                            both_len += 1;
                        } else {
                            m.kk[idx][s2] = code;
                            code += 1;
                        }
                        s2 += 1;
                    }
                }
                s1 += 1;
            }
            idx += 1;
        }

        // Legal positions with both kings on a diagonal are encoded as last
        // ones
        i = 0;
        while i < both_len {
            let (idx, s2) = both_on_diagonal[i];
            m.kk[idx][s2] = code;
            code += 1;
            i += 1;
        }

        // Binomial[] stores the Binomial Coefficients using Pascal rule.
        // There are Binomial[k][n] ways to choose k elements from a set of n
        // elements.
        m.binomial[0][0] = 1;

        let mut n = 1;
        while n < 64 {
            let mut k = 0;
            while k < 7 && k <= n {
                m.binomial[k][n] = (if k > 0 { m.binomial[k - 1][n - 1] } else { 0 })
                    + (if k < n { m.binomial[k][n - 1] } else { 0 });
                k += 1;
            }
            n += 1;
        }

        // MapPawns[s] encodes squares a2-h7 to 0..47. This is the number of
        // possible available squares when the leading one is in 's'.
        // Moreover the pawn with highest MapPawns[] is the leading pawn, the
        // one nearest the edge, and among pawns with the same file, the one
        // with the lowest rank.
        let mut available_squares = 47; // Available squares when lead pawn is in a2

        // Init the tables for the encoding of leading pawns group: with 7-men
        // TB we can have up to 6 leading pawns (or 5 with two kings).
        let mut lead_pawns_cnt = 1;
        while lead_pawns_cnt <= 6 {
            let mut f = FILE_A as usize;
            while f <= FILE_D as usize {
                // Restart the index at every file because TB table is split
                // by file, so we can reuse the same index for different
                // files.
                let mut idx = 0;

                // Sum all possible combinations for a given file, starting
                // with the leading pawn on rank 2 and increasing the rank.
                let mut r = RANK_2 as usize;
                while r <= RANK_7 as usize {
                    let sq = r * 8 + f;

                    // Compute MapPawns[] at first pass. If sq is the leading
                    // pawn square, any other pawn cannot be below or more
                    // toward the edge of sq. There are 47 available squares
                    // when sq = a2 and reduced by 2 for any rank increase due
                    // to mirroring: sq == a3 -> no a2, h2, so MapPawns[a3] =
                    // 45
                    if lead_pawns_cnt == 1 {
                        m.pawns[sq] = available_squares;
                        available_squares -= 1;
                        m.pawns[sq ^ 7] = available_squares;
                        available_squares -= 1;
                    }
                    m.lead_pawn_idx[lead_pawns_cnt][sq] = idx;
                    idx += m.binomial[lead_pawns_cnt - 1][m.pawns[sq] as usize];
                    r += 1;
                }
                // After a file is traversed, store the cumulated per-file
                // index
                m.lead_pawns_size[lead_pawns_cnt][f] = idx;
                f += 1;
            }
            lead_pawns_cnt += 1;
        }

        // Init identical-piece leading-group tables (Antichess min_like_man >= 3).
        let mut i = 0;
        while i < 6 {
            let mut s = 0u64;
            let mut j = 0;
            while j < 10 {
                m.mult_idx[i][j] = s;
                s += if i == 0 {
                    1
                } else {
                    m.binomial[i][MULT_TWIST[INV_TRIANGLE[j]]] as u64
                };
                j += 1;
            }
            m.mult_factor[i] = s;
            i += 1;
        }

        m
    }
}

// DTZ tables don't store valid scores for moves that reset the rule50 counter
// like captures and pawn moves but we can easily recover the correct dtz of
// the previous move if we know the position's WDL score.
fn dtz_before_zeroing(wdl: WdlScore) -> i32 {
    match wdl {
        WDL_WIN => 1,
        WDL_CURSED_WIN => 101,
        WDL_BLESSED_LOSS => -101,
        WDL_LOSS => -1,
        _ => 0,
    }
}

/// Return the sign of a number (-1, 0, 1)
fn sign_of(val: i32) -> i32 {
    val.signum()
}

fn u16_le(bytes: &[u8], i: usize) -> u16 {
    u16::from_le_bytes([bytes[i], bytes[i + 1]])
}

fn u32_le(bytes: &[u8], i: usize) -> u32 {
    u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]])
}

fn u32_be(bytes: &[u8], i: usize) -> u32 {
    u32::from_be_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]])
}

fn u64_be(bytes: &[u8], i: usize) -> u64 {
    let mut b = [0; 8];
    b.copy_from_slice(&bytes[i..i + 8]);
    u64::from_be_bytes(b)
}

/// Whether `count` items of `stride` bytes from offset `p` end by `end`
fn fits(p: usize, count: u64, stride: u64, end: usize) -> bool {
    if p > end {
        return false;
    }

    let room = (end - p) as u64;
    count == 0 || stride <= room / count
}

/// Leaves the process, as Stockfish does on a file it cannot use.
pub(crate) fn fail(message: &str) -> ! {
    eprintln!("{message}");
    std::process::exit(1);
}

/// Opens a tablebase file for reading, hinting random access on Windows as
/// Stockfish does with `FILE_FLAG_RANDOM_ACCESS`.
fn open_table_file(path: &Path) -> std::io::Result<File> {
    #[cfg(windows)]
    {
        use std::fs::OpenOptions;
        use std::os::windows::fs::OpenOptionsExt;

        const FILE_FLAG_RANDOM_ACCESS: u32 = 0x1000_0000;
        OpenOptions::new()
            .read(true)
            .custom_flags(FILE_FLAG_RANDOM_ACCESS)
            .open(path)
    }
    #[cfg(not(windows))]
    {
        File::open(path)
    }
}

/// A table file mapped into memory, which it reads at first access only.
pub(crate) struct Mapping {
    ptr: std::ptr::NonNull<u8>,
    len: usize,
    #[cfg(windows)]
    handle: std::ptr::NonNull<std::ffi::c_void>,
    #[cfg(not(any(unix, windows)))]
    _buffer: Vec<Chunk>,
}

// SAFETY: the mapping is read-only and owned by its table.
unsafe impl Send for Mapping {}
// SAFETY: the mapping is only read.
unsafe impl Sync for Mapping {}

#[cfg(not(any(unix, windows)))]
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Chunk([u8; 64]);

#[cfg(unix)]
mod mmap {
    use std::ffi::{c_int, c_long, c_void};

    pub const PROT_READ: c_int = 1;
    pub const MAP_SHARED: c_int = 1;
    pub const MADV_RANDOM: c_int = 1;
    pub const MADV_WILLNEED: c_int = 3;
    pub const MAP_FAILED: *mut c_void = !0 as *mut c_void;

    unsafe extern "C" {
        pub fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: c_long,
        ) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, length: usize) -> c_int;
        pub fn madvise(addr: *mut c_void, length: usize, advice: c_int) -> c_int;
        pub safe fn getpagesize() -> c_int;
    }
}

#[cfg(windows)]
mod mmap {
    use std::ffi::c_void;

    pub type Handle = *mut c_void;
    pub const PAGE_READONLY: u32 = 0x02;
    pub const FILE_MAP_READ: u32 = 0x04;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn CreateFileMappingW(
            file: Handle,
            attributes: *mut c_void,
            protect: u32,
            max_size_high: u32,
            max_size_low: u32,
            name: *const u16,
        ) -> Handle;
        pub fn MapViewOfFile(
            mapping: Handle,
            desired_access: u32,
            file_offset_high: u32,
            file_offset_low: u32,
            bytes_to_map: usize,
        ) -> *mut c_void;
        pub fn UnmapViewOfFile(base_address: *const c_void) -> i32;
        pub fn CloseHandle(object: Handle) -> i32;
    }
}

impl Mapping {
    /// Maps the file at `path`, whatever it holds. None if it cannot be read;
    /// an empty file stops the engine.
    pub(crate) fn open(path: &Path) -> Option<Mapping> {
        let file = open_table_file(path).ok()?;
        match usize::try_from(file.metadata().ok()?.len()) {
            Ok(0) => fail(&format!("Corrupt tablebase file {}", path.display())),
            Ok(len) => Some(Mapping::map(&file, len, path)),
            Err(_) => fail(&format!("Could not mmap() {}", path.display())),
        }
    }

    /// Maps the file found at `path`, checking its size and its magic.
    /// None if it cannot be read; a corrupt file stops the engine.
    fn new(file: File, path: &Path, magic: [u8; 4]) -> Option<Mapping> {
        let size = file.metadata().ok()?.len();

        if size % 64 != 16 {
            fail(&format!("Corrupt tablebase file {}", path.display()));
        }

        let len = usize::try_from(size)
            .unwrap_or_else(|_| fail(&format!("Could not mmap() {}", path.display())));
        let mapping = Mapping::map(&file, len, path);

        if mapping.bytes()[..4] != magic {
            fail(&format!("Corrupted table in file {}", path.display()));
        }

        Some(mapping)
    }

    #[cfg(unix)]
    fn map(file: &File, len: usize, path: &Path) -> Mapping {
        use std::os::unix::io::AsRawFd;

        // SAFETY: a new read-only mapping of the whole file, whose size is
        // not zero. Like Stockfish, varifish expects table files not to
        // change while they are mapped.
        let ptr = unsafe {
            mmap::mmap(
                std::ptr::null_mut(),
                len,
                mmap::PROT_READ,
                mmap::MAP_SHARED,
                file.as_raw_fd(),
                0,
            )
        };

        if ptr == mmap::MAP_FAILED {
            fail(&format!("Could not mmap() {}", path.display()));
        }

        // SAFETY: the range was just mapped. Failure only loses the hint.
        unsafe {
            mmap::madvise(ptr, len, mmap::MADV_RANDOM);
        }

        Mapping {
            ptr: std::ptr::NonNull::new(ptr.cast()).expect("mmap() maps no null page"),
            len,
        }
    }

    #[cfg(windows)]
    fn map(file: &File, len: usize, path: &Path) -> Mapping {
        use std::os::windows::io::AsRawHandle;

        let size = len as u64;
        // SAFETY: a new read-only file mapping of the whole file, whose size is
        // not zero. Like Stockfish, varifish expects table files not to change
        // while they are mapped.
        let handle = unsafe {
            mmap::CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null_mut(),
                mmap::PAGE_READONLY,
                (size >> 32) as u32,
                size as u32,
                std::ptr::null(),
            )
        };
        let Some(handle) = std::ptr::NonNull::new(handle) else {
            fail(&format!("Could not mmap() {}", path.display()));
        };

        // SAFETY: `handle` is a valid read-only file mapping of `len` bytes.
        let ptr = unsafe { mmap::MapViewOfFile(handle.as_ptr(), mmap::FILE_MAP_READ, 0, 0, len) };
        let Some(ptr) = std::ptr::NonNull::new(ptr.cast::<u8>()) else {
            // SAFETY: `handle` was just created above and is not kept.
            unsafe {
                mmap::CloseHandle(handle.as_ptr());
            }
            fail(&format!("Could not mmap() {}", path.display()));
        };

        Mapping { ptr, len, handle }
    }

    /// Elsewhere than on Unix and Windows, the file is read into memory aligned
    /// as a mapping would be.
    #[cfg(not(any(unix, windows)))]
    fn map(file: &File, len: usize, path: &Path) -> Mapping {
        use std::io::Read;

        let mut buffer = vec![Chunk([0; 64]); len.div_ceil(64)];
        // SAFETY: the chunks are plain bytes, at least len of them.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(buffer.as_mut_ptr().cast::<u8>(), len) };
        let mut file = file;
        if file.read_exact(bytes).is_err() {
            fail(&format!("Could not mmap() {}", path.display()));
        }

        Mapping {
            ptr: std::ptr::NonNull::new(buffer.as_mut_ptr().cast()).expect("a vector is not null"),
            len,
            _buffer: buffer,
        }
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        // SAFETY: the mapping holds len readable bytes as long as it lives.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Asks the system to read a range of the file at once, without waiting for
    /// it. After the hint of random access it reads no more than the page that is
    /// touched. Does nothing on Windows.
    pub(crate) fn read_ahead(&self, range: Range<usize>) {
        #[cfg(unix)]
        {
            let page = mmap::getpagesize() as usize;
            let bytes = &self.bytes()[range.start / page * page..range.end];
            let start = bytes.as_ptr().cast_mut().cast();
            // SAFETY: these bytes are mapped, and begin with a page as the mapping
            // does. Failure only loses the hint.
            unsafe {
                mmap::madvise(start, bytes.len(), mmap::MADV_WILLNEED);
            }
        }
        #[cfg(not(unix))]
        let _ = range;
    }
}

#[cfg(unix)]
impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: the mapping is no longer read, as its table goes.
        unsafe {
            mmap::munmap(self.ptr.as_ptr().cast(), self.len);
        }
    }
}

#[cfg(windows)]
impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: the view and mapping handle are no longer read, as their
        // table goes.
        unsafe {
            mmap::UnmapViewOfFile(self.ptr.as_ptr().cast());
            mmap::CloseHandle(self.handle.as_ptr());
        }
    }
}

// TB tables are compressed with canonical Huffman code. The compressed data is
// divided into blocks of size d->sizeofBlock, and each block stores a variable
// number of symbols. Each symbol represents either a WDL or a (remapped) DTZ
// value, or a pair of other symbols (recursively). If you keep expanding the
// symbols in a block, you end up with up to 65536 WDL or DTZ values. Each
// symbol represents up to 256 values and will correspond after Huffman coding
// to at least 1 bit. So a block of 32 bytes corresponds to at most 32 x 8 x 256
// = 65536 values. This maximum is only reached for tables that consist mostly
// of draws or mostly of wins, but such tables are actually quite common. In
// principle, the blocks in WDL tables are 64 bytes long (and will be aligned
// on cache lines). But for mostly-draw or mostly-win tables this can leave many
// 64-byte blocks only half-filled, so in such cases blocks are 32 bytes long.
// The blocks of DTZ tables are up to 1024 bytes long. The generator picks the
// size that leads to the smallest table. The "book" of symbols and Huffman
// codes are the same for all blocks in the table. A non-symmetric pawnless TB
// file will have one table for wtm and one for btm, a TB file with pawns will
// have tables per file a,b,c,d also, in this case, one set for wtm and one for
// btm.

/// Low-level indexing information to access TB data. There are 8, 4, or 2
/// PairsData records for each table, according to the type of table and if
/// positions have pawns or not. It is populated at first access. Offsets
/// are into the table's file.
#[derive(Clone)]
struct PairsData {
    /// Table flags, see the flags above
    flags: u8,
    /// Maximum length in bits of the Huffman symbols
    max_sym_len: u8,
    /// Minimum length in bits of the Huffman symbols
    min_sym_len: u8,
    /// Number of blocks in the TB file
    blocks_num: u32,
    /// Block size in bytes (`1 << block_shift`)
    sizeof_block: usize,
    /// Log2 of `sizeof_block`
    block_shift: u8,
    /// About every span values there is a SparseIndex[] entry (`1 << span_shift`)
    span: usize,
    /// Log2 of `span`
    span_shift: u8,
    /// lowestSym[l] is the symbol of length l with the lowest value
    lowest_sym: Vec<u16>,
    /// The left and right symbols that expand each symbol: the 12 bits of
    /// each half of its 3 bytes. A symbol whose right half is 0xFFF has
    /// length 1, and its left half is the stored value. Symbols past the
    /// file's are such leaves of value 0, as Stockfish pads them.
    btree: Vec<[u16; 2]>,
    /// Number of stored positions (minus one) for each block: 1..65536
    block_length: usize,
    /// Size of blockLength[] table: padded so it's bigger than blocksNum
    block_length_size: u32,
    /// Partial indices into blockLength[], of 6 bytes each: a block number
    /// and an offset within it
    sparse_index: usize,
    /// Size of SparseIndex[] table
    sparse_index_size: usize,
    /// Start of Huffman compressed data
    data: usize,
    data_end: usize,
    /// base64[l - min_sym_len] is the 64bit-padded lowest symbol of length l
    base64: Vec<u64>,
    /// Number of values (-1) represented by a given Huffman symbol: 1..256
    symlen: Vec<u8>,
    /// Position pieces: the order of pieces defines the groups
    pieces: [Piece; TBPIECES],
    /// Start index used for the encoding of the group's pieces
    group_idx: [u64; TBPIECES + 1],
    /// Number of pieces in a given group: KRKN -> (3, 1)
    group_len: [usize; TBPIECES + 1],
    /// WDLWin, WDLLoss, WDLCursedWin, WDLBlessedLoss (used in DTZ)
    map_idx: [u16; 4],
}

impl Default for PairsData {
    fn default() -> Self {
        PairsData {
            flags: 0,
            max_sym_len: 0,
            min_sym_len: 0,
            blocks_num: 0,
            sizeof_block: 0,
            block_shift: 0,
            span: 0,
            span_shift: 0,
            lowest_sym: Vec::new(),
            btree: Vec::new(),
            block_length: 0,
            block_length_size: 0,
            sparse_index: 0,
            sparse_index_size: 0,
            data: 0,
            data_end: 0,
            base64: Vec::new(),
            symlen: Vec::new(),
            pieces: [NO_PIECE; TBPIECES],
            group_idx: [0; TBPIECES + 1],
            group_len: [0; TBPIECES + 1],
            map_idx: [0; 4],
        }
    }
}

impl PairsData {
    #[inline]
    fn left(&self, s: usize) -> usize {
        self.btree.get(s).map_or(0, |lr| lr[0] as usize)
    }

    #[inline]
    fn right(&self, s: usize) -> usize {
        self.btree.get(s).map_or(0xFFF, |lr| lr[1] as usize)
    }

    #[inline]
    fn symlen(&self, s: usize) -> i32 {
        self.symlen.get(s).map_or(0, |&l| i32::from(l))
    }
}

/// A table file, mapped with its indexing information.
struct MappedTable {
    mapping: Mapping,
    /// Material key of the unflipped side assignment stored in the file header.
    file_key: Key,
    /// [wtm / btm][FILE_A..FILE_D or 0]
    items: [[PairsData; 4]; 2],
    /// The DTZ map, in DTZ tables
    map: usize,
}

impl MappedTable {
    fn get(&self, sides: usize, has_pawns: bool, stm: usize, f: usize) -> &PairsData {
        &self.items[stm % sides][if has_pawns { f } else { 0 }]
    }

    fn get_mut(&mut self, sides: usize, has_pawns: bool, stm: usize, f: usize) -> &mut PairsData {
        &mut self.items[stm % sides][if has_pawns { f } else { 0 }]
    }
}

/// The indexing information of a WDL file and its DTZ file, populated at
/// init time; their files are mapped at first access.
struct TbTable {
    key: Key,
    key2: Key,
    piece_count: usize,
    has_pawns: bool,
    unique_pieces: u8,
    min_like_man: u8,
    /// [Lead color / other color]
    pawn_count: [u8; 2],
    /// Pre-resolved `(path, magic)` for scanned variants (Antichess).
    file_paths: [Option<(PathBuf, [u8; 4])>; 2],
    /// The WDL and the DTZ file, None if missing
    files: [OnceLock<Option<MappedTable>>; 2],
}

impl TbTable {
    /// The table of `code`, such as "KRvK" or "BBvB".
    fn new(code: &str, file_paths: [Option<(PathBuf, [u8; 4])>; 2]) -> TbTable {
        // The strong side, before the 'v', is White for key and Black for
        // key2.
        let (strong, weak) = code.split_once('v').expect("a table's code has a 'v'");
        let mut counts = [[0i32; PIECE_TYPE_NB]; COLOR_NB];
        for (side, pieces) in [strong, weak].into_iter().enumerate() {
            for ch in pieces.bytes() {
                let pt = PIECE_TO_CHAR[1..7]
                    .iter()
                    .position(|&c| c == ch)
                    .expect("a table's code names pieces");
                counts[side][pt + 1] += 1;
            }
        }

        let piece_count_for = |strong_color: Color| {
            let mut piece_count = [0; PIECE_NB];
            for pt in PAWN.0..=KING.0 {
                let pt = PieceType(pt);
                piece_count[make_piece(strong_color, pt).idx()] = counts[0][pt.idx()];
                piece_count[make_piece(!strong_color, pt).idx()] = counts[1][pt.idx()];
            }
            piece_count
        };

        let count = |c: Color, pt: PieceType| counts[c.idx()][pt.idx()];

        let mut unique_pieces = 0u8;
        let mut min_like_man = 0u8;
        for c in [WHITE, BLACK] {
            for pt in PAWN.0..=KING.0 {
                let n = count(c, PieceType(pt)) as u8;
                if n == 1 {
                    unique_pieces += 1;
                } else if n >= 2 && (min_like_man == 0 || n < min_like_man) {
                    min_like_man = n;
                }
            }
        }

        // Set the leading color. In case both sides have pawns the leading
        // color is the side with fewer pawns because this leads to better
        // compression.
        let c = count(BLACK, PAWN) == 0
            || (count(WHITE, PAWN) != 0 && count(BLACK, PAWN) >= count(WHITE, PAWN));
        let (lead, other) = if c { (WHITE, BLACK) } else { (BLACK, WHITE) };

        TbTable {
            key: material_key_of(&piece_count_for(WHITE)),
            key2: material_key_of(&piece_count_for(BLACK)),
            piece_count: counts.iter().flatten().sum::<i32>() as usize,
            has_pawns: count(WHITE, PAWN) + count(BLACK, PAWN) > 0,
            unique_pieces,
            min_like_man,
            pawn_count: [count(lead, PAWN) as u8, count(other, PAWN) as u8],
            file_paths,
            files: [OnceLock::new(), OnceLock::new()],
        }
    }
}

/// The tables of a variant: one for each WDL file found, with its DTZ file,
/// in a hash table by material key.
pub struct Tables<V: Variant> {
    paths: Vec<PathBuf>,
    hash_table: Vec<Option<(Key, u32)>>,
    hash_mask: usize,
    tables: Vec<TbTable>,
    found_dtz_files: usize,
    found_wdl_files: usize,
    max_cardinality: i32,
    /// Those of varibases, which the search asks first
    varibases: Varibases,
    variant: PhantomData<V>,
}

/// Default 4K table for chess and Atomic. Probes wrap, so one empty slot
/// suffices. Antichess sizes its table from the files found instead.
const HASH_SIZE: usize = 1 << 12;
const _: () = {
    // Multisets of up to five extra pieces of either colour, excluding KvK.
    let types = COLOR_NB * (KING.0 - PAWN.0) as usize;
    let mut combinations = 1;
    let mut i = 1;
    while i <= TBPIECES - 2 {
        combinations = combinations * (types + i) / i;
        i += 1;
    }
    assert!(combinations - 1 < HASH_SIZE);
};

#[inline]
fn home_bucket(key: Key, mask: usize) -> usize {
    // Bit zero is reserved for the side to move and clear in material keys.
    (key >> 1) as usize & mask
}

impl<V: Variant> Default for Tables<V> {
    fn default() -> Self {
        Tables {
            paths: Vec::new(),
            hash_table: Vec::new(),
            hash_mask: 0,
            tables: Vec::new(),
            found_dtz_files: 0,
            found_wdl_files: 0,
            max_cardinality: 0,
            varibases: Varibases::default(),
            variant: PhantomData,
        }
    }
}

/// The tables of each variant: those of the variant played, and none of the
/// others.
#[derive(Default)]
pub struct Tablebases {
    pub chess: Tables<Chess>,
    pub atomic: Tables<Atomic>,
    pub threecheck: Tables<ThreeCheck>,
    pub crazyhouse: Tables<Crazyhouse>,
    pub antichess: Tables<Antichess>,
}

impl Tablebases {
    /// Finds the tables of `variant` in `paths`, as SyzygyPath lists them,
    /// dropping all the tables found before, and tells what it found unless
    /// `paths` names no directory.
    pub fn init(&mut self, variant: VariantKind, paths: &str) -> Option<String> {
        *self = Tablebases::default();
        match variant {
            VariantKind::Chess => {
                self.chess = Tables::new(paths);
                self.chess.info()
            }
            VariantKind::Atomic => {
                self.atomic = Tables::new(paths);
                self.atomic.info()
            }
            VariantKind::Antichess => {
                self.antichess = Tables::new(paths);
                self.antichess.info()
            }
            VariantKind::ThreeCheck | VariantKind::Crazyhouse => None,
        }
    }

    /// From now on `tell` hears if a table of varibases has another version of
    /// the format than varifish reads.
    pub fn tell_of_other_versions(&mut self, tell: &UpdateInfoString) {
        self.atomic.varibases.tell_of_other_versions(tell.clone());
        self.antichess
            .varibases
            .tell_of_other_versions(tell.clone());
    }
}

/// Parses `(code, piece_count, is_dtz, magic)` from a Syzygy filename for a
/// scanned variant such as Antichess.
fn parse_scanned_filename(
    format: &SyzygyFormat,
    name: &str,
) -> Option<(String, usize, bool, [u8; 4])> {
    let (stem, is_dtz, magic, pawnless_only) =
        if let Some(s) = name.strip_suffix(format.suffixes[WDL]) {
            (s, false, format.magics[WDL], false)
        } else if let Some(s) = name.strip_suffix(format.suffixes[DTZ]) {
            (s, true, format.magics[DTZ], false)
        } else if let (Some(suffixes), Some(magics)) =
            (format.pawnless_suffixes, format.pawnless_magics)
        {
            if let Some(s) = name.strip_suffix(suffixes[WDL]) {
                (s, false, magics[WDL], true)
            } else {
                let s = name.strip_suffix(suffixes[DTZ])?;
                (s, true, magics[DTZ], true)
            }
        } else {
            return None;
        };

    let (left, right) = stem.split_once('v')?;
    if left.is_empty() || right.is_empty() || right.contains('v') {
        return None;
    }
    let pieces = left.len() + right.len();
    if pieces < 2 || pieces > format.max_pieces {
        return None;
    }
    for side in [left, right] {
        for ch in side.bytes() {
            if !PIECE_TO_CHAR[1..7].contains(&ch) {
                return None;
            }
            if pawnless_only && ch == b'P' {
                return None;
            }
        }
    }
    Some((stem.to_string(), pieces, is_dtz, magic))
}

impl<V: Variant> Tables<V> {
    /// The tables found in `paths`, the directories that SyzygyPath lists,
    /// separated by ":" on Unix-based operating systems and by ";" on
    /// Windows, such as "C:\tb\wdl345;C:\tb\wdl6;D:\tb\dtz345;D:\tb\dtz6".
    /// Created at startup and after every change to SyzygyPath, which drops
    /// the tables mapped before.
    pub fn new(paths: &str) -> Tables<V> {
        let sep = if cfg!(windows) { ';' } else { ':' };
        let paths: Vec<PathBuf> = paths
            .split(sep)
            .filter(|p| !p.is_empty())
            .map(PathBuf::from)
            .collect();
        let mut tables = Tables::<V> {
            varibases: Varibases::new::<V>(&paths),
            paths,
            ..Tables::default()
        };

        if tables.paths.is_empty() || V::SYZYGY.max_pieces == 0 {
            return tables;
        }

        if !V::SYZYGY.one_king {
            tables.init_scanned();
            return tables;
        }

        tables.hash_table = vec![None; HASH_SIZE];
        tables.hash_mask = HASH_SIZE - 1;

        // Add entries in TB tables if the corresponding WDL file exists
        let range = |from: u8, to: u8| (from..=to).map(PieceType);
        for p1 in range(PAWN.0, QUEEN.0) {
            tables.add(&[KING, p1, KING]);

            for p2 in range(PAWN.0, p1.0) {
                tables.add(&[KING, p1, p2, KING]);
                tables.add(&[KING, p1, KING, p2]);

                for p3 in range(PAWN.0, QUEEN.0) {
                    tables.add(&[KING, p1, p2, KING, p3]);
                }

                for p3 in range(PAWN.0, p2.0) {
                    tables.add(&[KING, p1, p2, p3, KING]);

                    for p4 in range(PAWN.0, p3.0) {
                        tables.add(&[KING, p1, p2, p3, p4, KING]);

                        for p5 in range(PAWN.0, p4.0) {
                            tables.add(&[KING, p1, p2, p3, p4, p5, KING]);
                        }

                        for p5 in range(PAWN.0, QUEEN.0) {
                            tables.add(&[KING, p1, p2, p3, p4, KING, p5]);
                        }
                    }

                    for p4 in range(PAWN.0, QUEEN.0) {
                        tables.add(&[KING, p1, p2, p3, KING, p4]);

                        for p5 in range(PAWN.0, p4.0) {
                            tables.add(&[KING, p1, p2, p3, KING, p4, p5]);
                        }
                    }
                }

                for p3 in range(PAWN.0, p1.0) {
                    for p4 in range(PAWN.0, if p1 == p3 { p2.0 } else { p3.0 }) {
                        tables.add(&[KING, p1, p2, KING, p3, p4]);
                    }
                }
            }
        }

        tables
    }

    /// Discovers tables by scanning `self.paths`, used by kingless variants
    /// such as Antichess whose material space is too large to enumerate by
    /// probing every possible filename.
    fn init_scanned(&mut self) {
        let mut wdl: HashMap<Key, (String, usize, PathBuf, [u8; 4])> = HashMap::new();
        let mut dtz: HashMap<Key, (PathBuf, [u8; 4])> = HashMap::new();

        for dir in &self.paths {
            let Ok(entries) = std::fs::read_dir(dir) else {
                continue;
            };
            let mut files: Vec<(String, PathBuf)> = entries
                .filter_map(|e| {
                    let e = e.ok()?;
                    let name = e.file_name().into_string().ok()?;
                    Some((name, e.path()))
                })
                .collect();
            files.sort_by(|a, b| a.0.cmp(&b.0));

            for (name, path) in files {
                let Some((code, pieces, is_dtz, magic)) = parse_scanned_filename(&V::SYZYGY, &name)
                else {
                    continue;
                };
                let probe = TbTable::new(&code, [None, None]);
                let canonical = probe.key.min(probe.key2);
                if is_dtz {
                    dtz.entry(canonical).or_insert((path, magic));
                } else {
                    wdl.entry(canonical).or_insert((code, pieces, path, magic));
                }
            }
        }

        self.found_wdl_files = wdl.len();
        self.found_dtz_files = dtz.len();
        if wdl.is_empty() {
            return;
        }

        let hash_len = (wdl.len().saturating_mul(4))
            .next_power_of_two()
            .max(HASH_SIZE);
        self.hash_table = vec![None; hash_len];
        self.hash_mask = hash_len - 1;

        for (canonical, (code, pieces, wdl_path, wdl_magic)) in wdl {
            self.max_cardinality = self.max_cardinality.max(pieces as i32);
            let dtz_entry = dtz.remove(&canonical);
            let table = TbTable::new(&code, [Some((wdl_path, wdl_magic)), dtz_entry]);
            let (key, key2) = (table.key, table.key2);
            let i = self.tables.len() as u32;
            self.tables.push(table);
            self.insert(key, i);
            if key2 != key {
                self.insert(key2, i);
            }
        }
    }

    /// What tables were found, unless no directory was given
    pub fn info(&self) -> Option<String> {
        if self.paths.is_empty() {
            return None;
        }
        let syzygy = format!(
            "Found {} WDL and {} DTZ tablebase files (up to {}-man).",
            self.found_wdl_files, self.found_dtz_files, self.max_cardinality
        );
        Some(match self.varibases.info() {
            None => syzygy,
            Some(info) if self.found_wdl_files + self.found_dtz_files == 0 => info,
            Some(info) => format!("{syzygy} {info}"),
        })
    }

    /// The most pieces of the tables found
    pub fn max_cardinality(&self) -> i32 {
        self.max_cardinality.max(self.varibases.max_cardinality())
    }

    /// Opens a file among the directories of the tables.
    fn open(&self, name: &str) -> Option<(File, PathBuf)> {
        self.paths.iter().find_map(|path| {
            let path = path.join(name);
            open_table_file(&path).ok().map(|file| (file, path))
        })
    }

    /// If the corresponding file exists, a new table is added to the list
    /// and the hash table. Called at init time.
    fn add(&mut self, pieces: &[PieceType]) {
        if pieces.len() > V::SYZYGY.max_pieces {
            return;
        }

        let mut code: String = pieces
            .iter()
            .map(|pt| PIECE_TO_CHAR[pt.idx()] as char)
            .collect();
        let second_king = 1 + code[1..].find('K').expect("a table has two kings");
        code.insert(second_king, 'v'); // KRK -> KRvK

        let [wdl_suffix, dtz_suffix] = V::SYZYGY.suffixes;

        if self.open(&format!("{code}{dtz_suffix}")).is_some() {
            self.found_dtz_files += 1;
        }

        // Only WDL file is checked
        if self.open(&format!("{code}{wdl_suffix}")).is_none() {
            return;
        }

        self.found_wdl_files += 1;
        self.max_cardinality = self.max_cardinality.max(pieces.len() as i32);

        let table = TbTable::new(&code, [None, None]);
        let (key, key2) = (table.key, table.key2);
        let i = self.tables.len() as u32;
        self.tables.push(table);

        // Insert into the hash keys for both colors: KRvK with KR white and
        // black
        self.insert(key, i);
        self.insert(key2, i);
    }

    fn insert(&mut self, mut key: Key, i: u32) {
        let mask = self.hash_mask;
        let mut home = home_bucket(key, mask);
        let mut entry = Some((key, i));
        let mut bucket = home;

        for _ in 0..self.hash_table.len() {
            let other = self.hash_table[bucket];
            let other_key = match other {
                Some((other_key, _)) if other_key != key => other_key,
                _ => {
                    self.hash_table[bucket] = entry;
                    return;
                }
            };

            // Robin Hood hashing: swap if the existing entry is closer to its
            // home bucket than the entry being inserted.
            let other_home_bucket = home_bucket(other_key, mask);
            let cur_dist = bucket.wrapping_sub(home) & mask;
            let other_dist = bucket.wrapping_sub(other_home_bucket) & mask;
            if other_dist < cur_dist {
                self.hash_table[bucket] = entry;
                entry = other;
                key = other_key;
                home = other_home_bucket;
            }
            bucket = (bucket + 1) & mask;
        }

        fail("TB hash table size too low!");
    }

    fn get(&self, key: Key) -> Option<&TbTable> {
        if self.hash_table.is_empty() {
            return None;
        }

        let mask = self.hash_mask;
        let mut bucket = home_bucket(key, mask);
        loop {
            match self.hash_table[bucket] {
                Some((k, i)) if k == key => return Some(&self.tables[i as usize]),
                None => return None,
                Some(_) => bucket = (bucket + 1) & mask,
            }
        }
    }

    /// The file of the table, mapped and initialized at first access, or
    /// None if missing. Thread safe: concurrent probes wait for the first.
    fn mapped<'a, const T: usize>(
        &self,
        e: &'a TbTable,
        pos: &Position<V>,
    ) -> Option<&'a MappedTable> {
        // Because TB is the only usage of materialKey, check it here in
        // debug mode
        debug_assert!(pos.material_key_is_ok());

        e.files[T]
            .get_or_init(|| {
                let (file, path, magic, label) = if let Some((ref path, magic)) = e.file_paths[T] {
                    let file = open_table_file(path).ok()?;
                    let label = path
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_default();
                    (file, path.clone(), magic, label)
                } else if !V::SYZYGY.one_king {
                    return None;
                } else {
                    // Pieces strings in decreasing order for each color, like
                    // ("KPP","KR")
                    let (mut w, mut b) = (String::new(), String::new());
                    for pt in (PAWN.0..=KING.0).rev() {
                        let ch = PIECE_TO_CHAR[pt as usize] as char;
                        for _ in 0..pos.count(WHITE, PieceType(pt)) {
                            w.push(ch);
                        }
                        for _ in 0..pos.count(BLACK, PieceType(pt)) {
                            b.push(ch);
                        }
                    }

                    let fname = if e.key == pos.material_key() {
                        format!("{w}v{b}")
                    } else {
                        format!("{b}v{w}")
                    } + V::SYZYGY.suffixes[T];

                    let (file, path) = self.open(&fname)?;
                    (file, path, V::SYZYGY.magics[T], fname)
                };

                let mapping = Mapping::new(file, &path, magic)?;
                let mut table = MappedTable {
                    mapping,
                    file_key: e.key,
                    items: Default::default(),
                    map: 0,
                };

                if set::<T>(
                    e,
                    &mut table,
                    V::SYZYGY.connected_kings,
                    V::SYZYGY.captures_compulsory,
                )
                .is_none()
                {
                    fail(&format!("Corrupted table in file {label}"));
                }
                Some(table)
            })
            .as_ref()
    }

    fn probe_table<const T: usize>(
        &self,
        pos: &Position<V>,
        result: &mut ProbeState,
        wdl: WdlScore,
    ) -> i32 {
        // An Atomic capture can explode a king. Such terminal positions are
        // not represented in a table file and must be classified before
        // material lookup (including the otherwise hard-coded KvK draw).
        if V::ATOMIC && (!pos.has_king(WHITE) || !pos.has_king(BLACK)) {
            *result = ProbeState::Ok;
            let stm_wins = pos.has_king(pos.side_to_move());

            return if T == WDL {
                if stm_wins { WDL_WIN } else { WDL_LOSS }
            } else {
                // Stored DTZ magnitudes are unsigned here; probe_dtz()
                // applies the WDL sign exactly once.
                1
            };
        }

        // KvK (only a forced draw in one-king variants; in Antichess KvK is a
        // real tablebase where a king can force the opponent to capture it).
        if V::SYZYGY.one_king && pos.count_both(ALL_PIECES) == 2 {
            return WDL_DRAW;
        }

        let Some(entry) = self.get(pos.material_key()) else {
            *result = ProbeState::Fail;
            return 0;
        };

        let Some(table) = self.mapped::<T>(entry, pos) else {
            *result = ProbeState::Fail;
            return 0;
        };

        do_probe_table::<V, T>(pos, entry, table, wdl, result)
    }

    // For a position where the side to move has a winning capture it is not
    // necessary to store a winning value so the generator treats such
    // positions as "don't care" and tries to assign to it a value that
    // improves the compression ratio. Similarly, if the side to move has a
    // drawing capture, then the position is at least drawn. If the position
    // is won, then the TB needs to store a win value. But if the position is
    // drawn, the TB may store a loss value if that is better for
    // compression. All of this means that during probing, the engine must
    // look at captures and probe their results and must probe the position
    // itself. The "best" result of these probes is the correct result for
    // the position. DTZ tables do not store values when a following move is
    // a zeroing winning move (winning capture or winning pawn move). Also,
    // DTZ store wrong values for positions where the best move is an ep-move
    // (even if losing). So in all these cases set the state to
    // ZEROING_BEST_MOVE.
    fn search<const CHECK_ZEROING_MOVES: bool>(
        &self,
        pos: &mut Position<V>,
        result: &mut ProbeState,
    ) -> WdlScore {
        // Fast path for quiet positions with no en passant (and no pawns when
        // checking zeroing moves): move_count is guaranteed 0 and no_more_moves
        // is false, so MoveList::new::<ALL> can be skipped with identical
        // (WdlScore, ProbeState).
        if pos.ep_square() == Square::NONE
            && (!CHECK_ZEROING_MOVES || pos.pieces_cpt(pos.side_to_move(), PAWN).is_empty())
            && !pos.has_pseudo_capture()
        {
            let value = self.probe_table::<WDL>(pos, result, WDL_DRAW);
            if *result == ProbeState::Fail {
                return WDL_DRAW;
            }
            *result = ProbeState::Ok;
            return value;
        }

        let mut best_value = WDL_LOSS;
        let mut scratch = V::Dirties::default();

        let move_list = MoveList::new::<ALL>(pos);
        let total_count = move_list.len();
        let mut move_count = 0;

        for &m in &move_list {
            if !pos.capture(m) && (!CHECK_ZEROING_MOVES || pos.moved_piece(m).type_of() != PAWN) {
                continue;
            }

            move_count += 1;

            pos.make_move(m, &mut scratch);
            let value = -self.search::<false>(pos, result);
            pos.undo_move(m);

            if *result == ProbeState::Fail {
                return WDL_DRAW;
            }

            if value > best_value {
                best_value = value;

                if value >= WDL_WIN {
                    // Winning DTZ-zeroing move
                    *result = ProbeState::ZeroingBestMove;
                    return value;
                }
            }
        }

        // In case we have already searched all the legal moves we don't have
        // to probe the TB because the stored score could be wrong. For
        // instance TB tables do not contain information on position with ep
        // rights, so in this case the result of probe_wdl_table is wrong.
        // Also in case of only capture moves, for instance here
        // 4K3/4q3/6p1/2k5/6p1/8/8/8 w - - 0 7, we have to return with
        // ZEROING_BEST_MOVE set.
        let no_more_moves = move_count != 0 && move_count == total_count;

        let value = if no_more_moves {
            best_value
        } else {
            let value = self.probe_table::<WDL>(pos, result, WDL_DRAW);

            if *result == ProbeState::Fail {
                return WDL_DRAW;
            }
            value
        };

        // DTZ stores a "don't care" value if bestValue is a win
        if best_value >= value {
            *result = if best_value > WDL_DRAW || no_more_moves {
                ProbeState::ZeroingBestMove
            } else {
                ProbeState::Ok
            };
            return best_value;
        }

        *result = ProbeState::Ok;
        value
    }

    /// Probe the WDL table for a particular position. If *result != FAIL,
    /// the probe was successful. The return value is from the point of view
    /// of the side to move:
    ///
    /// -2 : loss
    /// -1 : loss, but draw under 50-move rule
    ///  0 : draw
    ///  1 : win, but draw under 50-move rule
    ///  2 : win
    ///
    /// Varibases' tables are the quicker to probe. Without the 50-move rule, their
    /// cursed wins are wins like any other.
    #[inline(never)]
    pub fn probe_wdl(
        &self,
        pos: &mut Position<V>,
        rule50: bool,
        result: &mut ProbeState,
    ) -> WdlScore {
        *result = ProbeState::Ok;
        if let Some(wdl) = self.varibases.probe_wdl(pos, rule50) {
            return wdl;
        }
        if V::SYZYGY.captures_compulsory {
            return self.probe_antichess_wdl(pos, result);
        }
        self.search::<false>(pos, result)
    }

    /// The score of a position `ply` plies from the root by its distance to the
    /// end of the game, and whether that stands: not if the 50-move rule may come
    /// before, or if it is too far off for a mate score. None if no table of
    /// varibases tells the distance.
    pub fn probe_dtw(
        &self,
        pos: &mut Position<V>,
        ply: i32,
        rule50: bool,
    ) -> Option<(Value, bool)> {
        let value = self.varibases.probe_dtw(pos)?;
        let plies = plies_to_mate(value);
        let stands = value == VALUE_DRAW
            || (ply + plies < MAX_PLY && !(rule50 && pos.rule50_count() + plies > 100));
        Some((value - value.signum() * ply, stands))
    }

    /// The same score by the 50-move rule, None if a table of varibases is missing
    /// or if it is too far off for a mate score.
    pub fn probe_by_rule(&self, pos: &mut Position<V>, ply: i32) -> Option<Value> {
        let value = self.varibases.probe_by_rule(pos)?;
        let near = value == VALUE_DRAW || ply + plies_to_mate(value) < MAX_PLY;
        near.then_some(value - value.signum() * ply)
    }

    fn probe_antichess_wdl(&self, pos: &mut Position<V>, result: &mut ProbeState) -> WdlScore {
        if pos.is_antichess_win() {
            *result = ProbeState::ZeroingBestMove;
            return WDL_WIN;
        }
        if pos.is_antichess_loss() {
            *result = ProbeState::ZeroingBestMove;
            return WDL_LOSS;
        }
        if !pos.antichess_has_captures() {
            if self.get(pos.material_key()).is_none() {
                *result = ProbeState::Fail;
                return WDL_DRAW;
            }
            if !pos.antichess_has_quiet_move() {
                *result = ProbeState::ZeroingBestMove;
                return WDL_WIN;
            }
            if pos.count_both(ALL_PIECES) <= 5 {
                return self.probe_table::<WDL>(pos, result, WDL_DRAW);
            }
        }
        let (wdl, state) = self.probe_compulsory_captures(pos, WDL_LOSS, WDL_WIN, false, result);
        if *result != ProbeState::Fail {
            *result = match state {
                AntiState::ZeroingBestMove => ProbeState::ZeroingBestMove,
                AntiState::Normal | AntiState::Threat => ProbeState::Ok,
            };
        }
        wdl
    }

    fn probe_compulsory_captures(
        &self,
        pos: &mut Position<V>,
        mut alpha: WdlScore,
        beta: WdlScore,
        threats: bool,
        result: &mut ProbeState,
    ) -> (WdlScore, AntiState) {
        if pos.is_antichess_win() {
            return (WDL_WIN, AntiState::ZeroingBestMove);
        }
        if pos.is_antichess_loss() {
            return (WDL_LOSS, AntiState::ZeroingBestMove);
        }

        let us = pos.side_to_move();
        if pos.antichess_has_captures() {
            if pos.count(!us, ALL_PIECES) > 1 {
                let v = self.probe_antichess_captures(pos, alpha, beta, result);
                return (v, AntiState::ZeroingBestMove);
            }
            return (WDL_LOSS, AntiState::ZeroingBestMove);
        }
        if !pos.antichess_has_quiet_move() {
            return (WDL_WIN, AntiState::ZeroingBestMove);
        }

        let mut threats_found = false;
        if threats || pos.count_both(ALL_PIECES) >= 6 {
            let mut scratch = V::Dirties::default();
            let our_one_piece = pos.count(us, ALL_PIECES) == 1;
            for &m in &MoveList::new::<ALL>(pos) {
                if pos.moved_piece(m).type_of() != PAWN {
                    pos.make_move(m, &mut scratch);
                    let opp_has_cap = pos.antichess_has_captures();
                    let v_plus = if opp_has_cap {
                        if our_one_piece {
                            WDL_LOSS
                        } else {
                            self.probe_antichess_captures(pos, -beta, -alpha, result)
                        }
                    } else {
                        0
                    };
                    pos.undo_move(m);

                    if *result == ProbeState::Fail {
                        return (WDL_DRAW, AntiState::Normal);
                    }
                    if opp_has_cap {
                        let v = -v_plus;
                        if v > alpha {
                            threats_found = true;
                            alpha = v;
                            if alpha >= beta {
                                return (v, AntiState::Threat);
                            }
                        }
                    }
                }
            }
        }

        let v = self.probe_table::<WDL>(pos, result, WDL_DRAW);
        if *result == ProbeState::Fail {
            return (WDL_DRAW, AntiState::Normal);
        }
        if v > alpha {
            (v, AntiState::Normal)
        } else {
            (
                alpha,
                if threats_found {
                    AntiState::Threat
                } else {
                    AntiState::Normal
                },
            )
        }
    }

    fn probe_antichess_captures(
        &self,
        pos: &mut Position<V>,
        mut alpha: WdlScore,
        beta: WdlScore,
        result: &mut ProbeState,
    ) -> WdlScore {
        let mut scratch = V::Dirties::default();
        for &m in &MoveList::new::<ALL>(pos) {
            pos.make_move(m, &mut scratch);
            let (v_plus, _) = self.probe_compulsory_captures(pos, -beta, -alpha, false, result);
            pos.undo_move(m);

            if *result == ProbeState::Fail {
                return WDL_DRAW;
            }
            let v = -v_plus;
            if v > alpha {
                alpha = v;
                if alpha >= beta {
                    break;
                }
            }
        }
        alpha
    }

    fn probe_antichess_dtz(
        &self,
        pos: &mut Position<V>,
        result: &mut ProbeState,
        allow_change_stm: bool,
    ) -> i32 {
        let (wdl, state) = self.probe_compulsory_captures(pos, WDL_LOSS, WDL_WIN, true, result);
        if *result == ProbeState::Fail || wdl == WDL_DRAW {
            return 0;
        }

        let us = pos.side_to_move();
        let us_pieces = pos.pieces_c(us);
        let us_pawns = pos.pieces_cpt(us, PAWN);

        if state == AntiState::ZeroingBestMove || us_pieces == us_pawns {
            *result = ProbeState::ZeroingBestMove;
            return dtz_before_zeroing(wdl);
        }

        // Winning side: check for a winning non-capture pawn move (DTZ = 1)
        // before reporting a threat move (DTZ = 2), since a position may have
        // both a winning threat and a faster winning pawn push.
        if wdl > WDL_DRAW && us_pawns.any() {
            let mut scratch = V::Dirties::default();
            for &m in &MoveList::new::<ALL>(pos) {
                if !pos.capture(m) && pos.moved_piece(m).type_of() == PAWN {
                    pos.make_move(m, &mut scratch);
                    let mut child_r = ProbeState::Ok;
                    let mut child_wdl = self.probe_antichess_wdl(pos, &mut child_r);
                    if child_r == ProbeState::Fail {
                        child_r = ProbeState::Ok;
                        child_wdl = self
                            .probe_compulsory_captures(pos, WDL_LOSS, WDL_WIN, true, &mut child_r)
                            .0;
                    }
                    pos.undo_move(m);
                    if child_r == ProbeState::Fail {
                        *result = ProbeState::Fail;
                        return 0;
                    }
                    if -child_wdl == wdl {
                        *result = ProbeState::ZeroingBestMove;
                        return dtz_before_zeroing(wdl);
                    }
                }
            }
        }
        if state == AntiState::Threat && wdl > WDL_DRAW {
            *result = ProbeState::Ok;
            return dtz_before_zeroing(wdl) + 1;
        }

        let dtz = self.probe_table::<DTZ>(pos, result, wdl);
        if *result == ProbeState::Fail {
            return 0;
        }
        if *result != ProbeState::ChangeStm {
            if wdl == WDL_LOSS && dtz > 1 && is_antichess_loss_in_one(pos) {
                return -1;
            }
            // When the opponent only has pawns, any quiet move that does not
            // stalemate them forces a zeroing pawn move on ply 2 (true
            // DTZ = ±2), correcting `SINGLE_VALUE` tables such as `KvP` /
            // `RBPPvP` without weakening `SINGLE_VALUE` tables with non-pawns
            // (e.g. `RRvN`, which reaches true DTZ 4).
            if (wdl == WDL_WIN || wdl == WDL_LOSS)
                && dtz > 2
                && pos.pieces_c(!us) == pos.pieces_cpt(!us, PAWN)
            {
                return 2 * sign_of(wdl);
            }
            let cursed = wdl == WDL_BLESSED_LOSS || wdl == WDL_CURSED_WIN;
            return (dtz + 100 * i32::from(cursed)) * sign_of(wdl);
        }

        if !allow_change_stm {
            *result = ProbeState::Fail;
            return 0;
        }

        *result = ProbeState::Ok;
        let mut scratch = V::Dirties::default();
        let mut best: Option<i32> = if wdl > WDL_DRAW {
            None
        } else {
            Some(dtz_before_zeroing(wdl))
        };

        for &m in &MoveList::new::<ALL>(pos) {
            if pos.capture(m) || pos.moved_piece(m).type_of() == PAWN {
                continue;
            }
            pos.make_move(m, &mut scratch);
            if !pos.antichess_has_legal_move() {
                // `m` leaves the opponent stalemated (immediate 1-ply loss for
                // `us`): losing for `wdl > WDL_DRAW`, and for losing `wdl`,
                // `best` already starts at `dtz_before_zeroing(wdl) <= -1`.
                pos.undo_move(m);
                continue;
            }
            let mut child_r = ProbeState::Ok;
            let child_wdl = self.probe_antichess_wdl(pos, &mut child_r);
            let matches_sign = child_r != ProbeState::Fail && (-child_wdl).signum() == wdl.signum();
            let child_dtz = if matches_sign {
                self.probe_antichess_dtz(pos, &mut child_r, false)
            } else {
                0
            };
            pos.undo_move(m);

            if child_r == ProbeState::Fail {
                *result = ProbeState::Fail;
                return 0;
            }
            if !matches_sign {
                continue;
            }

            let v = -child_dtz;
            if v.signum() == wdl.signum() {
                let next = v + sign_of(v);
                if best.is_none_or(|b| next < b) {
                    best = Some(next);
                }
            }
        }

        match best {
            Some(v) => v,
            None => {
                *result = ProbeState::Fail;
                0
            }
        }
    }

    /// Probe the DTZ table for a particular position. If *result != FAIL,
    /// the probe was successful. The return value is from the point of view
    /// of the side to move:
    ///
    /// ```text
    ///         n < -100 : loss, but draw under 50-move rule
    /// -100 <= n < -1   : loss in n ply (assuming 50-move counter == 0)
    ///        -1        : loss, the side to move is mated
    ///         0        : draw
    ///     1 < n <= 100 : win in n ply (assuming 50-move counter == 0)
    ///   100 < n        : win, but draw under 50-move rule
    /// ```
    ///
    /// The return value n can be off by 1: a return value -n can mean a loss
    /// in n+1 ply and a return value +n can mean a win in n+1 ply. This
    /// cannot happen for tables with positions exactly on the "edge" of the
    /// 50-move rule.
    ///
    /// This implies that if dtz > 0 is returned, the position is certainly a
    /// win if dtz + 50-move-counter <= 99. Care must be taken that the engine
    /// picks moves that preserve dtz + 50-move-counter <= 99.
    ///
    /// If n = 100 immediately after a capture or pawn move, then the position
    /// is also certainly a win, and during the whole phase until the next
    /// capture or pawn move, the inequality to be preserved is dtz +
    /// 50-move-counter <= 100.
    ///
    /// In short, if a move is available resulting in dtz + 50-move-counter
    /// <= 99, then do not accept moves leading to dtz + 50-move-counter ==
    /// 100.
    ///
    /// Varibases' tables tell n exactly, but for a draw under the 50-move rule
    /// no more than that it is one, as 101 or -101. Syzygy's then tell more.
    pub fn probe_dtz(&self, pos: &mut Position<V>, result: &mut ProbeState) -> i32 {
        *result = ProbeState::Ok;
        let own = self.varibases.probe_dtz(pos);
        if let Some(dtz) = own
            && dtz.abs() <= 100
        {
            return dtz;
        }
        let dtz = self.probe_syzygy_dtz(pos, result);
        match own {
            Some(own) if *result == ProbeState::Fail => {
                *result = ProbeState::Ok;
                own
            }
            _ => dtz,
        }
    }

    fn probe_syzygy_dtz(&self, pos: &mut Position<V>, result: &mut ProbeState) -> i32 {
        *result = ProbeState::Ok;
        if V::SYZYGY.captures_compulsory {
            return self.probe_antichess_dtz(pos, result, true);
        }
        let wdl = self.search::<true>(pos, result);

        // DTZ tables don't store draws
        if *result == ProbeState::Fail || wdl == WDL_DRAW {
            return 0;
        }

        // DTZ stores a 'don't care value in this case, or even a plain wrong
        // one as in case the best move is a losing ep, so it cannot be
        // probed.
        if *result == ProbeState::ZeroingBestMove {
            return dtz_before_zeroing(wdl);
        }

        let dtz = self.probe_table::<DTZ>(pos, result, wdl);

        if *result == ProbeState::Fail {
            return 0;
        }

        if *result != ProbeState::ChangeStm {
            let cursed = wdl == WDL_BLESSED_LOSS || wdl == WDL_CURSED_WIN;
            return (dtz + 100 * i32::from(cursed)) * sign_of(wdl);
        }

        // DTZ stores results for the other side, so we need to do a 1-ply
        // search and find the winning move that minimizes DTZ.
        let mut scratch = V::Dirties::default();
        let mut min_dtz = 0xFFFF;

        for &m in &MoveList::new::<ALL>(pos) {
            let zeroing = pos.capture(m) || pos.moved_piece(m).type_of() == PAWN;

            pos.make_move(m, &mut scratch);

            // For zeroing moves we want the dtz of the move _before_ doing
            // it, otherwise we will get the dtz of the next move sequence.
            // Search the position after the move to get the score sign
            // (because even in a winning position we could make a losing
            // capture or go for a draw).
            let mut dtz = if zeroing {
                -dtz_before_zeroing(self.search::<false>(pos, result))
            } else {
                -self.probe_syzygy_dtz(pos, result)
            };

            // If the move mates, force minDTZ to 1
            if dtz == 1 && pos.in_check() && MoveList::new::<ALL>(pos).is_empty() {
                min_dtz = 1;
            }

            // Convert result from 1-ply search. Zeroing moves are already
            // accounted by dtz_before_zeroing() that returns the DTZ of the
            // previous move.
            if !zeroing {
                dtz += sign_of(dtz);
            }

            // Skip the draws and if we are winning only pick positive dtz
            if dtz < min_dtz && sign_of(dtz) == sign_of(wdl) {
                min_dtz = dtz;
            }

            pos.undo_move(m);

            if *result == ProbeState::Fail {
                return 0;
            }
        }

        // When there are no legal moves, the position is mate: we return -1
        if min_dtz == 0xFFFF { -1 } else { min_dtz }
    }

    /// Use the distances of varibases' tables to rank root moves: the quickest
    /// win first and the quickest loss last, with the mate as their score. If all
    /// kinds of tables are there, they go by the 50-move rule.
    ///
    /// None indicates that not all probes were successful. Otherwise tells
    /// whether this settles the root, or the 50-move rule or a repetition may
    /// yet make a draw of the best result. For such an open root the search has
    /// to find what stands, so all its wins get one score, and all its losses.
    fn root_probe_dtw(
        &self,
        pos: &mut Position<V>,
        root_moves: &mut [RootMove],
        rule50: bool,
        open: bool,
        time_abort: &dyn Fn() -> bool,
    ) -> Option<bool> {
        let mut scratch = V::Dirties::default();

        // No position comes twice on the way to a mate. So one can only come for
        // the third time if some position has been there twice since the last
        // zeroing move.
        let repeated = pos.has_repeated();
        let (mut best_rank, mut best_value) = ((-VALUE_INFINITE, true), (-VALUE_INFINITE, true));

        for m in root_moves.iter_mut() {
            pos.make_move(m.pv[0], &mut scratch);
            let mut told = if (rule50 && pos.is_draw(1)) || pos.is_repetition(1) {
                Some((VALUE_DRAW, true))
            } else {
                self.probe_dtw(pos, 1, rule50)
            };
            // A draw by the rule keeps its rank, as the other side may yet go wrong,
            // but it needs no search.
            let mut drawn = false;
            if rule50 && let Some((_, false)) = told {
                match self.probe_by_rule(pos, 1) {
                    Some(VALUE_DRAW) => drawn = true,
                    Some(value) => told = Some((value, true)),
                    None => {}
                }
            }
            // Whether the result would stand if the rule's count began here, as after a
            // capture or pawn move it does. Of a win too long for the rule only an
            // outcome tells.
            let anew = self.varibases.probe_wdl(pos, rule50);
            let anew = anew.map(|wdl| wdl % 2 == 0);
            let begins = pos.rule50_count() == 0;
            let repeated = repeated && !begins;
            pos.undo_move(m.pv[0]);

            if time_abort() {
                return None;
            }

            let (value, stands) = told?;
            let stands = value == VALUE_DRAW || (stands && !repeated);
            // The more may make a draw of a result, the nearer it ranks to the draws.
            // Equal ones go by their length.
            let doubts = match anew {
                _ if stands => 0,
                Some(true) if begins => 1,
                Some(true) => 2,
                None => 3,
                Some(false) => 4,
            };
            m.tb_rank = value.signum() * 2 * MAX_PLY * doubts - value;
            m.tb_score = if open && anew == Some(true) && !drawn {
                -value.signum() * VALUE_TB
            } else if stands {
                -value
            } else {
                VALUE_DRAW - 2 * value.signum()
            };
            best_rank = best_rank.max((m.tb_rank, stands || drawn));
            best_value = best_value.max((-value, stands || drawn));
        }

        Some(best_rank.1 && best_value.1)
    }

    /// Use the DTZ tables to rank root moves.
    ///
    /// A return value false indicates that not all probes were successful.
    pub fn root_probe(
        &self,
        pos: &mut Position<V>,
        root_moves: &mut [RootMove],
        rule50: bool,
        rank_dtz: bool,
        time_abort: &dyn Fn() -> bool,
    ) -> bool {
        let mut result = ProbeState::Ok;
        let mut scratch = V::Dirties::default();

        // Obtain 50-move counter for the root position
        let cnt50 = pos.rule50_count();

        // Check whether a position was repeated since the last zeroing move.
        let rep = pos.has_repeated();

        let bound = if rule50 { MAX_DTZ / 2 - 100 } else { 1 };

        // Probe and rank each move
        for m in root_moves.iter_mut() {
            pos.make_move(m.pv[0], &mut scratch);

            // Calculate dtz for the current move counting from the root
            // position
            let mut dtz = if pos.rule50_count() == 0 {
                // In case of a zeroing move, dtz is one of -101/-1/0/1/101
                let wdl = -self.probe_wdl(pos, rule50, &mut result);
                dtz_before_zeroing(wdl)
            } else if (rule50 && pos.is_draw(1)) || pos.is_repetition(1) {
                // In case a root move leads to a draw by repetition or 50-move
                // rule, we set dtz to zero. Note: since we are only 1 ply from
                // the root, this must be a true 3-fold repetition inside the
                // game history.
                0
            } else {
                // Otherwise, take dtz for the new position and correct by 1
                // ply
                let dtz = -self.probe_dtz(pos, &mut result);
                dtz + sign_of(dtz)
            };

            // Make sure that a mating move is assigned a dtz value of 1, and an
            // Antichess move that stalemates the opponent is assigned -1.
            if pos.in_check() && dtz == 2 && MoveList::new::<ALL>(pos).is_empty() {
                dtz = 1;
            } else if V::SYZYGY.captures_compulsory && dtz == -2 && !pos.antichess_has_legal_move()
            {
                dtz = -1;
            }

            pos.undo_move(m.pv[0]);

            if time_abort() || result == ProbeState::Fail {
                return false;
            }

            // Better moves are ranked higher. Certain wins are ranked equally.
            // Losing moves are ranked equally unless a 50-move draw is in
            // sight.
            let rank_dtz_term = if rank_dtz { dtz } else { 0 };
            let r = match dtz.cmp(&0) {
                Ordering::Greater if dtz + cnt50 <= 99 && !rep => MAX_DTZ - rank_dtz_term,
                Ordering::Greater => MAX_DTZ / 2 - (dtz + cnt50),
                Ordering::Less if -dtz * 2 + cnt50 < 100 => -MAX_DTZ - rank_dtz_term,
                Ordering::Less => -MAX_DTZ / 2 + (-dtz + cnt50),
                Ordering::Equal => 0,
            };
            m.tb_rank = r;

            // Determine the score to be displayed for this move. Assign at
            // least 1 cp to cursed wins and let it grow to 49 cp as the
            // positions gets closer to a real win.
            m.tb_score = if r >= bound {
                VALUE_TB
            } else if r > 0 {
                (3.max(r - (MAX_DTZ / 2 - 200)) * PAWN_VALUE) / 200
            } else if r == 0 {
                VALUE_DRAW
            } else if r > -bound {
                ((-3).min(r + (MAX_DTZ / 2 - 200)) * PAWN_VALUE) / 200
            } else {
                -VALUE_TB
            };
        }

        true
    }

    /// Use the WDL tables to rank root moves. This is a fallback for the case
    /// that some or all DTZ tables are missing.
    ///
    /// A return value false indicates that not all probes were successful.
    pub fn root_probe_wdl(
        &self,
        pos: &mut Position<V>,
        root_moves: &mut [RootMove],
        rule50: bool,
    ) -> bool {
        const WDL_TO_RANK: [i32; 5] = [-MAX_DTZ, -MAX_DTZ + 101, 0, MAX_DTZ - 101, MAX_DTZ];

        let mut result = ProbeState::Ok;
        let mut scratch = V::Dirties::default();

        // Probe and rank each move
        for m in root_moves.iter_mut() {
            pos.make_move(m.pv[0], &mut scratch);

            let mut wdl = if (rule50 && pos.is_draw(1)) || pos.is_repetition(1) {
                WDL_DRAW
            } else {
                -self.probe_wdl(pos, rule50, &mut result)
            };

            pos.undo_move(m.pv[0]);

            if result == ProbeState::Fail {
                return false;
            }

            m.tb_rank = WDL_TO_RANK[(wdl + 2) as usize];

            if !rule50 {
                wdl = wdl.signum() * WDL_WIN;
            }
            m.tb_score = WDL_TO_VALUE[(wdl + 2) as usize];
        }

        true
    }

    /// Ranks the root moves by the tables, best first, if the root position
    /// is in them, and says how the search is to probe them.
    pub fn rank_root_moves(
        &self,
        options: &SyzygyOptions,
        pos: &mut Position<V>,
        root_moves: &mut [RootMove],
        rank_dtz: bool,
        time_abort: &dyn Fn() -> bool,
    ) -> TbConfig {
        let mut config = TbConfig::default();

        if root_moves.is_empty() {
            return config;
        }

        config.root_in_tb = false;
        config.use_rule50 = options.rule50;
        config.probe_depth = options.probe_depth;
        config.cardinality = options.probe_limit;

        let mut dtz_available = true;

        // Tables with fewer pieces than SyzygyProbeLimit are searched with
        // probeDepth == DEPTH_ZERO
        if config.cardinality > self.max_cardinality() {
            config.cardinality = self.max_cardinality();
            config.probe_depth = 0;
        }

        if config.cardinality >= pos.count_both(ALL_PIECES) && !pos.can_castle(ANY_CASTLING) {
            // Use DTZ to rank the moves if checkmate is the only zeroing move
            let rank_dtz = rank_dtz || pos.dtz_is_dtm();

            // Rank moves by their distance to the end of the game, or using DTZ
            // tables if a draw may come before. Bail out if time_abort flags
            // zeitnot
            let rule50 = options.rule50;
            let settled = self.root_probe_dtw(pos, root_moves, rule50, false, time_abort);
            config.root_in_tb = settled == Some(true)
                || self.root_probe(pos, root_moves, rule50, rank_dtz, time_abort);

            if !config.root_in_tb && !time_abort() {
                // DTZ tables are missing; try to rank moves by distance all the
                // same, or using WDL tables
                dtz_available = false;
                config.root_in_tb = settled.is_some()
                    && self
                        .root_probe_dtw(pos, root_moves, rule50, true, time_abort)
                        .is_some()
                    || self.root_probe_wdl(pos, root_moves, rule50);
            }
        }

        if config.root_in_tb {
            config.dtz_ranked = dtz_available;
            // Sort moves according to TB rank
            root_moves.sort_by_key(|m| std::cmp::Reverse(m.tb_rank));

            // Probe during search only if DTZ is not available and we are
            // winning
            if dtz_available || root_moves[0].tb_score <= VALUE_DRAW {
                config.cardinality = 0;
            }
        } else {
            // Clean up if root_probe() and root_probe_wdl() have failed
            for m in root_moves.iter_mut() {
                m.tb_rank = 0;
            }
        }

        config
    }
}

/// The value stored at index `idx` of the table `d` in `bytes`.
fn decompress_pairs(d: &PairsData, bytes: &[u8], idx: u64) -> i32 {
    // Special case where all table positions store the same value
    if d.flags & SINGLE_VALUE != 0 {
        return i32::from(d.min_sym_len);
    }

    // First we need to locate the right block that stores the value at index
    // "idx". Because each block n stores blockLength[n] + 1 values, the index
    // i of the block that contains the value at position idx is:
    //
    //                    for (i = -1, sum = 0; sum <= idx; i++)
    //                        sum += blockLength[i + 1] + 1;
    //
    // This can be slow, so we use SparseIndex[] populated with a set of
    // SparseEntry that point to known indices into blockLength[]. Namely
    // SparseIndex[k] is a SparseEntry that stores the blockLength[] index and
    // the offset within that block of the value with index I(k), where:
    //
    //       I(k) = k * d->span + d->span / 2      (1)

    // First step is to get the 'k' of the I(k) nearest to our idx, using
    // definition (1); `span` is always a power of two (`1 << d.span_shift`).
    let span = d.span as u64;
    let k = (idx >> d.span_shift) as u32 as usize;

    // Then we read the corresponding SparseIndex[] entry
    let entry = d.sparse_index + 6 * k;
    let mut block = u32_le(bytes, entry);
    let mut offset = i32::from(u16_le(bytes, entry + 4));

    // Now compute the difference idx - I(k). From the definition of k, we
    // know that
    //
    //       idx = k * d->span + idx % d->span    (2)
    //
    // So from (1) and (2) we can compute idx - I(K):
    let diff = (idx & (span - 1)).wrapping_sub(span >> 1) as i32;

    // Sum the above to offset to find the offset corresponding to our idx
    offset = offset.wrapping_add(diff);

    if block >= d.block_length_size {
        block = d.block_length_size - 1;
    }

    let block_length = |block: u32| i32::from(u16_le(bytes, d.block_length + 2 * block as usize));

    // Move to the previous/next block, until we reach the correct block that
    // contains idx, that is when 0 <= offset <= d->blockLength[block]
    while offset < 0 && block > 0 {
        block -= 1;
        offset += block_length(block) + 1;
    }

    while offset > block_length(block) && block + 1 < d.block_length_size {
        offset -= block_length(block) + 1;
        block += 1;
    }

    // Finally, we find the start address of our block of canonical Huffman
    // symbols
    let mut ptr = ((block as usize) << d.block_shift).saturating_add(d.data);

    // Read the first 64 bits in our block, this is a (truncated) sequence of
    // unknown number of symbols of unknown length but we know the first one
    // is at the beginning of this 64-bit sequence.
    let mut buf64 = if ptr.saturating_add(8) <= d.data_end {
        u64_be(bytes, ptr)
    } else {
        0
    };
    ptr = ptr.saturating_add(8);
    let mut buf64_size: i32 = 64;
    let mut sym;

    loop {
        // This is the symbol length - d->min_sym_len
        let mut len = 0;

        // Now get the symbol length. For any symbol s64 of length l
        // right-padded to 64 bits we know that d->base64[l-1] >= s64 >=
        // d->base64[l] so we can find the symbol length iterating through
        // base64[].
        while buf64 < d.base64[len] {
            len += 1;
        }

        // All the symbols of a given length are consecutive integers
        // (numerical sequence property), so we can compute the offset of our
        // symbol of length len, stored at the beginning of buf64.
        sym = ((buf64 - d.base64[len]) >> (64 - len - usize::from(d.min_sym_len))) as usize;

        // Now add the value of the lowest symbol of length len to get our
        // symbol, of 12 bits
        sym = sym.wrapping_add(usize::from(d.lowest_sym[len])) & (SYM_COUNT - 1);

        // If our offset is within the number of values represented by symbol
        // sym, we are done.
        if offset < d.symlen(sym) + 1 {
            break;
        }

        // ...otherwise update the offset and continue to iterate
        offset -= d.symlen(sym) + 1;
        len += usize::from(d.min_sym_len); // Get the real length
        buf64 <<= len; // Consume the just processed symbol
        buf64_size -= len as i32;

        if buf64_size <= 32 {
            // Refill the buffer
            buf64_size += 32;
            if ptr.saturating_add(4) <= d.data_end {
                buf64 |= u64::from(u32_be(bytes, ptr))
                    .checked_shl((64 - buf64_size) as u32)
                    .unwrap_or(0);
            }
            ptr = ptr.saturating_add(4);
        }
    }

    // Now we have our symbol that expands into d->symlen[sym] + 1 symbols.
    // We binary-search for our value recursively expanding into the left and
    // right child symbols until we reach a leaf node where symlen[sym] + 1 ==
    // 1 that will store the value we need.
    while d.symlen(sym) != 0 {
        let left = d.left(sym);

        // If a symbol contains 36 sub-symbols (d->symlen[sym] + 1 = 36) and
        // expands in a pair (d->symlen[left] = 23, d->symlen[right] = 11),
        // then we know that, for instance, the tenth value (offset = 10) will
        // be on the left side because in Recursive Pairing child symbols are
        // adjacent.
        if offset < d.symlen(left) + 1 {
            sym = left;
        } else {
            offset -= d.symlen(left) + 1;
            sym = d.right(sym);
        }
    }

    d.left(sym) as i32
}

// DTZ scores are sorted by frequency of occurrence and then assigned the
// values 0, 1, 2, ... in order of decreasing frequency. This is done for each
// of the four WDLScore values. The mapping information necessary to
// reconstruct the original values are stored in the TB file and read during
// map[] init.
fn map_score<const T: usize>(table: &MappedTable, d: &PairsData, value: i32, wdl: WdlScore) -> i32 {
    if T == WDL {
        return value - 2;
    }

    const WDL_MAP: [usize; 5] = [1, 3, 0, 2, 0];

    let flags = d.flags;
    let mut value = value;

    if flags & MAPPED != 0 {
        let bytes = table.mapping.bytes();
        let i = usize::from(d.map_idx[WDL_MAP[(wdl + 2) as usize]]) + value as usize;
        value = if flags & WIDE != 0 {
            i32::from(u16_le(bytes, table.map + 2 * i))
        } else {
            i32::from(bytes[table.map + i])
        };
    }

    // DTZ tables store distance to zero in number of moves or plies. We want
    // to return plies, so we have to convert to plies when needed.
    if (wdl == WDL_WIN && flags & WIN_PLIES == 0)
        || (wdl == WDL_LOSS && flags & LOSS_PLIES == 0)
        || wdl == WDL_CURSED_WIN
        || wdl == WDL_BLESSED_LOSS
    {
        value *= 2;
    }

    value + 1
}

/// The index of the two kings that lead a table without other unique
/// pieces, mirrored into the a1-d1-d4 triangle and, when the first is on the
/// a1-h8 diagonal, the second not above it: one of 462 pairs in chess, and of
/// 518 where the kings may stand next to each other, as in Atomic, ordered
/// then as three unique pieces are.
fn kings_index(s0: usize, s1: usize, connected_kings: bool) -> i32 {
    if !connected_kings {
        return MAPS.kk[MAPS.a1d1d4[s0] as usize][s1];
    }

    let rank = |s: usize| (s >> 3) as i32;
    let off = |s: usize| off_a1h8(s) != 0;
    let adjust = i32::from(s1 > s0);

    if off(s0) {
        MAPS.a1d1d4[s0] * 63 + (s1 as i32 - adjust)
    } else if off(s1) {
        6 * 63 + rank(s0) * 28 + MAPS.b1h1h7[s1]
    } else {
        6 * 63 + 4 * 28 + rank(s0) * 7 + (rank(s1) - adjust)
    }
}

/// Computes a unique index out of a position and uses it to probe the TB
/// file. To encode k pieces of the same type and color, first sort the
/// pieces by square in ascending order s1 <= s2 <= ... <= sk then compute the
/// unique index as:
///
/// ```text
/// idx = Binomial[1][s1] + Binomial[2][s2] + ... + Binomial[k][sk]
/// ```
fn do_probe_table<V: Variant, const T: usize>(
    pos: &Position<V>,
    entry: &TbTable,
    table: &MappedTable,
    wdl: WdlScore,
    result: &mut ProbeState,
) -> i32 {
    let sides = if T == WDL { 2 } else { 1 };
    let mut squares = [Square(0); TBPIECES];
    let mut size = 0;
    let mut lead_pawns_cnt = 0;
    let mut used = Bitboard(0);
    let mut tb_file = FILE_A as usize;

    // A given TB entry like KRK has associated two material keys: KRvk and
    // Kvkr. If both sides have the same pieces keys are equal. In this case
    // TB tables only stores the 'white to move' case, so if the position to
    // lookup has black to move, we need to switch the color and flip the
    // squares before to lookup.
    let symmetric_black_to_move = entry.key == entry.key2 && pos.side_to_move() == BLACK;

    // TB files are calculated for white as the stronger side (or whichever side
    // is stored unflipped in the file header, as in Antichess pawned tables
    // like BvP.gtbw). A position matching `table.file_key` needs no flip;
    // otherwise we switch colors and flip ranks before looking up.
    let black_stronger = pos.material_key() != table.file_key;

    let flip = symmetric_black_to_move || black_stronger;
    let flip_color = if flip { 8 } else { 0 };
    let flip_squares = if flip { 56 } else { 0 };
    let stm = usize::from(flip) ^ pos.side_to_move().idx();

    // For pawns, TB files store 4 separate tables according if leading pawn
    // is on file a, b, c or d after reordering. The leading pawn is the one
    // with maximum MapPawns[] value, that is the one most toward the edges
    // and with lowest rank.
    if entry.has_pawns {
        // In all the 4 tables, pawns are at the beginning of the piece
        // sequence and their color is the reference one. So we just pick the
        // first one.
        let pc = Piece(table.items[0][0].pieces[0].0 ^ flip_color);

        debug_assert!(pc.type_of() == PAWN);

        used = pos.pieces_cpt(pc.color(), PAWN);
        for s in used {
            squares[size] = Square(s.0 ^ flip_squares);
            size += 1;
        }

        lead_pawns_cnt = size;

        let lead = (1..lead_pawns_cnt).fold(0, |lead, i| {
            if MAPS.pawns[squares[lead].idx()] < MAPS.pawns[squares[i].idx()] {
                i
            } else {
                lead
            }
        });
        squares.swap(0, lead);

        tb_file = edge_distance(squares[0].file()) as usize;
    }

    let d = table.get(sides, entry.has_pawns, stm, tb_file);

    // DTZ tables are one-sided, i.e. they store positions only for white to
    // move or only for black to move, so check for side to move to be stm,
    // early exit otherwise.
    if T == DTZ
        && usize::from(d.flags & STM) != stm
        && !(entry.key == entry.key2 && !entry.has_pawns)
    {
        *result = ProbeState::ChangeStm;
        return 0;
    }

    // Collect the remaining pieces directly in `d.pieces` order, avoiding
    // a separate pieces[] buffer and O(n^2) swap reordering.
    for &stored_pc in &d.pieces[lead_pawns_cnt..entry.piece_count] {
        let pc = Piece(stored_pc.0 ^ flip_color);
        let bb = pos.pieces_cpt(pc.color(), pc.type_of()) & !used;
        let s = bb.lsb();
        squares[size] = Square(s.0 ^ flip_squares);
        size += 1;
        used ^= s;
    }

    debug_assert!(size >= 2);

    // Now we map again the squares so that the square of the lead piece is
    // in the triangle A1-D1-D4.
    if squares[0].file() > FILE_D {
        for s in &mut squares[..size] {
            *s = s.flip_file();
        }
    }

    let mut idx: u64;

    if entry.has_pawns {
        // Encode leading pawns starting with the one with minimum MapPawns[]
        // and proceeding in ascending order.
        idx = MAPS.lead_pawn_idx[lead_pawns_cnt][squares[0].idx()] as u64;

        squares[1..lead_pawns_cnt].sort_by_key(|s| MAPS.pawns[s.idx()]);

        for (i, s) in squares.iter().enumerate().take(lead_pawns_cnt).skip(1) {
            idx += MAPS.binomial[i][MAPS.pawns[s.idx()] as usize] as u64;
        }
    } else {
        // In positions without pawns, we further flip the squares to ensure
        // leading piece is below RANK_5.
        if squares[0].rank() > RANK_4 {
            for s in &mut squares[..size] {
                *s = s.flip_rank();
            }
        }

        // Look for the first piece of the leading group not on the A1-D4
        // diagonal and ensure it is mapped below the diagonal.
        for i in 0..d.group_len[0] {
            if off_a1h8(squares[i].idx()) == 0 {
                continue;
            }

            if off_a1h8(squares[i].idx()) > 0 {
                // A1-H8 diagonal flip: SQ_A3 -> SQ_C1
                for s in &mut squares[i..size] {
                    *s = Square(((s.0 >> 3) | (s.0 << 3)) & 63);
                }
            }
            break;
        }

        let s0 = squares[0].idx();
        let s1 = squares[1].idx();
        let rank = |s: usize| (s >> 3) as i32;
        let off = |s: usize| off_a1h8(s) != 0;

        // Encode the leading group.
        //
        // Suppose we have KRvK. Let's say the pieces are on square numbers
        // wK, wR and bK (each 0...63). The simplest way to map this position
        // to an index is like this:
        //
        //   index = wK * 64 * 64 + wR * 64 + bK;
        //
        // But this way the TB is going to have 64*64*64 = 262144 positions,
        // with lots of positions being equivalent (because they are mirrors
        // of each other) and lots of positions being invalid (two pieces on
        // one square, adjacent kings, etc.). Usually the first step is to take
        // the wK and bK together. There are just 462 ways legal and
        // not-mirrored ways to place the wK and bK on the board. Once we have
        // placed the wK and bK, there are 62 squares left for the wR Mapping
        // its square from 0..63 to available squares 0..61 can be done like:
        //
        //   wR -= (wR > wK) + (wR > bK);
        //
        // In words: if wR "comes later" than wK, we deduct 1, and the same if
        // wR "comes later" than bK. In case of two same pieces like KRRvK we
        // want to place the two Rs "together". If we have 62 squares left, we
        // can place two Rs "together" in 62 * 61 / 2 ways (we divide by 2
        // because rooks can be swapped and still get the same position.)
        //
        // In case we have at least 3 unique pieces (including kings) we
        // encode them together.
        let leading: u64 = if entry.unique_pieces >= 3 {
            let s2 = squares[2].idx();
            let adjust1 = i32::from(s1 > s0);
            let adjust2 = i32::from(s2 > s0) + i32::from(s2 > s1);
            let (s1i, s2i) = (s1 as i32, s2 as i32);

            (if off(s0) {
                // First piece is below a1-h8 diagonal. MapA1D1D4[] maps the
                // b1-d1-d3 triangle to 0...5. There are 63 squares for second
                // piece and 62 (mapped to 0...61) for the third.
                (MAPS.a1d1d4[s0] * 63 + (s1i - adjust1)) * 62 + s2i - adjust2
            } else if off(s1) {
                // First piece is on a1-h8 diagonal, second below: map this
                // occurrence to 6 to differentiate from the above case,
                // rank_of() maps a1-d4 diagonal to 0...3 and finally
                // MapB1H1H7[] maps the b1-h1-h7 triangle to 0..27.
                (6 * 63 + rank(s0) * 28 + MAPS.b1h1h7[s1]) * 62 + s2i - adjust2
            } else if off(s2) {
                // First two pieces are on a1-h8 diagonal, third below
                6 * 63 * 62
                    + 4 * 28 * 62
                    + rank(s0) * 7 * 28
                    + (rank(s1) - adjust1) * 28
                    + MAPS.b1h1h7[s2]
            } else {
                // All 3 pieces on the diagonal a1-h8
                6 * 63 * 62
                    + 4 * 28 * 62
                    + 4 * 7 * 28
                    + rank(s0) * 7 * 6
                    + (rank(s1) - adjust1) * 6
                    + (rank(s2) - adjust2)
            }) as u64
        } else if entry.unique_pieces == 2 {
            // Two unique pieces (e.g., kings in KRRvKBB, or two unique pieces
            // in Antichess): map them as a pair.
            kings_index(s0, s1, V::SYZYGY.connected_kings) as u64
        } else if entry.min_like_man == 2 {
            // Antichess: pair of identical pieces (PP_IDX + TEST45).
            if TRIANGLE[squares[0].idx()] > TRIANGLE[squares[1].idx()] {
                squares.swap(0, 1);
            }
            if squares[0].file() > FILE_D {
                for s in &mut squares[..size] {
                    *s = s.flip_file();
                }
            }
            if squares[0].rank() > RANK_4 {
                for s in &mut squares[..size] {
                    *s = s.flip_rank();
                }
            }
            if off_a1h8(squares[0].idx()) > 0
                || (off_a1h8(squares[0].idx()) == 0 && off_a1h8(squares[1].idx()) > 0)
            {
                for s in &mut squares[..size] {
                    *s = Square(((s.0 >> 3) | (s.0 << 3)) & 63);
                }
            }
            if ((TEST45 >> squares[1].idx()) & 1) != 0
                && TRIANGLE[squares[0].idx()] == TRIANGLE[squares[1].idx()]
            {
                squares.swap(0, 1);
                for s in &mut squares[..size] {
                    let f = s.0 ^ 56;
                    *s = Square(((f >> 3) | (f << 3)) & 63);
                }
            }
            PP_IDX[TRIANGLE[squares[0].idx()]][squares[1].idx()]
        } else {
            // Antichess: three or more identical pieces in the leading group.
            let lead = d.group_len[0];
            for i in 1..lead {
                if TRIANGLE[squares[0].idx()] > TRIANGLE[squares[i].idx()] {
                    squares.swap(0, i);
                }
            }
            if squares[0].file() > FILE_D {
                for s in &mut squares[..size] {
                    *s = s.flip_file();
                }
            }
            if squares[0].rank() > RANK_4 {
                for s in &mut squares[..size] {
                    *s = s.flip_rank();
                }
            }
            if off_a1h8(squares[0].idx()) > 0 {
                for s in &mut squares[..size] {
                    *s = Square(((s.0 >> 3) | (s.0 << 3)) & 63);
                }
            }
            for i in 1..lead {
                for j in (i + 1)..lead {
                    if MULT_TWIST[squares[i].idx()] > MULT_TWIST[squares[j].idx()] {
                        squares.swap(i, j);
                    }
                }
            }
            let mut m_idx = MAPS.mult_idx[lead - 1][TRIANGLE[squares[0].idx()]];
            for (i, s) in squares.iter().enumerate().take(lead).skip(1) {
                m_idx += MAPS.binomial[i][MULT_TWIST[s.idx()]] as u64;
            }
            m_idx
        };

        idx = leading;
    }

    idx = idx.wrapping_mul(d.group_idx[0]);
    let mut group_start = d.group_len[0];

    // Encode remaining pawns and then pieces according to square, in
    // ascending order
    let mut remaining_pawns = entry.has_pawns && entry.pawn_count[1] != 0;
    let mut next = 1;

    while d.group_len[next] != 0 {
        let group_len = d.group_len[next];
        squares[group_start..group_start + group_len].sort_unstable();
        let mut n: u64 = 0;

        // Map down a square if "comes later" than a square in the previous
        // groups (similar to what was done earlier for leading group pieces).
        for i in 0..group_len {
            let s = squares[group_start + i];
            let adjust = squares[..group_start]
                .iter()
                .filter(|&&prev| s > prev)
                .count();
            n += MAPS.binomial[i + 1][s.idx() - adjust - 8 * usize::from(remaining_pawns)] as u64;
        }

        remaining_pawns = false;
        idx = idx.wrapping_add(n.wrapping_mul(d.group_idx[next]));
        group_start += group_len;
        next += 1;
    }

    // Now that we have the index, decompress the pair and get the score
    map_score::<T>(
        table,
        d,
        decompress_pairs(d, table.mapping.bytes(), idx),
        wdl,
    )
}

// In Recursive Pairing each symbol represents a pair of children symbols. So
// read d->btree[] symbols data and expand each one in his left and right child
// symbol until reaching the leaves that represent the symbol value.
const WHITE_COLOUR: u8 = 0;
const GREY_COLOUR: u8 = 1;
const BLACK_COLOUR: u8 = 2;

fn set_symlen(d: &mut PairsData, s: usize, colour: &mut [u8], cyclic: &mut bool) -> u8 {
    colour[s] = GREY_COLOUR;
    let sr = d.right(s);

    if sr == 0xFFF {
        colour[s] = BLACK_COLOUR;
        return 0;
    }

    let sl = d.left(s);

    if colour[sl] == GREY_COLOUR || colour[sr] == GREY_COLOUR {
        *cyclic = true;
        colour[s] = BLACK_COLOUR;
        return 0;
    }

    for child in [sl, sr] {
        if colour[child] == WHITE_COLOUR {
            let len = set_symlen(d, child, colour, cyclic);
            if let Some(l) = d.symlen.get_mut(child) {
                *l = len;
            }
        }
    }

    colour[s] = BLACK_COLOUR;
    (d.symlen(sl) + d.symlen(sr) + 1) as u8
}

fn set_sizes(
    d: &mut PairsData,
    bytes: &[u8],
    mut data: usize,
    end: usize,
    is_dtz: bool,
    captures_compulsory: bool,
) -> Option<usize> {
    if !fits(data, 1, 1, end) {
        return None;
    }

    d.flags = bytes[data];
    data += 1;

    if d.flags & SINGLE_VALUE != 0 {
        d.blocks_num = 0;
        d.block_length_size = 0;
        d.span = 0;
        d.sparse_index_size = 0;

        if !fits(data, 1, 1, end) {
            return None;
        }

        // Here we store the single value; Antichess single-value DTZ tables
        // represent an offset of 1 (before map_score's +1), not bytes[data].
        d.min_sym_len = if is_dtz {
            u8::from(captures_compulsory)
        } else {
            bytes[data]
        };
        data += 1;
        return Some(data);
    }

    // groupLen[] is a zero-terminated list of group lengths, the last
    // groupIdx[] element stores the biggest index that is the tb size.
    let last = d.group_len[..TBPIECES]
        .iter()
        .position(|&l| l == 0)
        .unwrap_or(TBPIECES);
    let tb_size = d.group_idx[last];

    if !fits(data, 9, 1, end) {
        return None;
    }

    if bytes[data] >= 64 || bytes[data + 1] >= 64 {
        return None;
    }

    d.block_shift = bytes[data];
    d.span_shift = bytes[data + 1];
    d.sizeof_block = 1 << d.block_shift;
    d.span = 1 << d.span_shift;
    data += 2;
    // Round up
    d.sparse_index_size = (tb_size.wrapping_add(d.span as u64 - 1) >> d.span_shift) as usize;
    let padding = bytes[data];
    data += 1;
    d.blocks_num = u32_le(bytes, data);
    data += 4;
    // Padded to ensure SparseIndex[] does not point out of range.
    d.block_length_size = d.blocks_num.wrapping_add(u32::from(padding));
    d.max_sym_len = bytes[data];
    d.min_sym_len = bytes[data + 1];
    data += 2;

    if d.min_sym_len == 0 || d.min_sym_len > d.max_sym_len || d.max_sym_len >= 64 {
        return None;
    }

    // Values are stored in blocks: a table without any is corrupt, and
    // Stockfish would read before its block lengths.
    if d.block_length_size == 0 {
        return None;
    }

    let base64_size = usize::from(d.max_sym_len - d.min_sym_len) + 1;
    d.base64 = vec![0; base64_size];

    if !fits(data, base64_size as u64, 2, end) {
        return None;
    }

    d.lowest_sym = (0..base64_size)
        .map(|i| u16_le(bytes, data + 2 * i))
        .collect();

    // See https://en.wikipedia.org/wiki/Huffman_coding
    // The canonical code is ordered such that longer symbols (in terms of the
    // number of bits of their Huffman code) have a lower numeric value, so
    // that d->lowestSym[i] >= d->lowestSym[i+1] (when read as LittleEndian).
    // Starting from this we compute a base64[] table indexed by symbol length
    // and containing 64 bit values so that d->base64[i] >= d->base64[i+1].
    for i in (0..base64_size - 1).rev() {
        d.base64[i] = d.base64[i + 1]
            .wrapping_add(u64::from(d.lowest_sym[i]))
            .wrapping_sub(u64::from(d.lowest_sym[i + 1]))
            / 2;

        if d.base64[i].wrapping_mul(2) < d.base64[i + 1] {
            return None;
        }
    }

    // Now left-shift by an amount so that d->base64[i] gets shifted 1 bit
    // more than d->base64[i+1] and given the above assert condition, we
    // ensure that d->base64[i] >= d->base64[i+1]. Moreover for any symbol s64
    // of length i and right-padded to 64 bits holds d->base64[i-1] >= s64 >=
    // d->base64[i].
    for (i, base) in d.base64.iter_mut().enumerate() {
        // Right-padding to 64 bits
        *base <<= 64 - i - usize::from(d.min_sym_len);
    }

    data += base64_size * 2;

    if !fits(data, 2, 1, end) {
        return None;
    }

    let symlen_size = usize::from(u16_le(bytes, data));
    data += 2;

    // Symbols are 12 bits long: more of them make a corrupt table.
    if symlen_size > SYM_COUNT || !fits(data, symlen_size as u64, 3, end) {
        return None;
    }

    d.btree = bytes[data..data + 3 * symlen_size]
        .as_chunks::<3>()
        .0
        .iter()
        .map(|lr| {
            [
                (u16::from(lr[1] & 0xF) << 8) | u16::from(lr[0]),
                (u16::from(lr[2]) << 4) | u16::from(lr[1] >> 4),
            ]
        })
        .collect();

    // The compression scheme used is "Recursive Pairing", that replaces the
    // most frequent adjacent pair of symbols in the source message by a new
    // symbol, reevaluating the frequencies of all of the symbol pairs with
    // respect to the extended alphabet, and then repeating the process.
    // See https://web.archive.org/web/20201106232444/http://www.larsson.dogma.net/dcc99.pdf
    d.symlen = vec![0; symlen_size];
    let mut colour = vec![WHITE_COLOUR; SYM_COUNT];
    let mut cyclic = false;

    for sym in 0..symlen_size {
        if colour[sym] == WHITE_COLOUR {
            d.symlen[sym] = set_symlen(d, sym, &mut colour, &mut cyclic);
        }
    }

    if cyclic {
        return None;
    }

    Some(data + symlen_size * 3 + (symlen_size & 1))
}

fn set_dtz_map(
    e: &TbTable,
    table: &mut MappedTable,
    mut data: usize,
    max_file: usize,
    end: usize,
) -> Option<usize> {
    table.map = data;
    let bytes = table.mapping.bytes();

    for f in 0..=max_file {
        let d = &table.items[0][if e.has_pawns { f } else { 0 }];
        let flags = d.flags;
        let mut map_idx = d.map_idx;

        if flags & MAPPED != 0 {
            if flags & WIDE != 0 {
                // Word alignment, we may have a mixed table
                data += data & 1;
                for idx in &mut map_idx {
                    // Sequence like 3,x,x,x,1,x,0,2,x,x
                    if !fits(data, 2, 1, end) {
                        return None;
                    }

                    *idx = ((data - table.map) / 2 + 1) as u16;

                    let step = 2 * u64::from(u16_le(bytes, data)) + 2;
                    if !fits(data, step, 1, end) {
                        return None;
                    }

                    data += step as usize;
                }
            } else {
                for idx in &mut map_idx {
                    if !fits(data, 1, 1, end) {
                        return None;
                    }

                    *idx = (data - table.map + 1) as u16;

                    let step = u64::from(bytes[data]) + 1;
                    if !fits(data, step, 1, end) {
                        return None;
                    }

                    data += step as usize;
                }
            }
        }

        table.items[0][if e.has_pawns { f } else { 0 }].map_idx = map_idx;
    }

    // Word alignment
    Some(data + (data & 1))
}

// Group together pieces that will be encoded together. The general rule is
// that a group contains pieces of the same type and color. The exception is
// the leading group that, in case of positions without pawns, can be formed by
// 3 different pieces (default) or by the king pair when there is not a unique
// piece apart from the kings. When there are pawns, pawns are always first in
// pieces[].
//
// As example KRKN -> KRK + N, KNNK -> KK + NN, KPPKP -> P + PP + K + K
//
// The actual grouping depends on the TB generator and can be inferred from
// the sequence of pieces in piece[] array. Groups that no table has make a
// corrupt table.
fn set_groups(
    e: &TbTable,
    d: &mut PairsData,
    order: [usize; 2],
    f: usize,
    connected_kings: bool,
) -> Option<()> {
    let mut n = 0;
    let mut first_len: i32 = if e.has_pawns {
        0
    } else if e.unique_pieces >= 3 {
        3
    } else if e.unique_pieces == 2 {
        2
    } else {
        i32::from(e.min_like_man)
    };
    if first_len as usize > e.piece_count {
        return None;
    }
    d.group_len[n] = 1;

    // Number of pieces per group is stored in groupLen[], for instance in
    // KRKN the encoder will default on '111', so groupLen[] will be (3, 1).
    for i in 1..e.piece_count {
        first_len -= 1;
        if first_len > 0 || d.pieces[i] == d.pieces[i - 1] {
            d.group_len[n] += 1;
        } else {
            n += 1;
            d.group_len[n] = 1;
        }
    }

    n += 1;
    d.group_len[n] = 0; // Zero-terminated

    if d.group_len[..n]
        .iter()
        .any(|&len| len >= MAPS.binomial.len())
    {
        return None;
    }

    // The sequence in pieces[] defines the groups, but not the order in which
    // they are encoded. If the pieces in a group g can be combined on the
    // board in N(g) different ways, then the position encoding will be of the
    // form:
    //
    //           g1 * N(g2) * N(g3) + g2 * N(g3) + g3
    //
    // This ensures unique encoding for the whole position. The order of the
    // groups is a per-table parameter and could not follow the canonical
    // leading pawns/pieces -> remaining pawns -> remaining pieces. In
    // particular the first group is at order[0] position and the remaining
    // pawns, when present, are at order[1] position.
    let pp = e.has_pawns && e.pawn_count[1] != 0; // Pawns on both sides
    let mut next = if pp { 2 } else { 1 };
    let mut free_squares =
        64usize.checked_sub(d.group_len[0] + if pp { d.group_len[1] } else { 0 })?;
    let mut idx: u64 = 1;

    let mut k = 0;
    while next < n || k == order[0] || k == order[1] {
        if k == order[0] {
            // Leading pawns or pieces
            d.group_idx[0] = idx;
            idx = idx.wrapping_mul(if e.has_pawns {
                *MAPS.lead_pawns_size.get(d.group_len[0])?.get(f)? as u64
            } else if e.unique_pieces >= 3 {
                31332
            } else if e.unique_pieces == 2 {
                if connected_kings { 518 } else { 462 }
            } else if e.min_like_man == 2 {
                278
            } else {
                *MAPS
                    .mult_factor
                    .get(usize::from(e.min_like_man).checked_sub(1)?)?
            });
        } else if k == order[1] {
            // Remaining pawns
            d.group_idx[1] = idx;
            idx = idx.wrapping_mul(
                MAPS.binomial[d.group_len[1]][48usize.checked_sub(d.group_len[0])?] as u64,
            );
        } else {
            // Remaining pieces
            if next > TBPIECES {
                return None;
            }
            d.group_idx[next] = idx;
            idx = idx.wrapping_mul(MAPS.binomial[d.group_len[next]][free_squares] as u64);
            free_squares = free_squares.checked_sub(d.group_len[next])?;
            next += 1;
        }
        k += 1;
    }

    d.group_idx[n] = idx;
    Some(())
}

// Populate entry's PairsData records with data from the just memory-mapped
// file. Called at first access.
fn set<const T: usize>(
    e: &TbTable,
    table: &mut MappedTable,
    connected_kings: bool,
    captures_compulsory: bool,
) -> Option<()> {
    const SPLIT: u8 = 1;
    const HAS_PAWNS: u8 = 2;

    // Skip the magic
    let mut data = 4;
    let end = table.mapping.len;
    let sides = if T == WDL && e.key != e.key2 { 2 } else { 1 };
    let max_file = if e.has_pawns {
        FILE_D as usize
    } else {
        FILE_A as usize
    };

    {
        let bytes = table.mapping.bytes();
        if !fits(data, 1, 1, end) {
            return None;
        }

        if e.has_pawns != (bytes[data] & HAS_PAWNS != 0)
            || (e.key != e.key2) != (bytes[data] & SPLIT != 0)
        {
            return None;
        }
    }

    data += 1; // First byte stores flags

    let pp = e.has_pawns && e.pawn_count[1] != 0; // Pawns on both sides

    debug_assert!(!pp || e.pawn_count[0] != 0);

    for f in 0..=max_file {
        for i in 0..sides {
            *table.get_mut(sides, e.has_pawns, i, f) = PairsData::default();
        }

        let bytes = table.mapping.bytes();
        if !fits(data, 1 + u64::from(pp) + e.piece_count as u64, 1, end) {
            return None;
        }

        let order = [
            [
                usize::from(bytes[data] & 0xF),
                if pp {
                    usize::from(bytes[data + 1] & 0xF)
                } else {
                    0xF
                },
            ],
            [
                usize::from(bytes[data] >> 4),
                if pp {
                    usize::from(bytes[data + 1] >> 4)
                } else {
                    0xF
                },
            ],
        ];
        data += 1 + usize::from(pp);

        let mut pieces = [[NO_PIECE; TBPIECES]; 2];
        for k in 0..e.piece_count {
            for (i, side_pieces) in pieces.iter_mut().enumerate().take(sides) {
                side_pieces[k] = Piece(if i != 0 {
                    bytes[data] >> 4
                } else {
                    bytes[data] & 0xF
                });
            }
            data += 1;
        }

        for (i, side_pieces) in pieces.iter().enumerate().take(sides) {
            let d = table.get_mut(sides, e.has_pawns, i, f);
            d.pieces = *side_pieces;
            set_groups(e, d, order[i], f, connected_kings)?;
        }
    }

    // Derive the unflipped material key directly from the file header's piece
    // list so tables whose filename order differs from the stored side (such
    // as Antichess BvP.gtbw) always flip consistently.
    let mut header_counts = [0i32; PIECE_NB];
    for &pc in &table.items[0][0].pieces[..e.piece_count] {
        if pc.idx() >= PIECE_NB {
            return None;
        }
        header_counts[pc.idx()] += 1;
    }
    table.file_key = material_key_of(&header_counts);
    if table.file_key != e.key && table.file_key != e.key2 {
        return None;
    }

    data += data & 1; // Word alignment

    for f in 0..=max_file {
        for i in 0..sides {
            let mut d = std::mem::take(table.get_mut(sides, e.has_pawns, i, f));
            let next = set_sizes(
                &mut d,
                table.mapping.bytes(),
                data,
                end,
                T == DTZ,
                captures_compulsory,
            );
            *table.get_mut(sides, e.has_pawns, i, f) = d;
            data = next?;
        }
    }

    if T == DTZ {
        data = set_dtz_map(e, table, data, max_file, end)?;
    }

    for f in 0..=max_file {
        for i in 0..sides {
            let d = table.get_mut(sides, e.has_pawns, i, f);
            d.sparse_index = data;

            if d.sparse_index_size > 0 && !fits(data, d.sparse_index_size as u64, 6, end) {
                return None;
            }

            data += d.sparse_index_size * 6;
        }
    }

    for f in 0..=max_file {
        for i in 0..sides {
            let d = table.get_mut(sides, e.has_pawns, i, f);
            d.block_length = data;

            if d.block_length_size > 0 && !fits(data, u64::from(d.block_length_size), 2, end) {
                return None;
            }

            data += d.block_length_size as usize * 2;
        }
    }

    for f in 0..=max_file {
        for i in 0..sides {
            data = (data + 0x3F) & !0x3F; // 64 byte alignment
            let d = table.get_mut(sides, e.has_pawns, i, f);
            d.data = data;

            if d.blocks_num > 0 && !fits(data, u64::from(d.blocks_num), d.sizeof_block as u64, end)
            {
                return None;
            }

            data += d.blocks_num as usize * d.sizeof_block;
            d.data_end = data;
        }
    }

    Some(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[test]
    fn material_buckets_use_both_parities_and_wrap() {
        let mut tables = Tables::<Chess> {
            hash_table: vec![None; 8],
            hash_mask: 7,
            ..Default::default()
        };
        // Two keys start in the last bucket. The second displaces the
        // key at zero and must still be found after wrapping.
        for (i, key) in [14, 0, 30, 2].into_iter().enumerate() {
            tables.tables.push(TbTable::new("KRvK", [None, None]));
            tables.insert(key, i as u32);
        }
        assert_eq!(tables.hash_table[7], Some((14, 0)));
        assert_eq!(tables.hash_table[0], Some((30, 2)));
        for (i, key) in [14, 0, 30, 2].into_iter().enumerate() {
            assert!(std::ptr::eq(tables.get(key).unwrap(), &tables.tables[i]));
        }
        assert!(tables.get(46).is_none());
    }

    /// Two kings' squares as a probe mirrors them: the first into the
    /// a1-d1-d4 triangle and, when it is on the a1-h8 diagonal, the second
    /// not above it.
    fn mirrored(mut s0: usize, mut s1: usize) -> (usize, usize) {
        if s0 & 7 > 3 {
            (s0, s1) = (s0 ^ 7, s1 ^ 7);
        }
        if s0 >> 3 > 3 {
            (s0, s1) = (s0 ^ 56, s1 ^ 56);
        }
        let flip = |s: usize| ((s >> 3) | (s << 3)) & 63;
        if off_a1h8(s0) > 0 {
            (flip(s0), flip(s1))
        } else if off_a1h8(s0) == 0 && off_a1h8(s1) > 0 {
            (s0, flip(s1))
        } else {
            (s0, s1)
        }
    }

    /// Every placement of the kings, next to each other only when they may
    /// be, takes one of the indices, which only its mirror images share.
    #[test]
    fn kings_take_each_index_once() {
        for (connected_kings, pairs) in [(false, 462), (true, 518)] {
            let mut placements = HashMap::new();
            for k0 in 0..SQUARE_NB {
                for k1 in 0..SQUARE_NB {
                    let near = (k0 & 7).abs_diff(k1 & 7) <= 1 && (k0 >> 3).abs_diff(k1 >> 3) <= 1;
                    if k0 == k1 || (near && !connected_kings) {
                        continue;
                    }
                    let (s0, s1) = mirrored(k0, k1);
                    let index = kings_index(s0, s1, connected_kings);
                    assert!((0..pairs).contains(&index), "{k0} {k1}: {index}");
                    assert_eq!(*placements.entry(index).or_insert((s0, s1)), (s0, s1));
                }
            }
            assert_eq!(placements.len(), pairs as usize);
        }
    }

    #[test]
    fn parse_scanned_filename_accepts_antichess_and_rejects_invalid() {
        let (code, pieces, is_dtz, magic) =
            parse_scanned_filename(&ANTICHESS, "BBvB.stbw").expect("valid pawnless wdl");
        assert_eq!(
            (code.as_str(), pieces, is_dtz, magic),
            ("BBvB", 3, false, [0x7B, 0xF6, 0x93, 0x15])
        );

        let (code, pieces, is_dtz, magic) =
            parse_scanned_filename(&ANTICHESS, "BPvBP.gtbz").expect("valid pawned dtz");
        assert_eq!(
            (code.as_str(), pieces, is_dtz, magic),
            ("BPvBP", 4, true, [0xD6, 0xF5, 0x1B, 0x50])
        );

        assert!(parse_scanned_filename(&ANTICHESS, "BPvB.stbw").is_none());
        assert!(parse_scanned_filename(&ANTICHESS, "KvK.rtbw").is_none());
        assert!(parse_scanned_filename(&ANTICHESS, "BBBBvBBB.stbw").is_none());
    }

    #[test]
    fn antichess_opens_sixteen_byte_single_value_tables_and_probes_kvk() {
        let dir = crate::misc::test_directory("anti-tb-test");

        // Synthetic 16-byte single-value KvK.stbw (symmetric, pawnless, WDL=Win -> byte 4)
        // and KvK.stbz (SINGLE_VALUE | WIN_PLIES -> offset 1 -> map_score +1 = 2 plies).
        let mut wdl = [0u8; 16];
        wdl[..4].copy_from_slice(&[0x7B, 0xF6, 0x93, 0x15]);
        wdl[4] = 0; // symmetric, pawnless
        wdl[5] = 0; // order[0] = 0
        wdl[6] = make_piece(WHITE, KING).0;
        wdl[7] = make_piece(BLACK, KING).0;
        wdl[8] = SINGLE_VALUE;
        wdl[9] = 4; // WDL_WIN (+2)
        std::fs::write(dir.join("KvK.stbw"), wdl).unwrap();

        let mut dtz = [0u8; 16];
        dtz[..4].copy_from_slice(&[0xE4, 0xCF, 0xE7, 0x23]);
        dtz[4] = 0;
        dtz[5] = 0;
        dtz[6] = make_piece(WHITE, KING).0;
        dtz[7] = make_piece(BLACK, KING).0;
        dtz[8] = SINGLE_VALUE | WIN_PLIES;
        dtz[9] = 0; // ignored by Antichess SINGLE_VALUE DTZ (offset is 1)
        std::fs::write(dir.join("KvK.stbz"), dtz).unwrap();

        let tables = Tables::<Antichess>::new(dir.to_str().unwrap());
        assert_eq!(tables.max_cardinality(), 2);
        assert_eq!(
            tables.info().as_deref(),
            Some("Found 1 WDL and 1 DTZ tablebase files (up to 2-man).")
        );

        // Quiet KvK with distant kings (no immediate threat move): must read
        // KvK.stbw / KvK.stbz rather than returning Chess's hardcoded KvK draw.
        let mut pos =
            Position::<Antichess>::from_fen("7k/8/8/8/8/8/8/K7 w - - 0 1", false).unwrap();
        let mut state = ProbeState::Ok;
        assert_eq!(tables.probe_wdl(&mut pos, true, &mut state), WDL_WIN);
        assert_eq!(state, ProbeState::Ok);
        assert_eq!(tables.probe_dtz(&mut pos, &mut state), 2);
        assert_eq!(state, ProbeState::Ok);

        drop(tables);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn synth_antichess_pawnful_wdl(pieces: &[u8], pp: bool, values: [u8; 2]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&ANTICHESS.magics[WDL]);
        buf.push(3); // split | has_pawns
        for _file in 0..4 {
            buf.push(0x00);
            if pp {
                buf.push(0x11);
            }
            for &p in pieces {
                buf.push(p | (p << 4));
            }
        }
        if buf.len() & 1 != 0 {
            buf.push(0);
        }
        for _file in 0..4 {
            for &value in &values {
                buf.push(SINGLE_VALUE);
                buf.push(value);
            }
        }
        let aligned = ((buf.len().saturating_sub(1)) / 64 + 1) * 64 + 16;
        buf.resize(aligned, 0);
        buf
    }

    fn synth_antichess_pawnful_dtz(pieces: &[u8], pp: bool, flags: u8) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&ANTICHESS.magics[DTZ]);
        buf.push(3); // split | has_pawns
        for _file in 0..4 {
            buf.push(0x00);
            if pp {
                buf.push(0x11);
            }
            buf.extend_from_slice(pieces);
        }
        if buf.len() & 1 != 0 {
            buf.push(0);
        }
        for _file in 0..4 {
            buf.push(flags);
            buf.push(0);
        }
        let aligned = ((buf.len().saturating_sub(1)) / 64 + 1) * 64 + 16;
        buf.resize(aligned, 0);
        buf
    }

    fn synth_antichess_mapped_loss_one_dtz(pieces: &[u8], pp: bool) -> Vec<u8> {
        // Minimal valid non-SINGLE_VALUE `.gtbz` whose file 1 stores `MAPPED`
        // with `loss_map = [1]` (res=1 -> 2 plies -> raw DTZ 3).
        let mut buf = Vec::new();
        buf.extend_from_slice(&ANTICHESS.magics[DTZ]);
        buf.push(3); // split | has_pawns
        for _file in 0..4 {
            buf.push(0x00);
            if pp {
                buf.push(0x11);
            }
            buf.extend_from_slice(pieces);
        }
        if buf.len() & 1 != 0 {
            buf.push(0);
        }
        // File 0: SINGLE_VALUE
        buf.extend_from_slice(&[SINGLE_VALUE, 0]);
        // File 1: non-SINGLE_VALUE, MAPPED (0x02), 1-symbol leaf outputting 0
        buf.push(MAPPED); // flags: MAPPED, STM=0, LOSS_PLIES=0
        buf.push(6); // block_shift = 6 (64 B block)
        buf.push(24); // span_shift = 24 (span = 16M > tb_size -> sparse_index_size = 1)
        buf.push(0); // padding
        buf.extend_from_slice(&1u32.to_le_bytes()); // blocks_num = 1
        buf.push(1); // max_sym_len = 1
        buf.push(1); // min_sym_len = 1
        buf.extend_from_slice(&0u16.to_le_bytes()); // lowest_sym[0] = 0
        buf.extend_from_slice(&1u16.to_le_bytes()); // sym_count = 1
        buf.extend_from_slice(&[0x00, 0xF0, 0xFF, 0x00]); // btree[0] = [0, 0xFFF] + odd pad
        // Files 2..=3: SINGLE_VALUE
        buf.extend_from_slice(&[SINGLE_VALUE, 0, SINGLE_VALUE, 0]);
        // dtz_map for file 1: Win=[0], Loss=[1], CursedWin=[0], BlessedLoss=[0]
        buf.extend_from_slice(&[1, 0, 1, 1, 1, 0, 1, 0]);
        if buf.len() & 1 != 0 {
            buf.push(0);
        }
        // sparse_index (1 entry * 6 B) + block_lengths (1 entry * 2 B)
        buf.extend_from_slice(&[0u8; 6]);
        buf.extend_from_slice(&0xFFFFu16.to_le_bytes());
        let data_start = (buf.len() + 0x3F) & !0x3F;
        buf.resize(data_start + 64 + 16, 0);
        buf
    }

    #[test]
    fn antichess_dtz_handles_stalemates_pawn_pushes_and_single_value_tables() {
        let dir = crate::misc::test_directory("anti-dtz-fix");

        // 1a. SINGLE_VALUE RBPPvP (1-ply stalemate loss -> -1, not -3)
        let rbpp = [0x09, 0x01, 0x01, 0x03, 0x04]; // bP, wP, wP, wB, wR
        std::fs::write(
            dir.join("RBPPvP.gtbw"),
            synth_antichess_pawnful_wdl(&rbpp, true, [0, 4]),
        )
        .unwrap();
        std::fs::write(
            dir.join("RBPPvP.gtbz"),
            synth_antichess_pawnful_dtz(&rbpp, true, SINGLE_VALUE),
        )
        .unwrap();

        // 1b. SINGLE_VALUE KvP (opponent only has pawns -> +2, not +3)
        let kvp = [0x09, 0x06]; // bP, wK
        std::fs::write(
            dir.join("KvP.gtbw"),
            synth_antichess_pawnful_wdl(&kvp, false, [4, 0]),
        )
        .unwrap();
        std::fs::write(
            dir.join("KvP.gtbz"),
            synth_antichess_pawnful_dtz(&kvp, false, SINGLE_VALUE),
        )
        .unwrap();

        // 1c. SINGLE_VALUE pawnless RRvN (opponent has non-pawn N -> keeps +3 for 3..=4 plies)
        let mut rrvn_w = [0u8; 16];
        rrvn_w[..4].copy_from_slice(&[0x7B, 0xF6, 0x93, 0x15]);
        rrvn_w[4] = 1; // split, pawnless
        rrvn_w[5] = 0x00;
        rrvn_w[6] = 0x44; // wR
        rrvn_w[7] = 0x44; // wR
        rrvn_w[8] = 0xAA; // bN
        rrvn_w[9] = 0; // odd align
        rrvn_w[10..14].copy_from_slice(&[SINGLE_VALUE, 4, SINGLE_VALUE, 0]);
        let mut rrvn_w_full = rrvn_w.to_vec();
        rrvn_w_full.resize(80, 0);
        std::fs::write(dir.join("RRvN.stbw"), rrvn_w_full).unwrap();

        let mut rrvn_z = [0u8; 80];
        rrvn_z[..4].copy_from_slice(&[0xE4, 0xCF, 0xE7, 0x23]);
        rrvn_z[4] = 1; // split, pawnless
        rrvn_z[5] = 0x00;
        rrvn_z[6] = 0x04;
        rrvn_z[7] = 0x04;
        rrvn_z[8] = 0x0A;
        rrvn_z[9] = 0; // odd align
        rrvn_z[10..12].copy_from_slice(&[SINGLE_VALUE, 0]); // STM=0, WIN_PLIES=0 -> 1 + 2*1 = 3
        std::fs::write(dir.join("RRvN.stbz"), rrvn_z).unwrap();

        // 2. Winning pawn push before Threat (BPvR + RvP)
        std::fs::write(
            dir.join("BPvR.gtbw"),
            synth_antichess_pawnful_wdl(&[0x01, 0x03, 0x0C], false, [4, 0]),
        )
        .unwrap();
        std::fs::write(
            dir.join("BPvR.gtbz"),
            synth_antichess_pawnful_dtz(&[0x01, 0x03, 0x0C], false, SINGLE_VALUE),
        )
        .unwrap();
        std::fs::write(
            dir.join("RvP.gtbw"),
            synth_antichess_pawnful_wdl(&[0x09, 0x04], false, [0, 4]),
        )
        .unwrap();

        // 3. ChangeStm Antichess stalemate child (KBPvBP with STM=1)
        let kbpbp = [0x01, 0x09, 0x06, 0x03, 0x0B];
        std::fs::write(
            dir.join("KBPvBP.gtbw"),
            synth_antichess_pawnful_wdl(&kbpbp, true, [0, 4]),
        )
        .unwrap();
        std::fs::write(
            dir.join("KBPvBP.gtbz"),
            synth_antichess_pawnful_dtz(&kbpbp, true, SINGLE_VALUE | STM),
        )
        .unwrap();

        // 4. Direct non-SINGLE_VALUE KPvBP with loss_map=[1]
        let kpbp = [0x01, 0x09, 0x06, 0x0B];
        std::fs::write(
            dir.join("KPvBP.gtbw"),
            synth_antichess_pawnful_wdl(&kpbp, true, [0, 4]),
        )
        .unwrap();
        std::fs::write(
            dir.join("KPvBP.gtbz"),
            synth_antichess_mapped_loss_one_dtz(&kpbp, true),
        )
        .unwrap();

        let tables = Tables::<Antichess>::new(dir.to_str().unwrap());
        let mut state = ProbeState::Ok;

        // 1a. RBPPvP 1-ply stalemate loss -> -1
        let mut pos =
            Position::<Antichess>::from_fen("3r4/8/p7/P7/5p2/7b/8/8 b - - 0 33", false).unwrap();
        assert_eq!(tables.probe_dtz(&mut pos, &mut state), -1);
        assert_eq!(state, ProbeState::Ok);

        // 1b. KvP opponent-only-pawns -> +2
        let mut pos =
            Position::<Antichess>::from_fen("k7/8/8/8/8/8/5P2/8 b - - 0 1", false).unwrap();
        assert_eq!(tables.probe_dtz(&mut pos, &mut state), 2);
        assert_eq!(state, ProbeState::Ok);

        // 1c. RRvN non-pawn opponent -> keeps +3 (covers true DTZ = 4)
        let mut pos =
            Position::<Antichess>::from_fen("1R6/1R6/8/8/8/7n/8/8 w - - 0 1", false).unwrap();
        assert_eq!(tables.probe_dtz(&mut pos, &mut state), 3);
        assert_eq!(state, ProbeState::Ok);

        // 2. Winning pawn push (1. c6) beats threat move (1. Bc6) -> +1
        let mut pos =
            Position::<Antichess>::from_fen("r1B5/8/8/2P5/8/8/8/8 w - - 99 1", false).unwrap();
        assert_eq!(tables.probe_dtz(&mut pos, &mut state), 1);
        assert_eq!(state, ProbeState::ZeroingBestMove);

        // 3. ChangeStm stalemate child -> -1 (and root_probe assigns dtz = -1 -> -MAX_DTZ + 1)
        let mut pos =
            Position::<Antichess>::from_fen("7k/7b/8/8/8/1p6/1P6/B7 b - - 0 1", false).unwrap();
        assert_eq!(tables.probe_dtz(&mut pos, &mut state), -1);
        assert_eq!(state, ProbeState::Ok);
        let mut root_moves: Vec<RootMove> = MoveList::new::<ALL>(&pos)
            .iter()
            .copied()
            .map(RootMove::new)
            .collect();
        assert!(tables.root_probe(&mut pos, &mut root_moves, true, true, &|| false));
        assert!(
            root_moves.iter().all(|rm| rm.tb_rank == -MAX_DTZ + 1),
            "expected dtz = -1 (-MAX_DTZ + 1) for every 1-ply stalemate loss: {:?}",
            root_moves.iter().map(|rm| rm.tb_rank).collect::<Vec<_>>()
        );

        // 4. Direct non-SINGLE_VALUE `.gtbz`: -1 for 1-ply stalemate loss, -3 when opponent moves
        let mut stale =
            Position::<Antichess>::from_fen("7k/8/8/8/8/1p6/1P6/B7 b - - 0 1", false).unwrap();
        assert_eq!(tables.probe_dtz(&mut stale, &mut state), -1);
        assert_eq!(state, ProbeState::Ok);

        let mut free =
            Position::<Antichess>::from_fen("k7/8/8/8/8/1p6/1P6/1B6 b - - 0 1", false).unwrap();
        assert_eq!(tables.probe_dtz(&mut free, &mut state), -3);
        assert_eq!(state, ProbeState::Ok);

        drop(tables);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn mapping_maps_table_file_and_releases_it_on_drop() {
        let dir = crate::misc::test_directory("tb-mmap-test");
        let path = dir.join("synthetic.atbw");

        let len = 1024 * 1024 + 16;
        let mut content = vec![0u8; len];
        content[..4].copy_from_slice(&ATOMIC.magics[WDL]);
        content[4096] = 0x5A;
        content[len - 1] = 0xA5;
        std::fs::write(&path, &content).unwrap();

        let file = open_table_file(&path).unwrap();
        let mapping = Mapping::new(file, &path, ATOMIC.magics[WDL]).unwrap();
        assert_eq!(mapping.bytes().len(), len);
        assert_eq!(&mapping.bytes()[..4], &ATOMIC.magics[WDL]);
        assert_eq!(mapping.bytes()[4096], 0x5A);
        assert_eq!(mapping.bytes()[len - 1], 0xA5);

        #[cfg(windows)]
        {
            use std::ffi::c_void;

            #[repr(C)]
            #[derive(Default)]
            struct MemoryBasicInformation {
                base_address: *mut c_void,
                allocation_base: *mut c_void,
                allocation_protect: u32,
                #[cfg(target_pointer_width = "64")]
                partition_id: u16,
                region_size: usize,
                state: u32,
                protect: u32,
                type_: u32,
            }

            const MEM_MAPPED: u32 = 0x40000;

            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn VirtualQuery(
                    address: *const c_void,
                    buffer: *mut MemoryBasicInformation,
                    length: usize,
                ) -> usize;
            }

            let mut info = MemoryBasicInformation::default();
            // SAFETY: querying the mapped view we just created.
            let written = unsafe {
                VirtualQuery(
                    mapping.ptr.as_ptr().cast(),
                    &mut info,
                    size_of::<MemoryBasicInformation>(),
                )
            };
            assert_eq!(written, size_of::<MemoryBasicInformation>());
            assert_eq!(info.type_, MEM_MAPPED);
        }

        drop(mapping);
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn has_pseudo_capture_never_misses_a_non_ep_capture() {
        use crate::misc::Prng;

        fn check<V: Variant>(fens: &[&str]) {
            let mut rng = Prng::new(0x5A17_1234_ABCD_EF01);
            let mut scratch = V::Dirties::default();
            for &fen in fens {
                let mut pos = Position::<V>::from_fen(fen, false).unwrap();
                for _ in 0..40 {
                    let moves = MoveList::new::<ALL>(&pos);
                    let has_non_ep_cap = moves
                        .iter()
                        .any(|&m| pos.capture(m) && m.type_of() != EN_PASSANT);
                    if has_non_ep_cap {
                        assert!(
                            pos.has_pseudo_capture(),
                            "false negative in {} at {}",
                            V::NAME,
                            pos.fen()
                        );
                    }
                    if moves.is_empty() {
                        break;
                    }
                    let m = *moves
                        .iter()
                        .nth((rng.rand64() % moves.len() as u64) as usize)
                        .unwrap();
                    pos.make_move(m, &mut scratch);
                }
            }
        }

        check::<Chess>(&[
            crate::position::START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ]);
        check::<Atomic>(&[
            crate::position::START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/8/8/3k4/3K4/8/4P3/4R3 w - - 0 1",
        ]);
        check::<Antichess>(&[
            crate::position::START_FEN,
            "8/4P3/8/3k4/8/8/8/1R6 w - - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/4P3/PPPP1PPP/RNBQKBNR b - - 0 1",
        ]);
    }
}
