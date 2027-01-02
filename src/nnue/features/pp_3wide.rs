//! The input features PP_3Wide: each pair of pawns on the same or adjacent
//! files, by their colors and squares, the board mirrored as for
//! FullThreats. Their indices follow the threats', in the same list, and so
//! do their rows of weights in memory. These are numbered in blocks of four
//! like those of FullThreats: one block for every pair of squares, up to
//! mirror images, of pawns of the same color, and one for pawns of different
//! color.
//!
//! A translation into Rust, modified for varifish in 2026, of Stockfish's
//! `nnue/features/pp_3wide.h` and `.cpp`: Stockfish, a UCI chess playing
//! engine derived from Glaurung 2.1, Copyright (C) 2004-2026 The Stockfish
//! developers (see AUTHORS), under the GNU General Public License, version 3
//! or later.

use super::full_threats::{FullThreats, ThreatBoard};
use crate::bitboard::{Bitboard, pawn_pair_bb};
use crate::nnue::common::{ORIENT_TBL, RowLists};
use crate::position::Position;
use crate::types::*;
use crate::variant::Variant;

pub use super::full_threats::IndexList;

pub struct Pp3Wide;

impl Pp3Wide {
    pub const HASH_VALUE: u32 = 0x5c80_fa69;

    pub const PAWN_IDS: u32 = COLOR_NB as u32 * 48;
    pub const DIMENSIONS: u32 = Self::PAWN_IDS * (Self::PAWN_IDS - 1) / 2;

    /// Pawn pair feature indices are concatenated to threats, so this must
    /// equal FullThreats::DIMENSIONS; see the feature transformer.
    pub const INDEX_BASE: u32 = 59808;

    /// Number of the rows of weights, which follow the threats' rows
    pub const ROW_COUNT: u32 = 4 * (189 + 213);
}

const _: () = assert!(Pp3Wide::INDEX_BASE == FullThreats::DIMENSIONS);

/// The end of the indices, below which every pair of pawns off the first
/// and last ranks falls.
const END: u16 = (Pp3Wide::INDEX_BASE + Pp3Wide::DIMENSIONS) as u16;

#[inline(always)]
fn make_pawn_id(color: Color, square: usize) -> u32 {
    debug_assert!((Square::A2.idx()..=Square::H7.idx()).contains(&square));
    (48 * color.idx() + square).wrapping_sub(Square::A2.idx()) as u32
}

/// The index of the pair of the pawns of ids `a` and `b`, either way round.
#[inline(always)]
fn pp_idx(a: u32, b: u32) -> u32 {
    let hi = a.max(b);
    let lo = a.min(b);
    (hi.wrapping_mul(hi.wrapping_sub(1)) / 2)
        .wrapping_add(lo)
        .wrapping_add(Pp3Wide::INDEX_BASE)
}

#[inline(always)]
pub fn make_index(
    perspective: Color,
    color: Color,
    from: Square,
    to: Square,
    paired_color: Color,
    ksq: Square,
) -> u32 {
    let orientation = usize::from(ORIENT_TBL[ksq.idx()]) ^ (56 * perspective.idx());
    let from_oriented = from.idx() ^ orientation;
    let to_oriented = to.idx() ^ orientation;

    let color_oriented = Color(color.0 ^ perspective.0);
    let paired_color_oriented = Color(paired_color.0 ^ perspective.0);

    let id_a = make_pawn_id(color_oriented, from_oriented);
    let id_b = make_pawn_id(paired_color_oriented, to_oriented);
    pp_idx(id_a, id_b)
}

/// Numbers of the rows for White if the first pawn is white, ^ 1 if it is
/// black; 0 for what is no pair. A pair may be looked at from both of its
/// pawns: that leads to the same row.
struct PairRows {
    /// [different colors][pawn][partner], the squares as the side of each
    /// pawn sees them
    numbers: [u16; 2 * SQUARE_NB * SQUARE_NB],
    end: u32,
}

impl PairRows {
    #[inline(always)]
    const fn index(mixed: bool, pawn: usize, partner: usize) -> usize {
        (mixed as usize * SQUARE_NB + pawn) * SQUARE_NB + partner
    }

    /// Gives a pair a row of the next block, unless it has one.
    const fn set(&mut self, mixed: bool, pawn: usize, partner: usize, row: u32) {
        let number = &mut self.numbers[Self::index(mixed, pawn, partner)];
        if *number == 0 {
            *number = (self.end + (row ^ ((self.end / 2) & 2))) as u16;
        }
    }

    const fn new() -> PairRows {
        let mut rows = PairRows {
            numbers: [0; 2 * SQUARE_NB * SQUARE_NB],
            end: Pp3Wide::INDEX_BASE,
        };

        let mut i = 0;
        while i < rows.numbers.len() {
            let (mixed, a, b) = (
                i >= SQUARE_NB * SQUARE_NB,
                i / SQUARE_NB % SQUARE_NB,
                i % SQUARE_NB,
            );
            if PairRows::is_pair(mixed, a, b) && rows.numbers[i] == 0 {
                // The next block of four rows: the pair, seen from its other
                // pawn, and the mirror images of both
                rows.set(mixed, a, b, 0);
                rows.set(mixed, b, a, mixed as u32);
                rows.set(mixed, a ^ 7, b ^ 7, 2);
                rows.set(mixed, b ^ 7, a ^ 7, 2 + mixed as u32);
                rows.end += 4;
            }
            i += 1;
        }

        rows
    }

    const fn is_pair(mixed: bool, a: usize, b: usize) -> bool {
        const fn has_pawns(s: usize) -> bool {
            s >= Square::A2.idx() && s <= Square::H7.idx()
        }
        has_pawns(a) && has_pawns(b) && (a % 8).abs_diff(b % 8) <= 1 && (a != b || mixed)
    }
}

static PAIR_ROWS: PairRows = PairRows::new();

const _: () = assert!(PAIR_ROWS.end == Pp3Wide::INDEX_BASE + Pp3Wide::ROW_COUNT);

/// The feature whose weights each row holds, ROW_COUNT of them
pub fn features_of_rows() -> Vec<u16> {
    let mut features = vec![0; Pp3Wide::ROW_COUNT as usize];
    for (i, &number) in PAIR_ROWS.numbers.iter().enumerate() {
        if number == 0 {
            continue;
        }
        let (mixed, a, b) = (
            i / (SQUARE_NB * SQUARE_NB),
            i / SQUARE_NB % SQUARE_NB,
            i % SQUARE_NB,
        );
        for color in [WHITE, BLACK] {
            let paired_color = if mixed != 0 { !color } else { color };
            for mirror in [0, 1] {
                // The squares as the side of each pawn sees them, for White
                // with her king on the files e to h
                let square = |s: usize, c: Color| Square((s ^ (7 * mirror) ^ (56 * c.idx())) as u8);
                let (from, to) = (square(a, color), square(b, paired_color));
                let index = make_index(WHITE, color, from, to, paired_color, Square::E1);
                let row = usize::from(number) ^ color.idx() ^ (2 * mirror);
                features[row - Pp3Wide::INDEX_BASE as usize] = index as u16;
            }
        }
    }
    features
}

type Pawn = (Color, Square);

/// Calls `found` with the two pawns of each pair that the pawns `updated`
/// among `pawns` make with each other and with the others.
#[inline(always)]
pub fn for_each_pair(
    updated: Bitboard,
    pawns: [Bitboard; COLOR_NB],
    mut found: impl FnMut(Pawn, Pawn),
) {
    let [white, black] = pawns;
    let unchanged = (white | black) & !updated;
    let mut u = updated;
    while u.any() {
        let a = u.pop_lsb();
        let partners = pawn_pair_bb(a) & (unchanged | u);
        let color = if black.has(a) { BLACK } else { WHITE };
        for b in black & partners {
            found((color, a), (BLACK, b));
        }
        for b in white & partners {
            found((color, a), (WHITE, b));
        }
    }
}

/// Calls `found` with the two pawns of each pair that a change of pawns adds,
/// and true, and then of each that it removes, and false.
#[inline(always)]
pub fn for_each_changed_pair(diff: &DirtyPawnPairs, mut found: impl FnMut(Pawn, Pawn, bool)) {
    let DirtyPawnPairs { before, after } = *diff;
    if before == after {
        return;
    }
    let only = |here: [Bitboard; COLOR_NB], there: [Bitboard; COLOR_NB]| {
        (here[0] & !there[0]) | (here[1] & !there[1])
    };
    for_each_pair(only(after, before), after, |a, b| found(a, b, true));
    for_each_pair(only(before, after), before, |a, b| found(a, b, false));
}

/// The number of a pair's row
#[inline(always)]
fn row_number(perspective: Color, ksq: Square, a: Pawn, b: Pawn) -> usize {
    let mirror = usize::from(ORIENT_TBL[ksq.idx()]);
    let square = |(c, s): Pawn| s.idx() ^ mirror ^ (56 * c.idx());
    let number = PAIR_ROWS.numbers[PairRows::index(a.0 != b.0, square(a), square(b))];
    usize::from(number) ^ a.0.idx() ^ perspective.idx()
}

/// Lists the rows of all active features, as rows to add, as FullThreats
/// lists its own.
#[inline(always)]
pub fn list_active_rows<V: Variant>(
    perspective: Color,
    pos: &Position<V>,
    weights: *const i8,
    lists: &mut RowLists,
) {
    let ksq = pos.king_square(perspective);
    let pawns = [WHITE, BLACK].map(|c| pos.pieces_cpt(c, PAWN));
    for_each_pair(pawns[0] | pawns[1], pawns, |a, b| {
        let row = RowLists::row(weights, row_number(perspective, ksq, a, b));
        lists.push(row, true, true);
    });
}

/// Lists the rows of recently changed features: the other way round if the
/// move is taken back.
#[inline(always)]
pub fn list_changed_rows(
    perspective: Color,
    ksq: Square,
    diff: &DirtyPawnPairs,
    weights: *const i8,
    lists: &mut RowLists,
    take_back: bool,
) {
    for_each_changed_pair(diff, |a, b, add| {
        let row = RowLists::fetched_row(weights, row_number(perspective, ksq, a, b));
        lists.push(row, add != take_back, true);
    });
}

/// Appends the indices of the active features of a board, as the network's
/// file numbers them, for the trainer.
pub fn append_active_indices<B: ThreatBoard>(
    perspective: Color,
    board: &B,
    active: &mut IndexList,
) {
    let ksq = board.king_square(perspective);
    let pawns = [WHITE, BLACK].map(|c| board.pieces_cpt(c, PAWN));
    for_each_pair(
        pawns[0] | pawns[1],
        pawns,
        |(color, from), (paired_color, to)| {
            // Below END unless a pawn stands on the first or last rank
            let index = make_index(perspective, color, from, to, paired_color, ksq);
            active.push_back_if_lt(index as u16, END);
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_pair_has_its_own_feature() {
        let mut seen = vec![false; Pp3Wide::DIMENSIONS as usize];
        for (c1, c2) in [(WHITE, WHITE), (WHITE, BLACK), (BLACK, BLACK)] {
            for s1 in 8..56 {
                for s2 in 8..56 {
                    // Pawns of either color on one square have a feature
                    // too, though no position holds them.
                    if c1 == c2 && s2 <= s1 {
                        continue;
                    }
                    let index = make_index(WHITE, c1, Square(s1), Square(s2), c2, Square::E1);
                    let index = (index - Pp3Wide::INDEX_BASE) as usize;
                    assert!(!seen[index]);
                    seen[index] = true;
                    // The pair is the same both ways round.
                    assert_eq!(
                        make_index(WHITE, c2, Square(s2), Square(s1), c1, Square::E1),
                        index as u32 + Pp3Wide::INDEX_BASE
                    );
                }
            }
        }
        assert!(seen.iter().all(|&s| s));
    }

    /// Every pair of pawns of a board, from a perspective, by make_index,
    /// sorted.
    fn pairs(perspective: Color, ksq: Square, pawns: [Bitboard; COLOR_NB]) -> Vec<u16> {
        let mut pairs = Vec::new();
        for c1 in [WHITE, BLACK] {
            for s1 in pawns[c1.idx()] {
                for c2 in [WHITE, BLACK] {
                    for s2 in pawns[c2.idx()] & pawn_pair_bb(s1) {
                        assert!(pawn_pair_bb(s2).has(s1));
                        if (c1.0, s1.0) < (c2.0, s2.0) {
                            pairs.push(make_index(perspective, c1, s1, s2, c2, ksq) as u16);
                        }
                    }
                }
            }
        }
        pairs.sort_unstable();
        pairs
    }

    /// The features of the rows listed to subtract and to add, each sorted
    fn listed(lists: &RowLists, features: &[u16]) -> [Vec<u16>; 2] {
        let (removed, added) = lists.listed();
        [removed, added].map(|rows| {
            let base = Pp3Wide::INDEX_BASE as usize;
            let feature = |r: &*const i8| features[r.addr() / RowLists::ROW_SIZE - base];
            let mut found: Vec<u16> = rows.iter().map(feature).collect();
            found.sort_unstable();
            found
        })
    }

    /// Up to 8 pawns of each color, on ranks 2 to 7, on squares of their own.
    fn random_pawns(rng: &mut crate::misc::Prng) -> [Bitboard; COLOR_NB] {
        let mut pawns = [Bitboard::EMPTY; COLOR_NB];
        for c in [WHITE, BLACK] {
            for _ in 0..rng.rand64() % 9 {
                let s = Square(8 + (rng.rand64() % 48) as u8);
                if !(pawns[0] | pawns[1]).has(s) {
                    pawns[c.idx()] |= s;
                }
            }
        }
        pawns
    }

    /// The rows of the pairs a board's pawns make, and of those a change of
    /// pawns removes and adds, from either perspective or turned from one to
    /// the other, are those of every pair of pawns, as make_index gives them.
    #[test]
    fn rows_listed_are_those_of_the_boards_pairs() {
        let features = features_of_rows();
        let mut rng = crate::misc::Prng::new(20261107);
        for _ in 0..2000 {
            let before = random_pawns(&mut rng);
            let mut after = before;
            for _ in 0..1 + rng.rand64() % 3 {
                let c = (rng.rand64() % 2) as usize;
                let s = Square(8 + (rng.rand64() % 48) as u8);
                if after[c].has(s) {
                    after[c] ^= s;
                } else if !after[1 - c].has(s) && after[c].popcount() < 8 {
                    after[c] |= s;
                }
            }
            let ksq = [WHITE, BLACK].map(|_| Square((rng.rand64() % 64) as u8));
            let same_half = (ksq[0].file() < FILE_E) == (ksq[1].file() < FILE_E);
            let diff = DirtyPawnPairs { before, after };
            let weights = std::ptr::null();

            for us in [WHITE, BLACK] {
                let [pairs_before, pairs_after] =
                    [before, after].map(|pawns| pairs(us, ksq[us.idx()], pawns));

                let mut active = IndexList::new();
                let all = before[0] | before[1];
                for_each_pair(all, before, |(c1, s1), (c2, s2)| {
                    active.push(make_index(us, c1, s1, s2, c2, ksq[us.idx()]) as u16);
                });
                active.as_mut_slice().sort_unstable();
                assert_eq!(active.as_slice(), pairs_before);

                let only = |a: &[u16], b: &[u16]| -> Vec<u16> {
                    a.iter().copied().filter(|x| !b.contains(x)).collect()
                };
                let removed = only(&pairs_before, &pairs_after);
                let added = only(&pairs_after, &pairs_before);

                let mut lists = RowLists::new();
                list_changed_rows(us, ksq[us.idx()], &diff, weights, &mut lists, false);
                assert_eq!(listed(&lists, &features), [removed.clone(), added.clone()]);

                let mut lists = RowLists::new();
                list_changed_rows(us, ksq[us.idx()], &diff, weights, &mut lists, true);
                assert_eq!(listed(&lists, &features), [added.clone(), removed.clone()]);

                let mut lists = RowLists::new();
                list_changed_rows(!us, ksq[(!us).idx()], &diff, weights, &mut lists, false);
                lists.turn(same_half);
                assert_eq!(listed(&lists, &features), [removed, added]);
            }
        }
    }

    #[test]
    fn no_pair_leads_out_of_the_weights() {
        // Any squares, though no position has pawns on the first or last rank
        let end = (Pp3Wide::INDEX_BASE + Pp3Wide::ROW_COUNT) as usize;
        for number in PAIR_ROWS.numbers {
            assert!(usize::from(number) | 1 < end);
        }
        assert_eq!(features_of_rows().len(), Pp3Wide::ROW_COUNT as usize);
    }
}
