//! What Atomic's search has of its own. Atomic's nodes go through the shared
//! search and quiescence search, as every variant's do; this file holds the
//! parameters and the rules they call from their `V::ATOMIC` branches.
//!
//! The futility scale comes from Atomic-Stockfish's
//! `search.cpp` (https://github.com/Belzedar94/Atomic-Stockfish), a variant
//! of Stockfish, a UCI chess playing engine derived from Glaurung 2.1,
//! Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS), under the
//! GNU General Public License, version 3 or later, translated into Rust and
//! modified for varifish in 2026.

use super::*;
use crate::attacks::pseudo_attacks;
use crate::bitboard::square_bb;

// The search parameter that is Atomic's own: every other constant and
// formula is chess's.

/// Atomic's futility margins out of 64 of Stockfish's: material swings by
/// whole clusters of pieces
const ATOMIC_FUTILITY_SCALE: i32 = 122;

/// A futility margin of the search at the variant's scale: Atomic's are
/// wider than chess's, which every other variant takes as they are.
#[inline(always)]
pub(super) fn futility_scaled<V: Variant>(margin: i32) -> i32 {
    if V::ATOMIC {
        margin * ATOMIC_FUTILITY_SCALE / 64
    } else {
        margin
    }
}

/// An evaluation gap brought back from the variant's futility scale to
/// chess's, for a term that chess's constants clamp.
#[inline(always)]
pub(super) fn futility_unscaled<V: Variant>(gap: i32) -> i32 {
    if V::ATOMIC {
        gap * 64 / ATOMIC_FUTILITY_SCALE
    } else {
        gap
    }
}

/// Whether futility may prune an Atomic capture by the value of the captured
/// piece alone: a normal capture whose explosion takes no other piece but
/// pawns, of either color, since the bound does not price that bycatch.
#[inline(always)]
pub(super) fn capture_futility_eligible<V: Variant>(pos: &Position<V>, m: Move) -> bool {
    if m.type_of() != NORMAL || !pos.capture_stage(m) {
        return false;
    }

    let non_pawn_bycatch = pseudo_attacks(KING, m.to_sq())
        & pos.pieces()
        & !pos.pieces_pt(PAWN)
        & !square_bb(m.from_sq());
    non_pawn_bycatch.is_empty()
}

impl<V: Variant> Worker<V> {
    /// The piece chess finds on the target square of the previous move, that
    /// of stack entry `ss - 1`, which must be a move. An Atomic capture
    /// explodes it, so after one it is the piece that moved, by which do_move
    /// keys the entry's continuation correction index, or the piece a
    /// promotion made.
    #[inline(always)]
    pub(super) fn prior_piece(&self, pos: &Position<V>, ss: usize) -> Piece {
        let m = self.stack[ss - 1].current_move;
        if !V::ATOMIC || pos.captured_piece().is_none() {
            pos.piece_on(m.to_sq())
        } else if m.type_of() == PROMOTION {
            make_piece(!pos.side_to_move(), m.promotion_type())
        } else {
            Piece((self.stack[ss - 1].continuation_correction_history as usize / SQUARE_NB) as u8)
        }
    }
}
