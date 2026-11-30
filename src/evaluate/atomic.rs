//! The evaluation of Atomic positions: the network's output, in Stockfish's
//! design, scaled by the material as Fairy-Stockfish scaled its networks'
//! and damped as the fifty-move rule nears, or the output alone (`Use NNUE`
//! pure).
//!
//! Derived, with changes for varifish in 2026, from Atomic-Stockfish's
//! `evaluate.cpp` and `nnue/nnue_misc.cpp` (https://github.com/Belzedar94/Atomic-Stockfish),
//! a variant of Stockfish, a UCI chess playing engine derived from Glaurung
//! 2.1, Copyright (C) 2004-2026 The Stockfish developers (see AUTHORS), under
//! the GNU General Public License, version 3 or later.

use std::fmt::Write;

use crate::nnue::accumulator::AccumulatorCaches;
use crate::nnue::atomic::{AtomicAccumulators, AtomicNetwork};
use crate::nnue::eval_file::UseNnue;
use crate::position::Position;
use crate::types::*;
use crate::variant::Atomic;

/// What Fairy-Stockfish's royal piece added to the material, which the
/// network's scaling still counts for each king.
const LEGACY_ATOMIC_ROYAL_VALUE: Value = 700;

/// Fairy-Stockfish's scale of a network's output by the material on the
/// board, in 1024ths, its base of 903 retuned by SPSA: 1998 at the
/// start, 967 with the kings alone.
fn material_scale(pos: &Position<Atomic>) -> Value {
    let legacy_npm =
        pos.non_pawn_material_total() + LEGACY_ATOMIC_ROYAL_VALUE * pos.count_both(KING);
    924 + 32 * pos.count_both(PAWN) + 32 * legacy_npm / 1024
}

/// Damps a value linearly to 0 as the fifty-move rule nears, where it stays
/// for any longer count a FEN may give.
fn damp_for_rule50(v: Value, pos: &Position<Atomic>) -> Value {
    let remaining = (100 - pos.rule50_count()).max(0);
    v * remaining / 100
}

/// The evaluation of a position with both kings, from the side to move's
/// point of view, whose state the stack's latest state holds.
#[inline(always)]
pub fn evaluate(
    network: &AtomicNetwork,
    pos: &Position<Atomic>,
    accumulators: &mut AtomicAccumulators,
    caches: &mut AccumulatorCaches,
    use_nnue: UseNnue,
) -> Value {
    debug_assert!(pos.has_king(WHITE) && pos.has_king(BLACK));

    scaled(network.evaluate(pos, accumulators, caches), pos, use_nnue)
}

/// The evaluation of a network in Stockfish's design from its output: the
/// output scaled by 1.019 (tuned by SPSA) and by the material, and damped as
/// the fifty-move rule nears,
/// unless `use_nnue` is pure.
fn scaled(nnue: Value, pos: &Position<Atomic>, use_nnue: UseNnue) -> Value {
    let v = if use_nnue == UseNnue::Pure {
        nnue
    } else {
        damp_for_rule50(nnue * 1019 / 1000 * material_scale(pos) / 1024, pos)
    };

    // Guarantee that the evaluation does not hit the tablebase range
    v.clamp(VALUE_TB_LOSS_IN_MAX_PLY + 1, VALUE_TB_WIN_IN_MAX_PLY - 1)
}

/// Converts a Value into Atomic-Stockfish's pawns, of 208, always keeping
/// two decimals: the trace normalizes by its fixed pawn, where the search's
/// scores go by the win rate model.
fn format_cp_aligned_dot(v: Value, out: &mut String) {
    let pawns = (0.01 * (100 * i64::from(v) / i64::from(PAWN_VALUE)) as f64).abs();
    let sign = match v {
        ..0 => '-',
        1.. => '+',
        0 => ' ',
    };
    let _ = write!(out, "{sign}{pawns:6.2}");
}

/// Like evaluate(), but instead of returning a value, it returns a string
/// (suitable for outputting to stdout) that contains the detailed
/// descriptions and values of each evaluation term. Useful for debugging.
/// Trace scores are from white's point of view. Positions in check are
/// evaluated too, as Atomic-Stockfish, whose positions are never in check,
/// evaluates them.
pub fn trace(pos: &Position<Atomic>, network: &AtomicNetwork, use_nnue: UseNnue) -> String {
    if !pos.has_king(WHITE) || !pos.has_king(BLACK) {
        return "Final evaluation: none (Atomic terminal)".to_string();
    }

    let mut accumulators = AtomicAccumulators::new();
    let mut caches = AccumulatorCaches::new(network);
    let t = network.trace_evaluate(pos, &mut accumulators, &mut caches);
    let nnue = network.evaluate(pos, &mut accumulators, &mut caches);
    let v = scaled(nnue, pos, use_nnue);

    let mut ss = String::new();
    ss += "\nNNUE network contributions (Normalized, ";
    ss += if pos.side_to_move() == WHITE {
        "White to move)\n"
    } else {
        "Black to move)\n"
    };
    ss += "+------------+------------+\n";
    ss += "|   Bucket   | Evaluation |\n";
    ss += "+------------+------------+\n";
    for (bucket, &positional) in t.positional[..t.layer_stacks].iter().enumerate() {
        let _ = write!(ss, "|  {bucket:<10}|  ");
        format_cp_aligned_dot(positional, &mut ss);
        ss += "   |";
        if bucket == t.correct_bucket {
            ss += " <-- this bucket is used";
        }
        ss.push('\n');
    }
    ss += "+------------+------------+\n\n";

    let _ = writeln!(
        ss,
        "NNUE evaluation          {nnue:+} (side to move, internal units)"
    );
    let white = |v: Value| if pos.side_to_move() == WHITE { v } else { -v };
    let _ = writeln!(
        ss,
        "NNUE evaluation        {:+.2} (white side)",
        f64::from(white(nnue)) / f64::from(PAWN_VALUE)
    );
    let _ = writeln!(
        ss,
        "Final evaluation      {:+.2} (white side) [Use NNUE={}]",
        f64::from(white(v)) / f64::from(PAWN_VALUE),
        use_nnue.name()
    );
    ss
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_material_scales_as_fairy_stockfish_s() {
        let scale = |fen| material_scale(&Position::<Atomic>::from_fen(fen, false).unwrap());
        assert_eq!(
            scale("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
            1998
        );
        // 2 pawns and a rook: 924 + 64 + 32 * (1276 + 1400) / 1024.
        assert_eq!(scale("4k3/1P6/8/8/8/8/1p2r3/4K3 w - - 0 1"), 1071);
        assert_eq!(scale("4k3/8/8/8/8/8/8/4K3 w - - 0 1"), 967);
    }
}
