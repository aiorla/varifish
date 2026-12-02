//! The evaluation of chess positions: the network's, scaled by the material
//! and the moves without progress, and its trace for `eval`. Atomic,
//! Three-check, Crazyhouse and Antichess live in their submodules.
//!
//! A translation into Rust, modified for varifish in 2026, of Stockfish's
//! `evaluate.h` and `evaluate.cpp`: Stockfish, a UCI chess playing engine
//! derived from Glaurung 2.1, Copyright (C) 2004-2026 The Stockfish
//! developers (see AUTHORS), under the GNU General Public License, version 3
//! or later.

pub mod antichess;
pub mod atomic;
pub mod crazyhouse;
pub mod threecheck;

use std::fmt::Write;

use crate::nnue::Caches;
use crate::nnue::accumulator::{AccumulatorCaches, AccumulatorStack};
use crate::nnue::eval_file::{Networks, UseNnue};
use crate::nnue::misc::{format_trace, trace as chess_trace};
use crate::nnue::network::{Network, NnueEvalTrace};
use crate::position::Position;
use crate::types::*;
use crate::uci::to_cp;
use crate::variant::Variant;

/// The network varifish's chess evaluates with by default, Stockfish's
/// nn-cffaa7088d7d.nnue, unchanged and not embedded; named `chess-` and the
/// start of its SHA-256, as the other variants' networks are
pub const EVAL_FILE_DEFAULT_NAME: &str = "chess-cffaa7088d7d.nnue";

/// The evaluation of a position not in check, from the side to move's
/// point of view, whose state the stack's latest state holds.
pub fn evaluate(
    network: &Network,
    pos: &Position,
    accumulators: &mut AccumulatorStack,
    caches: &mut AccumulatorCaches,
) -> Value {
    debug_assert!(pos.checkers().is_empty());
    let nnue = network.evaluate(pos, accumulators, caches);
    scale_evaluation(nnue, pos)
}

/// Applies material and rule50 scaling to the raw NNUE eval
pub(crate) fn scale_evaluation<V: Variant>(nnue: Value, pos: &Position<V>) -> Value {
    let mut v = nnue;

    // Scale the evaluation by total material
    let material = 521 * pos.count_both(PAWN) + pos.non_pawn_material_total();
    v += (i64::from(material) * i64::from(v) / 90649) as i32;

    // Damp down the evaluation linearly when shuffling (Crazyhouse has no
    // 50-move draw rule).
    if !V::CRAZYHOUSE {
        v -= v * pos.rule50_count() / 189;
    }

    // Guarantee that the evaluation does not hit the tablebase range
    v.clamp(VALUE_TB_LOSS_IN_MAX_PLY + 1, VALUE_TB_WIN_IN_MAX_PLY - 1)
}

/// Evaluates a variant position using its dedicated network when loaded, or
/// else bootstrapping from chess's network plus `bootstrap_bonus(pos)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_with_chess_bootstrap<V, N, F, B>(
    dedicated: Option<&N>,
    networks: &Networks,
    pos: &Position<V>,
    accumulators: &mut AccumulatorStack,
    caches: &mut AccumulatorCaches,
    use_nnue: UseNnue,
    eval_dedicated: F,
    bootstrap_bonus: B,
) -> Value
where
    V: Variant,
    F: FnOnce(&N, &Position<V>, &mut AccumulatorStack, &mut AccumulatorCaches) -> Value,
    B: FnOnce(&Position<V>) -> Value,
{
    if let Some(network) = dedicated {
        let nnue = eval_dedicated(network, pos, accumulators, caches);
        if use_nnue == UseNnue::Pure {
            return nnue.clamp(VALUE_TB_LOSS_IN_MAX_PLY + 1, VALUE_TB_WIN_IN_MAX_PLY - 1);
        }
        return scale_evaluation(nnue, pos);
    }

    let chess_net = networks
        .chess
        .network()
        .expect("searches verify that a dedicated or chess network is loaded");
    let nnue = chess_net.evaluate(pos, accumulators, caches);
    let base = if use_nnue == UseNnue::Pure {
        nnue
    } else {
        scale_evaluation(nnue, pos)
    };
    (base + bootstrap_bonus(pos)).clamp(VALUE_TB_LOSS_IN_MAX_PLY + 1, VALUE_TB_WIN_IN_MAX_PLY - 1)
}

/// Formats `eval` trace output for a variant with a dedicated network or
/// chess-network bootstrap plus a bonus line.
#[allow(clippy::too_many_arguments)]
pub(crate) fn trace_with_chess_bootstrap<V, N, const S: usize, Fe, Ft, B>(
    dedicated: Option<&N>,
    networks: &Networks,
    pos: &Position<V>,
    use_nnue: UseNnue,
    bonus_label: &str,
    eval_dedicated: Fe,
    trace_dedicated: Ft,
    bootstrap_bonus: B,
) -> String
where
    V: Variant,
    AccumulatorCaches: Caches<N>,
    Fe: FnOnce(&N, &Position<V>, &mut AccumulatorStack, &mut AccumulatorCaches) -> Value,
    Ft: FnOnce(&N, &Position<V>, &mut AccumulatorStack, &mut AccumulatorCaches) -> NnueEvalTrace<S>,
    B: Fn(&Position<V>) -> Value,
{
    if !pos.checkers().is_empty() {
        return "Final evaluation: none (in check)".to_string();
    }

    let mut accumulators = AccumulatorStack::new();
    let mut ss = String::new();
    ss.push('\n');

    let (raw, final_v, bootstrap) = if let Some(network) = dedicated {
        let mut caches = <AccumulatorCaches as Caches<N>>::new(Some(network));
        let mut trace_acc = AccumulatorStack::new();
        let t = trace_dedicated(network, pos, &mut trace_acc, &mut caches);
        ss += &format_trace(pos, &t.positional[..t.layer_stacks], t.correct_bucket);
        ss.push('\n');

        let nnue = eval_dedicated(network, pos, &mut accumulators, &mut caches);
        let scaled = if use_nnue == UseNnue::Pure {
            nnue.clamp(VALUE_TB_LOSS_IN_MAX_PLY + 1, VALUE_TB_WIN_IN_MAX_PLY - 1)
        } else {
            scale_evaluation(nnue, pos)
        };
        (nnue, scaled, false)
    } else {
        let chess_net = networks.chess.network().expect("the network is verified");
        let mut caches = AccumulatorCaches::new(chess_net);
        ss += &chess_trace(pos, chess_net, &mut caches);
        ss.push('\n');

        let nnue = chess_net.evaluate(pos, &mut accumulators, &mut caches);
        let scaled = if use_nnue == UseNnue::Pure {
            nnue
        } else {
            scale_evaluation(nnue, pos)
        };
        let total = (scaled + bootstrap_bonus(pos))
            .clamp(VALUE_TB_LOSS_IN_MAX_PLY + 1, VALUE_TB_WIN_IN_MAX_PLY - 1);
        (nnue, total, true)
    };

    let _ = writeln!(
        ss,
        "NNUE evaluation          {raw:+} (side to move, internal units)"
    );
    if bootstrap {
        let bonus = bootstrap_bonus(pos);
        let _ = writeln!(
            ss,
            "{bonus_label:<24} {bonus:+} (side to move, internal units)"
        );
    }

    let (raw, final_v) = if pos.side_to_move() == WHITE {
        (raw, final_v)
    } else {
        (-raw, -final_v)
    };

    let _ = writeln!(
        ss,
        "NNUE evaluation        {:+.2} (white side)",
        0.01 * f64::from(to_cp(raw, pos))
    );
    let _ = writeln!(
        ss,
        "Final evaluation      {:+.2} (white side)",
        0.01 * f64::from(to_cp(final_v, pos))
    );

    ss
}

/// Like evaluate(), but instead of returning a value, it returns a string
/// (suitable for outputting to stdout) that contains the detailed
/// descriptions and values of each evaluation term. Useful for debugging.
/// Trace scores are from white's point of view
pub fn trace(pos: &Position, network: &Network) -> String {
    if !pos.checkers().is_empty() {
        return "Final evaluation: none (in check)".to_string();
    }

    let mut accumulators = <AccumulatorStack>::new();
    let mut caches = AccumulatorCaches::new(network);

    let mut ss = String::new();
    ss.push('\n');
    ss += &crate::nnue::misc::trace(pos, network, &mut caches);
    ss.push('\n');

    let nnue = network.evaluate(pos, &mut accumulators, &mut caches);
    let s_v = scale_evaluation(nnue, pos); // requires stm perspective

    let _ = writeln!(
        ss,
        "NNUE evaluation          {nnue:+} (side to move, internal units)"
    );

    let (nnue, s_v) = if pos.side_to_move() == WHITE {
        (nnue, s_v)
    } else {
        (-nnue, -s_v)
    };

    let _ = writeln!(
        ss,
        "NNUE evaluation        {:+.2} (white side)",
        0.01 * f64::from(to_cp(nnue, pos))
    );
    let _ = writeln!(
        ss,
        "Final evaluation      {:+.2} (white side) [with scaled NNUE, ...]",
        0.01 * f64::from(to_cp(s_v, pos))
    );

    ss
}
