//! The evaluation of Three-check positions: with Three-check's dedicated
//! SFNNv20 network when loaded, or else bootstrapping from chess's network
//! plus a symmetric check-count bonus.

use crate::evaluate::{evaluate_with_chess_bootstrap, trace_with_chess_bootstrap};
use crate::nnue::accumulator::{AccumulatorCaches, AccumulatorStack};
use crate::nnue::eval_file::{Networks, UseNnue};
use crate::nnue::threecheck::ThreeCheckNetwork;
use crate::position::Position;
use crate::types::*;
use crate::variant::ThreeCheck;

/// Bootstrap bonus in internal units for checks already given when evaluating
/// with the chess network (indexed by remaining checks `0..=3`).
const CHECK_BONUS: [Value; 4] = [0, 1400, 450, 0];

#[inline(always)]
fn check_bonus(pos: &Position<ThreeCheck>) -> Value {
    let us = pos.side_to_move();
    CHECK_BONUS[pos.checks_remaining(us) as usize] - CHECK_BONUS[pos.checks_remaining(!us) as usize]
}

/// The evaluation of a non-terminal Three-check position not in check, from
/// the side to move's point of view.
pub fn evaluate(
    networks: &Networks,
    pos: &Position<ThreeCheck>,
    accumulators: &mut AccumulatorStack,
    caches: &mut AccumulatorCaches,
    use_nnue: UseNnue,
) -> Value {
    debug_assert!(pos.checkers().is_empty());
    debug_assert!(!pos.is_three_check_over());

    evaluate_with_chess_bootstrap(
        networks.threecheck.network(),
        networks,
        pos,
        accumulators,
        caches,
        use_nnue,
        ThreeCheckNetwork::evaluate,
        check_bonus,
    )
}

/// Evaluation trace for `eval`, from White's point of view.
pub fn trace(networks: &Networks, pos: &Position<ThreeCheck>, use_nnue: UseNnue) -> String {
    if pos.is_three_check_over() {
        return "Final evaluation: none (three checks given)".to_string();
    }

    trace_with_chess_bootstrap(
        networks.threecheck.network(),
        networks,
        pos,
        use_nnue,
        "Checks bonus",
        ThreeCheckNetwork::evaluate,
        ThreeCheckNetwork::trace_evaluate,
        check_bonus,
    )
}
