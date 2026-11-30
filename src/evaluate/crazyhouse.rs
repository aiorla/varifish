//! The evaluation of Crazyhouse positions: with Crazyhouse's dedicated
//! SFNNv20 network when loaded, or else bootstrapping from chess's network
//! plus a symmetric pocket material bonus.

use crate::evaluate::{evaluate_with_chess_bootstrap, trace_with_chess_bootstrap};
use crate::nnue::accumulator::{AccumulatorCaches, AccumulatorStack};
use crate::nnue::crazyhouse::CrazyhouseNetwork;
use crate::nnue::eval_file::{Networks, UseNnue};
use crate::position::{HAND_TYPES, Position};
use crate::types::*;
use crate::variant::Crazyhouse;

/// Bootstrap pocket piece values in internal units (`PAWN..=QUEEN`), used only
/// when evaluating with chess's network before Crazyhouse's own network exists.
const HAND_VALUE: [Value; HAND_TYPES] = [240, 780, 820, 1100, 2100];

#[inline(always)]
fn hand_bonus(pos: &Position<Crazyhouse>) -> Value {
    let us = pos.side_to_move();
    let them = !us;
    let extra = &pos.state().extra;
    let mut bonus = 0;
    for (pt_idx, &val) in HAND_VALUE.iter().enumerate() {
        let diff =
            i32::from(extra.hand[us.idx()][pt_idx]) - i32::from(extra.hand[them.idx()][pt_idx]);
        bonus += diff * val;
    }
    bonus
}

/// The evaluation of a non-terminal Crazyhouse position not in check, from
/// the side to move's point of view.
pub fn evaluate(
    networks: &Networks,
    pos: &Position<Crazyhouse>,
    accumulators: &mut AccumulatorStack,
    caches: &mut AccumulatorCaches,
    use_nnue: UseNnue,
) -> Value {
    debug_assert!(pos.checkers().is_empty());

    evaluate_with_chess_bootstrap(
        networks.crazyhouse.network(),
        networks,
        pos,
        accumulators,
        caches,
        use_nnue,
        CrazyhouseNetwork::evaluate,
        hand_bonus,
    )
}

/// Evaluation trace for `eval`, from White's point of view.
pub fn trace(networks: &Networks, pos: &Position<Crazyhouse>, use_nnue: UseNnue) -> String {
    trace_with_chess_bootstrap(
        networks.crazyhouse.network(),
        networks,
        pos,
        use_nnue,
        "Hand bonus",
        CrazyhouseNetwork::evaluate,
        CrazyhouseNetwork::trace_evaluate,
        hand_bonus,
    )
}
