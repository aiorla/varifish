//! The keys and the variant's own state of every variant's positions when
//! their states reuse slots, as a search's do: each position of a small tree,
//! reached by playing a move where another was undone, has the state of its
//! FEN. A move copies only the first fields of the state before it into the
//! next slot, and what the slot held of the others belongs to the position
//! last undone there.

use varifish::movegen::{ALL, MoveList};
use varifish::position::Position;
use varifish::types::*;
use varifish::variant::{Antichess, Atomic, Chess, Crazyhouse, ThreeCheck, Variant};

fn check_below<V: Variant>(pos: &mut Position<V>, depth: u32, dirties: &mut V::Dirties) {
    let fen = pos.fen();
    let fresh = Position::<V>::from_fen(&fen, false).unwrap();
    let (st, new) = (pos.state(), fresh.state());
    assert_eq!(
        (
            st.key,
            st.pawn_key,
            st.minor_piece_key,
            st.non_pawn_key,
            st.material_key,
            st.non_pawn_material,
            st.checkers_bb,
        ),
        (
            new.key,
            new.pawn_key,
            new.minor_piece_key,
            new.non_pawn_key,
            new.material_key,
            new.non_pawn_material,
            new.checkers_bb,
        ),
        "{} {fen}",
        V::NAME
    );
    assert_eq!(pos.key(), fresh.key(), "{} {fen}", V::NAME);
    assert_eq!(on_demand(pos), on_demand(&fresh), "{} {fen}", V::NAME);
    if depth == 0 {
        return;
    }
    let moves = MoveList::new::<ALL>(pos);
    for &mv in &moves {
        if !pos.legal(mv) {
            continue;
        }
        let key = pos.key_after(mv, dirties);
        pos.make_move(mv, dirties);
        assert_eq!(pos.key(), key, "{} {}", V::NAME, pos.fen());
        check_below(pos, depth - 1, dirties);
        pos.undo_move(mv);
    }
}

/// What a position computes only when asked for it.
fn on_demand<V: Variant>(pos: &Position<V>) -> impl PartialEq + std::fmt::Debug {
    const TYPES: [PieceType; 6] = [PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING];
    pos.ensure_check_info();
    (
        [WHITE, BLACK].map(|c| (pos.blockers_for_king(c), pos.pinners(c))),
        TYPES.map(|pt| pos.check_squares(pt)),
        TYPES.map(|pt| pos.threats_by(pt)),
        pos.threats_by(ALL_PIECES),
    )
}

fn check<V: Variant>(fens: &[&str])
where
    V::Dirties: Default,
{
    for fen in fens {
        let mut pos = Position::<V>::from_fen(fen, false)
            .unwrap_or_else(|e| panic!("{} {fen}: {e:?}", V::NAME));
        let mut dirties = V::Dirties::default();
        check_below(&mut pos, 3, &mut dirties);
    }
}

const CHESS: [&str; 4] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 10",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
];

#[test]
fn chess_states_hold_after_moves_are_undone() {
    check::<Chess>(&CHESS);
}

#[test]
fn atomic_states_hold_after_moves_are_undone() {
    check::<Atomic>(&CHESS);
}

#[test]
fn threecheck_states_hold_after_moves_are_undone() {
    check::<ThreeCheck>(&[
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 3+3 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 2+2 0 10",
        "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 1+2 4 4",
    ]);
}

#[test]
fn crazyhouse_states_hold_after_moves_are_undone() {
    check::<Crazyhouse>(&[
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR[] w KQkq - 0 1",
        "r1bqk2r/pppp1ppp/2n1p3/4P3/1b1Pn3/2NB1N2/PPP2PPP/R1BQK2R[] b KQkq - 0 1",
        "r1bq1rk1/ppp1nppp/4n3/3p3Q/3P4/1BP1B3/PP1N2PP/R4RK1[NPp] w - - 1 16",
    ]);
}

#[test]
fn antichess_states_hold_after_moves_are_undone() {
    check::<Antichess>(&[
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1",
        "8/Q7/5N2/8/P5P1/8/r1PP1P2/8 w - - 0 19",
        "3r1n2/4P3/8/8/8/8/3p4/2B1R3 w - - 0 1",
    ]);
}

/// `key()` changes with the 50-move counter, which a quiet move takes on.
#[test]
fn key_after_counts_the_move_for_the_50_move_rule() {
    fn check<V: Variant>(position: &str, moves: usize) {
        let mut dirties = V::Dirties::default();
        for rule50 in [0, 12, 13, 14, 20, 21, 22, 95] {
            let fen = format!("{position} {rule50} 60");
            let mut pos = Position::<V>::from_fen(&fen, false).unwrap();
            let legal = MoveList::new::<ALL>(&pos);
            assert_eq!(legal.len(), moves, "{} {fen}", V::NAME);
            for &mv in &legal {
                let key = pos.key_after(mv, &mut dirties);
                pos.make_move(mv, &mut dirties);
                assert_eq!(pos.key(), key, "{} {}", V::NAME, pos.fen());
                pos.undo_move(mv);
            }
        }
    }

    check::<Chess>("r3k3/8/8/2pP4/8/8/P7/4K2R w Kq c6", 19);
    check::<Atomic>("r3k3/8/8/2pP4/8/8/P7/4K2R w Kq c6", 19);
    check::<ThreeCheck>("r3k3/8/8/2pP4/8/8/P7/4K2R w Kq c6 2+3", 19);
    check::<Crazyhouse>("rN~2k3/8/8/2pP4/8/8/P7/4K2R[Pn] w Kq c6", 67);
    check::<Antichess>("r3k3/8/8/2p5/8/8/P7/4K2R w - -", 16);
}

#[test]
fn repetition_counts_back_to_the_nearest_match_until_a_null_move() {
    fn check<V: Variant>() {
        let mut pos = Position::<V>::from_fen("4k3/7p/8/8/8/8/P7/4K3 w - - 0 1", false).unwrap();
        let key = pos.state().key;
        let mut dirties = V::Dirties::default();
        let mut cycle = |pos: &mut Position<V>, moves: &str, distance| {
            for name in moves.split_whitespace() {
                let mv = varifish::uci::to_move(pos, name);
                assert!(mv.is_ok(), "{} {name}", V::NAME);
                pos.make_move(mv, &mut dirties);
            }
            assert_eq!(pos.state().key, key, "{}", V::NAME);
            assert_eq!(pos.state().repetition, distance, "{}", V::NAME);
        };

        cycle(&mut pos, "e1d1 e8d8 d1d2 d8d7 d2e1 d7e8", 6);
        cycle(&mut pos, "e1f1 e8f8 f1e1 f8e8", -4);

        // Return to the same board and side in six plies, including a pass.
        pos.do_null_move();
        assert_eq!(pos.state().repetition, 0, "{}", V::NAME);
        cycle(&mut pos, "e8d8 e1d1 d8d7 d1e1 d7e8", 0);
    }

    check::<Chess>();
    check::<Atomic>();
    check::<ThreeCheck>();
    check::<Crazyhouse>();
    check::<Antichess>();
}
