//! Wins that may come too late for the 50-move rule, by varibases' other two
//! kinds of tables. A `dtz` table tells within how many plies the winner can
//! force a capture, a pawn move or the game's end and win from there, and a
//! `dtw50` table how many moves more than by its `dtw` a win takes, the less
//! time the rule leaves.
//!
//! Only the moves on the board are ranked by these, so a probe may play moves
//! that it could do without.

use std::cmp::Reverse;

use super::reader::Known;
use super::{DTW50, DTZ, Varibases, before_mate};
use crate::movegen::{ALL, MoveList};
use crate::position::Position;
use crate::syzygy::{WDL_DRAW, WDL_LOSS, WDL_WIN};
use crate::types::*;
use crate::variant::Variant;

/// After so many plies the 50-move rule draws.
const RULE: i32 = 100;

/// Within how many plies a win is told by a look at the moves, and by no `dtz` table
const fn soon<V: Variant>() -> i32 {
    if V::ANTICHESS { 2 } else { 1 }
}

/// Whether a move starts the rule's count again
fn zeroes<V: Variant>(pos: &Position<V>, m: Move) -> bool {
    pos.capture(m) || pos.moved_piece(m).type_of() == PAWN
}

impl Varibases {
    /// Within how many plies the winner can force a capture, a pawn move or the
    /// game's end and win from there by the 50-move rule, whose count starts
    /// here: with a minus if the side to move loses, and 0 for a draw. More than
    /// 100 stands for a win that the rule draws. None if a table is missing.
    pub fn probe_dtz<V: Variant>(&self, pos: &mut Position<V>) -> Option<i32> {
        // Without this kind of table, the others are not worth a look.
        if self.found[DTZ] == 0 {
            return None;
        }
        let wdl = self.probe_wdl(pos, true)?;
        let plies = match wdl.abs() {
            WDL_DRAW => 0,
            WDL_WIN => self.zeroing(pos, wdl == WDL_WIN)?.max(1),
            _ => RULE + 1,
        };
        Some(wdl.signum() * plies)
    }

    /// The same for a win or a loss that stands, with 0 where the game is over.
    fn zeroing<V: Variant>(&self, pos: &mut Position<V>, wins: bool) -> Option<i32> {
        let moves = MoveList::new::<ALL>(pos);
        if let Some(plies) = self.own_zeroing(pos, &moves, wins)? {
            return Some(plies);
        }
        // The tables have it at the other side's turns.
        let mut scratch = V::Dirties::default();
        let mut best: Option<i32> = None;
        for &m in &moves {
            if zeroes(pos, m) {
                continue;
            }
            pos.make_move(m, &mut scratch);
            let counts = !wins || self.probe_wdl(pos, true) == Some(WDL_LOSS);
            let replies = MoveList::new::<ALL>(pos);
            let told = counts.then(|| self.own_zeroing(pos, &replies, !wins));
            pos.undo_move(m);
            if let Some(told) = told {
                let plies = 1 + told??;
                best = Some(match best {
                    Some(best) if wins => best.min(plies),
                    Some(best) => best.max(plies),
                    None => plies,
                });
            }
        }
        best
    }

    /// `zeroing` where a look at the moves finds it, or the position's own table
    /// has it. The inner one is None where that has it at the other side's turns.
    fn own_zeroing<V: Variant>(
        &self,
        pos: &mut Position<V>,
        moves: &MoveList,
        wins: bool,
    ) -> Option<Option<i32>> {
        if let Some(plies) = self.soon(pos, moves, wins)? {
            return Some(Some(plies));
        }
        let found = self.find(pos, DTZ)?;
        let side = found.table.dtz(found.to_move, wins);
        Some(side.map(|side| found.value(pos, side).into()))
    }

    /// `zeroing` where the winner, once it is to move, needs only one move for it,
    /// or in Antichess leaves only such moves. The tables don't tell these. The
    /// inner one is None for the others.
    fn soon<V: Variant>(
        &self,
        pos: &mut Position<V>,
        moves: &MoveList,
        wins: bool,
    ) -> Option<Option<i32>> {
        if moves.is_empty() || V::ATOMIC && !pos.has_king(pos.side_to_move()) {
            return Some(Some(0));
        }
        let mut scratch = V::Dirties::default();
        if !wins {
            let mut most = 1;
            for &m in moves {
                if zeroes(pos, m) {
                    continue;
                }
                pos.make_move(m, &mut scratch);
                let replies = MoveList::new::<ALL>(pos);
                let soon = self.soon(pos, &replies, true);
                pos.undo_move(m);
                let Some(plies) = soon? else {
                    return Some(None);
                };
                most = most.max(1 + plies);
            }
            return Some(Some(most));
        }
        for zeroing in [true, false] {
            for &m in moves {
                if zeroes(pos, m) != zeroing || V::ATOMIC && !zeroing && !pos.gives_check(m) {
                    continue;
                }
                pos.make_move(m, &mut scratch);
                let forced = zeroing || {
                    let replies = MoveList::new::<ALL>(pos);
                    let mut replies = replies.iter();
                    replies.all(|&m| V::ANTICHESS && zeroes(pos, m))
                };
                let wdl = forced.then(|| self.probe_wdl(pos, true));
                pos.undo_move(m);
                if let Some(wdl) = wdl
                    && wdl? == WDL_LOSS
                {
                    return Some(Some(if zeroing { 1 } else { soon::<V>() }));
                }
            }
        }
        Some(None)
    }

    /// The score of the quickest win or the slowest loss by the 50-move rule from
    /// the position's own count on, as a mate from the position itself. None if a
    /// table is missing.
    pub fn probe_by_rule<V: Variant>(&self, pos: &mut Position<V>) -> Option<Value> {
        let score = self.probe_dtw(pos)?;
        let left = RULE - pos.rule50_count();
        // No win is quicker by the rule.
        if score == VALUE_DRAW || plies_to_mate(score) <= left {
            return Some(score);
        }
        if left <= 0 {
            return Some(VALUE_DRAW);
        }
        let moves = MoveList::new::<ALL>(pos);
        // No table knows of a capture in passing, and Antichess's of none at all.
        let by_moves = |&m: &Move| m.type_of() == EN_PASSANT || V::ANTICHESS && pos.capture(m);
        if !moves.iter().any(by_moves)
            && let Some(told) = self.told_by_rule(pos, &moves, score, left)?
        {
            return Some(told);
        }

        let mut scratch = V::Dirties::default();
        let wins = score > VALUE_DRAW;
        let mut after = Vec::with_capacity(moves.len());
        for &m in &moves {
            pos.make_move(m, &mut scratch);
            let then = self.probe_dtw(pos);
            pos.undo_move(m);
            after.push((before_mate(then?), m));
        }
        if wins {
            // The moves that win the soonest without the rule come first, and the
            // others only for as long as they may be sooner by it.
            after.retain(|&(score, _)| score > VALUE_DRAW);
            after.sort_by_key(|&(score, _)| Reverse(score));
        }
        let mut best = if wins { VALUE_DRAW } else { -VALUE_INFINITE };
        for (score, m) in after {
            if wins && score <= best {
                break;
            }
            pos.make_move(m, &mut scratch);
            let then = self.probe_by_rule(pos);
            pos.undo_move(m);
            best = best.max(before_mate(then?));
        }
        Some(best)
    }

    /// The same for a win or a loss that takes more plies without the rule than are
    /// left. The inner one is None where it follows from the moves, as the tables
    /// have it at the other side's turns.
    fn told_by_rule<V: Variant>(
        &self,
        pos: &mut Position<V>,
        moves: &MoveList,
        score: Value,
        left: i32,
    ) -> Option<Option<Value>> {
        let wins = score > VALUE_DRAW;
        let found = self.find(pos, DTW50)?;
        let steps = found.table.dtw50(found.to_move, wins);
        let told = steps.is_some() || !found.table.has_wins(found.to_move, wins);
        // A draw shows by the plies to a capture or a pawn move, which are quick to
        // find at a table's own turns.
        if !told {
            let found = self.find(pos, DTZ)?;
            if found.table.dtz(found.to_move, wins).is_none() {
                return Some(None);
            }
        }
        let plies = self.probe_dtz(pos)?.abs();
        let spare = left - plies;
        if spare < 0 {
            return Some(Some(VALUE_DRAW));
        }
        if !told {
            return Some(None);
        }
        let Some(steps) = steps else {
            return Some(Some(score));
        };
        let mut known = Known {
            // The loser makes the last move in Antichess, and the winner in Atomic.
            dtw: (plies_to_mate(score) + i32::from(V::ATOMIC)) as u32 / 2,
            dtz: plies as u32,
            fits: (plies_to_mate(score) - plies) as u32,
            look: 0,
        };
        // Of a win that `dtz` leaves to the moves, these also tell how long it takes with
        // just as many plies left, if the rule can't matter once the count starts again.
        if plies <= soon::<V>() + i32::from(!wins) {
            let first = plies_to_mate(self.within(pos, moves, wins, plies)?);
            match first - plies_to_mate(score) {
                0 if first <= RULE => return Some(Some(score)),
                later if first <= RULE && later > 0 => known.look = later as u32 / 2,
                _ => (),
            }
        }
        let later = 2 * found.later(pos, steps, known, spare as u32) as i32;
        Some(Some(score - score.signum() * later))
    }

    /// The score of a win or a loss with these moves if no more than so many plies are
    /// left, by the scores of what the moves lead to once they start the count again. A
    /// draw if the winner can't do that in time.
    fn within<V: Variant>(
        &self,
        pos: &mut Position<V>,
        moves: &MoveList,
        wins: bool,
        left: i32,
    ) -> Option<Value> {
        if moves.is_empty() || V::ATOMIC && !pos.has_king(pos.side_to_move()) {
            return self.probe_dtw(pos);
        }
        if left == 0 {
            return Some(VALUE_DRAW);
        }
        let mut scratch = V::Dirties::default();
        let mut best = -VALUE_INFINITE;
        for &m in moves {
            let zeroing = zeroes(pos, m);
            // Any other move that wins with no ply left after it ends the game, which
            // takes a check in Atomic, and in Antichess it never does.
            if wins && left == 1 && !zeroing && !(V::ATOMIC && pos.gives_check(m)) {
                best = best.max(VALUE_DRAW);
                continue;
            }
            pos.make_move(m, &mut scratch);
            let then = if zeroing {
                self.probe_dtw(pos)
            } else {
                let replies = MoveList::new::<ALL>(pos);
                self.within(pos, &replies, !wins, left - 1)
            };
            pos.undo_move(m);
            best = best.max(before_mate(then?));
            if !wins && best == VALUE_DRAW {
                break;
            }
        }
        Some(best)
    }
}
