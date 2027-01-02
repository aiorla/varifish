//! The UCI loop: the commands varifish reads and how it answers them.
//!
//! A translation into Rust, modified for varifish in 2026, of Stockfish's
//! `uci.h`, `uci.cpp` and parts of `misc.cpp`: Stockfish, a UCI chess playing
//! engine derived from Glaurung 2.1, Copyright (C) 2004-2026 The Stockfish
//! developers (see AUTHORS), under the GNU General Public License, version 3
//! or later.

use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, Mutex};

use crate::benchmark::setup_bench;
use crate::engine::{CriticalError, Engine};
use crate::misc::{IStream, is_space, mul_add, now};
use crate::movegen::{ALL, MoveList};
use crate::perft::perft;
use crate::position::{Position, START_FEN, square_to_uci};
use crate::score::Score;
use crate::search::{InfoFull, InfoIteration, InfoShort, LimitsType};
use crate::thread::lock;
use crate::types::*;
use crate::variant::{Variant, VariantKind, with_variant};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The engine's name, version and authors, for `uci` and the greeting.
pub fn engine_info(to_uci: bool) -> String {
    format!(
        "varifish {VERSION}{}the varifish and Stockfish developers (see docs/AUTHORS)",
        if to_uci { "\nid author " } else { " by " }
    )
}

const HELP: &str = "\nvarifish is a chess engine for chess and its variants, translated from Stockfish.\
\nIt is released as free software licensed under the GNU GPLv3 License.\
\nvarifish is normally used with a graphical user interface (GUI) and implements\
\nthe Universal Chess Interface (UCI) protocol to communicate with a GUI, an API, etc.\
\nFor any further information, read the README.md and LICENSE files distributed along with this program.\n";

/// Where the engine writes, which the search threads share with the loop.
pub type Output = Arc<Mutex<dyn Write + Send>>;

/// Writes a message and a newline, flushed so the GUI sees it at once.
fn sync_println(out: &Output, message: &str) {
    let mut out = lock(out);
    // A GUI that stops reading also closes the input, which ends the loop.
    let _ = writeln!(out, "{message}");
    let _ = out.flush();
}

/// Writes each line of `s` that is not blank as an info string.
fn print_info_string(out: &Output, s: &str) {
    let mut out = lock(out);
    for line in s.split('\n') {
        if !line.bytes().all(is_space) {
            let _ = writeln!(out, "info string {line}");
        }
    }
    let _ = out.flush();
}

pub struct UciEngine {
    engine: Engine,
    out: Output,
    err: Output,
    current_cmd: String,
}

impl UciEngine {
    /// An engine answering on `out`, and reporting the bench on `err`.
    /// Network files are looked for in the working directory and in
    /// `binary_directory`.
    pub fn new(out: Output, err: Output, binary_directory: PathBuf) -> UciEngine {
        UciEngine::with_engine(out, err, Engine::new(binary_directory))
    }

    fn with_engine(out: Output, err: Output, engine: Engine) -> UciEngine {
        let mut uci = UciEngine {
            engine,
            out,
            err,
            current_cmd: String::new(),
        };
        uci.init_search_update_listeners();
        uci
    }

    fn init_search_update_listeners(&mut self) {
        let out = Arc::clone(&self.out);
        self.engine
            .set_on_iter(Arc::new(move |i: &InfoIteration| on_iter(&out, i)));
        let out = Arc::clone(&self.out);
        self.engine
            .set_on_update_no_moves(Arc::new(move |i: &InfoShort| on_update_no_moves(&out, i)));
        let out = Arc::clone(&self.out);
        self.engine
            .set_on_update_full(Arc::new(move |i: &InfoFull| on_update_full(&out, i)));
        self.engine.set_on_start(Arc::new(|| {}));
        let out = Arc::clone(&self.out);
        self.engine
            .set_on_bestmove(Arc::new(move |bm: &str, p: &str| on_bestmove(&out, bm, p)));
        let out = Arc::clone(&self.out);
        self.engine
            .set_on_verify_network(Arc::new(move |s: &str| print_info_string(&out, s)));
        let out = Arc::clone(&self.out);
        self.engine
            .set_on_info_string(Arc::new(move |s: &str| print_info_string(&out, s)));
    }

    /// Runs the command that `args` make, if any, or else the commands read
    /// from `input` until "quit" or its end, and returns the exit code once
    /// the search, if any, has finished.
    pub fn run(&mut self, args: &[String], mut input: impl BufRead) -> i32 {
        // The command-line arguments are one-shot
        let one_shot = !args.is_empty();
        let mut cmd: String = args.iter().map(|arg| format!("{arg} ")).collect();

        loop {
            if !one_shot {
                // Wait for an input or an end-of-file (EOF) indication
                cmd = read_line(&mut input).unwrap_or_else(|| "quit".to_string());
            }
            match self.execute(&cmd) {
                Err(CriticalError) => return 1,
                Ok(false) => break,
                Ok(true) if one_shot => break,
                Ok(true) => {}
            }
        }

        self.engine.wait_for_search_finished();
        0
    }

    /// Executes one command: Ok(false) after "quit".
    pub fn execute(&mut self, cmd: &str) -> Result<bool, CriticalError> {
        self.current_cmd = cmd.to_string();
        let mut is = IStream::new(cmd);
        let token = is.token().unwrap_or("");

        match token {
            "quit" => {
                self.engine.stop();
                return Ok(false);
            }
            "stop" => self.engine.stop(),

            // The GUI sends 'ponderhit' to tell that the user has played
            // the expected move. So, 'ponderhit' is sent if pondering was
            // done on the same move that the user has played. The search
            // should continue, but should also switch from pondering to the
            // normal search.
            "ponderhit" => self.engine.set_ponderhit(false),

            "uci" => {
                let info = format!("id name {}\n{}", engine_info(true), self.engine.options());
                self.send(&info);
                self.send("uciok");
            }
            "setoption" => self.setoption(&mut is),
            "go" => {
                // Send info strings after the go command is sent for old
                // GUIs and python-chess
                print_info_string(&self.out, &self.engine.numa_config_information_as_string());
                print_info_string(
                    &self.out,
                    &self.engine.thread_allocation_information_as_string(),
                );
                self.go(&mut is)?;
            }
            "position" => self.position(&mut is)?,
            "ucinewgame" => self.engine.search_clear(),
            "isready" => self.send("readyok"),

            // Add custom non-UCI commands, mainly for debugging purposes.
            "flip" => {
                if let Err(err) = self.engine.flip() {
                    return Err(self.critical_error(&err.0));
                }
            }
            "bench" => self.bench(&mut is)?,
            "d" => {
                let board = self.engine.visualize();
                self.send(&board);
            }
            "eval" => self.trace_eval()?,
            "export_net" => {
                // The path can contain spaces.
                let file = is.rest_of_line().map(PathBuf::from);
                let message = self.apply_idle(|engine| engine.save_network(file.as_deref()));
                self.send(&message);
            }
            "--help" | "help" | "--license" | "license" => self.send(HELP),
            _ if !token.is_empty() && !token.starts_with('#') => {
                self.send(&format!(
                    "Unknown command: '{cmd}'. Type help for more information."
                ));
            }
            _ => {}
        }
        Ok(true)
    }

    fn send(&self, message: &str) {
        sync_println(&self.out, message);
    }

    fn trace_eval(&mut self) -> Result<(), CriticalError> {
        let trace = self.engine.trace_eval()?;
        self.send(&trace);
        Ok(())
    }

    fn critical_error(&self, message: &str) -> CriticalError {
        let text = format!(
            "info string CRITICAL ERROR: Command `{}` failed. Reason: {message}\n",
            self.current_cmd
        );
        self.send(&text);
        CriticalError
    }

    fn parse_limits(&self, is: &mut IStream) -> Result<LimitsType, CriticalError> {
        let mut limits = LimitsType {
            start_time: now(), // The search starts as early as possible
            ..LimitsType::default()
        };

        while let Some(token) = is.token() {
            match token {
                // Needs to be the last command on the line
                "searchmoves" => {
                    while let Some(m) = is.token() {
                        limits.searchmoves.push(m.to_ascii_lowercase());
                    }
                    break;
                }
                "wtime" => read_into(is.read_i64(), &mut limits.time[WHITE.idx()]),
                "btime" => read_into(is.read_i64(), &mut limits.time[BLACK.idx()]),
                "winc" => read_into(is.read_i64(), &mut limits.inc[WHITE.idx()]),
                "binc" => read_into(is.read_i64(), &mut limits.inc[BLACK.idx()]),
                "movestogo" => read_into(is.read_i32(), &mut limits.movestogo),
                "depth" => read_into(is.read_i32(), &mut limits.depth),
                "nodes" => read_into(is.read_u64(), &mut limits.nodes),
                "movetime" => read_into(is.read_i64(), &mut limits.movetime),
                "mate" => read_into(is.read_i32(), &mut limits.mate),
                "perft" => read_into(is.read_i32(), &mut limits.perft),
                "infinite" => limits.infinite = 1,
                "ponder" => limits.ponder_mode = true,
                _ => {}
            }

            if is.fail() {
                return Err(self.critical_error(&format!("Invalid argument for '{token}'")));
            }
        }

        // Sanitize negative time values, zero for stm means no TM
        for t in limits.time.iter_mut().chain([&mut limits.movetime]) {
            if *t < 0 {
                *t = 1;
            }
        }

        Ok(limits)
    }

    fn go(&mut self, is: &mut IStream) -> Result<(), CriticalError> {
        let limits = self.parse_limits(is)?;

        if limits.perft != 0 {
            self.perft(&limits)?;
        } else {
            self.engine.go(limits)?;
        }
        Ok(())
    }

    fn bench(&mut self, args: &mut IStream) -> Result<(), CriticalError> {
        let mut nodes: u64 = 0;
        let mut cnt: u64 = 1;
        let nodes_searched = Arc::new(AtomicU64::new(0));

        {
            let out = Arc::clone(&self.out);
            let nodes_searched = Arc::clone(&nodes_searched);
            self.engine
                .set_on_update_full(Arc::new(move |i: &InfoFull| {
                    nodes_searched.store(i.nodes as u64, Relaxed);
                    on_update_full(&out, i);
                }));
        }

        let defaults = self.engine.variant().bench();
        let list = match setup_bench(defaults, &self.engine.fen(), args) {
            Ok(list) => list,
            Err(message) => {
                sync_println(&self.err, &message);
                return Err(CriticalError);
            }
        };

        let num = list
            .iter()
            .filter(|s| s.starts_with("go ") || s.starts_with("eval"))
            .count();

        let mut elapsed = now();

        for cmd in &list {
            let mut is = IStream::new(cmd);
            let token = is.token().unwrap_or("");

            if token == "go" || token == "eval" {
                let fen = self.engine.fen();
                sync_println(&self.err, &format!("\nPosition: {cnt}/{num} ({fen})"));
                cnt += 1;
                if token == "go" {
                    let limits = self.parse_limits(&mut is)?;

                    if limits.perft != 0 {
                        nodes_searched.store(self.perft(&limits)?, Relaxed);
                    } else {
                        self.engine.go(limits)?;
                        self.engine.wait_for_search_finished();
                    }

                    nodes += nodes_searched.swap(0, Relaxed);
                } else {
                    self.trace_eval()?;
                }
            } else if token == "setoption" {
                self.setoption(&mut is);
            } else if token == "position" {
                self.position(&mut is)?;
            } else if token == "ucinewgame" {
                self.engine.search_clear(); // search_clear may take a while
                elapsed = now();
            }
        }

        // Ensure positivity to avoid a 'divide by zero'
        let elapsed = (now() - elapsed + 1) as u64;

        sync_println(
            &self.err,
            &format!(
                "\n===========================\
                 \nTotal time (ms) : {elapsed}\
                 \nNodes searched  : {nodes}\
                 \nNodes/second    : {}",
                1000 * nodes / elapsed
            ),
        );

        // Reset the callback, which reports nodes to this bench
        let out = Arc::clone(&self.out);
        self.engine
            .set_on_update_full(Arc::new(move |i: &InfoFull| on_update_full(&out, i)));
        Ok(())
    }

    /// Applies a command that changes the engine once no search runs: a GUI
    /// that sends one while the engine searches stops the search.
    fn apply_idle<R>(&mut self, mutate: impl FnOnce(&mut Engine) -> R) -> R {
        self.engine.stop();
        self.engine.wait_for_search_finished();
        mutate(&mut self.engine)
    }

    fn setoption(&mut self, is: &mut IStream) {
        match self.apply_idle(|engine| engine.setoption(is)) {
            Ok(Some(info)) => print_info_string(&self.out, &info),
            Ok(None) => {}
            Err(message) => self.send(&message),
        }
    }

    /// Counts the leaves of the tree of legal moves of the variant played,
    /// as Stockfish does for chess, after checking its network, and as
    /// Atomic-Stockfish does for Atomic, without a network.
    fn perft(&mut self, limits: &LimitsType) -> Result<u64, CriticalError> {
        let variant = self.engine.variant();
        if variant == VariantKind::Chess {
            self.engine.verify_network()?;
        }

        let chess960 = self.engine.options().get("UCI_Chess960").as_bool();
        let fen = self.engine.fen();
        let out = &self.out;
        let on_root_move = |m, cnt| {
            sync_println(out, &format!("{}: {cnt}", move_to_uci(m, chess960)));
        };

        let result =
            with_variant!(variant, V => perft::<V>(&fen, limits.perft, chess960, on_root_move));

        match result {
            Ok(nodes) => {
                self.send(&format!("\nNodes searched: {nodes}\n"));
                Ok(nodes)
            }
            Err(err) => Err(self.critical_error(&err.0)),
        }
    }

    fn position(&mut self, is: &mut IStream) -> Result<(), CriticalError> {
        let mut fen = String::new();

        match is.token() {
            Some("startpos") => {
                fen += START_FEN;
                is.token(); // Consume the "moves" token, if any
            }
            Some("fen") => {
                while let Some(token) = is.token() {
                    if token == "moves" {
                        break;
                    }
                    fen += token;
                    fen.push(' ');
                }
            }
            _ => return Ok(()),
        }

        let moves: Vec<&str> = std::iter::from_fn(|| is.token()).collect();

        match self.engine.set_position(&fen, &moves) {
            Ok(()) => Ok(()),
            Err(err) => Err(self.critical_error(&err.0)),
        }
    }
}

/// Stores a number read from a stream, unless reading could not start, as
/// `>>` does.
fn read_into<T>(value: Option<T>, field: &mut T) {
    if let Some(value) = value {
        *field = value;
    }
}

/// The next line of `input` without its newline, or None at its end.
fn read_line(input: &mut impl BufRead) -> Option<String> {
    let mut line = Vec::new();
    match input.read_until(b'\n', &mut line) {
        Ok(0) | Err(_) => None,
        Ok(_) => {
            if line.last() == Some(&b'\n') {
                line.pop();
            }
            Some(String::from_utf8_lossy(&line).into_owned())
        }
    }
}

/// The win rate model's polynomials p_a and p_b of the material over 58,
/// highest power first: chess's are Stockfish's, fitted on fishtest's games.
const WIN_RATE_CHESS: ([f64; 4], [f64; 4]) = (
    [-142.72052667, 372.35176398, -340.71073572, 415.23490212],
    [5.93832785, 15.61267078, -30.57816876, 69.63866711],
);

/// Atomic's model was fitted on 57,818 long games with the networks since
/// atomic-dc08d904010e. It expects the mover to win half the games at a
/// value of 390 on a full board, 423 at material 58 and 605 at 17.
const WIN_RATE_ATOMIC: ([f64; 4], [f64; 4]) = (
    [-257.62778381, 830.61341166, -975.54466891, 826.04698222],
    [-93.39532579, 249.46227739, -192.41359033, 142.35944301],
);

/// The parameters a and b of the win rate model for the material on the
/// board.
fn win_rate_params<V: Variant>(pos: &Position<V>) -> (f64, f64) {
    let material = pos.count_both(PAWN)
        + 3 * pos.count_both(KNIGHT)
        + 3 * pos.count_both(BISHOP)
        + 5 * pos.count_both(ROOK)
        + 9 * pos.count_both(QUEEN);

    // The fitted model only uses data for material counts in [17, 78], and
    // is anchored at count 58.
    let m = f64::from(material.clamp(17, 78)) / 58.0;

    // Return a = p_a(material) and b = p_b(material), see
    // github.com/official-stockfish/WDL_model
    let (a, b) = if V::ATOMIC {
        WIN_RATE_ATOMIC
    } else {
        WIN_RATE_CHESS
    };

    let p = |c: [f64; 4]| mul_add(mul_add(mul_add(c[0], m, c[1]), m, c[2]), m, c[3]);

    (p(a), p(b))
}

/// The win rate model is 1 / (1 + exp((a - eval) / b)), where a =
/// p_a(material) and b = p_b(material). It fits the LTC fishtest statistics
/// rather accurately, and Atomic's those of our own tests.
fn win_rate_model(v: Value, pos: &Position<impl Variant>) -> i32 {
    let (a, b) = win_rate_params(pos);

    // Return the win rate in per mille units, rounded to the nearest
    // integer.
    (0.5 + 1000.0 / (1.0 + ((a - f64::from(v)) / b).exp())) as i32
}

/// A score as UCI reports it: "mate" and the moves to mate, or "cp" and
/// centipawns, where tablebase wins and losses are 20000 less their plies.
pub fn format_score(s: &Score) -> String {
    const TB_CP: i32 = 20000;
    match *s {
        Score::Mate { plies } => {
            // Moves, rounded away from zero: a side to move is mated at an
            // even ply in chess, but loses at an odd one in Antichess, when
            // the opponent is left without a move.
            let m = (if plies > 0 { plies + 1 } else { plies - 1 }) / 2;
            format!("mate {m}")
        }
        Score::Tablebase { plies, win } => {
            format!("cp {}", (if win { TB_CP } else { -TB_CP }) - plies)
        }
        Score::InternalUnits { value } => format!("cp {value}"),
    }
}

/// Turns a Value to an integer centipawn number, without treatment of mate
/// and similar special scores.
pub fn to_cp<V: Variant>(v: Value, pos: &Position<V>) -> i32 {
    // In general, the score can be defined via the WDL as
    // (log(1/L - 1) - log(1/W - 1)) / (log(1/L - 1) + log(1/W - 1)).
    // Based on our win_rate_model, this simply yields v / a.

    let (a, _) = win_rate_params(pos);

    (f64::from(100 * v) / a).round() as i32
}

/// The win, draw and loss chances of a value, in per mille, by the variant's
/// win rate model.
pub fn wdl<V: Variant>(v: Value, pos: &Position<V>) -> String {
    let wdl_w = win_rate_model(v, pos);
    let wdl_l = win_rate_model(-v, pos);
    let wdl_d = 1000 - wdl_w - wdl_l;
    format!("{wdl_w} {wdl_d} {wdl_l}")
}

/// A move in UCI notation, where castling is the king's move to its square,
/// except in Chess960, where it captures its own rook.
pub fn move_to_uci(m: Move, chess960: bool) -> String {
    if m == Move::none() {
        return "(none)".to_string();
    }

    if m == Move::null() {
        return "0000".to_string();
    }

    if m.is_drop() {
        let ch = b" PNBRQK"[m.dropped_piece_type().idx()] as char;
        return format!("{ch}@{}", square_to_uci(m.to_sq()));
    }

    let from = m.from_sq();
    let mut to = m.to_sq();

    if m.type_of() == CASTLING && !chess960 {
        to = Square::new(if to > from { FILE_G } else { FILE_C }, from.rank());
    }

    let mut s = square_to_uci(from) + &square_to_uci(to);

    if m.type_of() == PROMOTION {
        s.push(b" pnbrqk"[m.promotion_type().idx()] as char);
    } else if m.is_king_promotion() {
        s.push('k');
    }

    s
}

/// The legal move written `s` in UCI notation, in any case, or
/// `Move::none()`.
pub fn to_move<V: Variant>(pos: &Position<V>, s: &str) -> Move {
    MoveList::new::<ALL>(pos)
        .iter()
        .copied()
        .find(|&m| move_to_uci(m, pos.is_chess960()).eq_ignore_ascii_case(s))
        .unwrap_or(Move::none())
}

fn on_update_no_moves(out: &Output, info: &InfoShort) {
    sync_println(
        out,
        &format!(
            "info depth {} score {}",
            info.depth,
            format_score(&info.score)
        ),
    );
}

fn on_update_full(out: &Output, info: &InfoFull) {
    let mut s = format!(
        "info depth {} seldepth {} multipv {} score {}",
        info.depth,
        info.sel_depth,
        info.multi_pv,
        format_score(&info.score)
    );

    if !info.bound.is_empty() {
        s += " ";
        s += info.bound;
    }

    // The search reports the WDL only when UCI_ShowWDL is set.
    if !info.wdl.is_empty() {
        s += " wdl ";
        s += info.wdl;
    }

    s += &format!(
        " nodes {} nps {} hashfull {} tbhits {} time {} pv {}",
        info.nodes, info.nps, info.hashfull, info.tb_hits, info.time_ms, info.pv
    );

    sync_println(out, &s);
}

fn on_iter(out: &Output, info: &InfoIteration) {
    sync_println(
        out,
        &format!(
            "info depth {} currmove {} currmovenumber {}",
            info.depth, info.currmove, info.currmovenumber
        ),
    );
}

fn on_bestmove(out: &Output, bestmove: &str, ponder: &str) {
    if ponder.is_empty() {
        sync_println(out, &format!("bestmove {bestmove}"));
    } else {
        sync_println(out, &format!("bestmove {bestmove} ponder {ponder}"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{MAX_HASH_MB, available_processors};
    use crate::memory::LargePageBox;
    use crate::nnue::architecture::RAW_LAYER_STACKS;
    use crate::nnue::atomic::AtomicNetwork;
    use crate::nnue::eval_file::{EmbeddedNetwork, EvalFile, Networks};
    use crate::nnue::network::Network as ChessNetwork;
    use crate::variant::{Atomic, Chess};
    use crate::varibases::reader::Kind;

    type Buffer = Arc<Mutex<Vec<u8>>>;

    fn text(buffer: &Buffer) -> String {
        String::from_utf8(lock(buffer).clone()).unwrap()
    }

    /// An engine without a network, and its output and error output.
    fn engine() -> (UciEngine, Buffer, Buffer) {
        let out = Buffer::default();
        let err = Buffer::default();
        let engine = UciEngine::new(out.clone(), err.clone(), PathBuf::from("no such directory"));
        (engine, out, err)
    }

    /// An engine with networks of zeros, and its output and error output.
    /// Atomic's stores 4 layer stacks, the others falling back to the
    /// first.
    fn engine_with_network() -> (UciEngine, Buffer, Buffer) {
        engine_with_atomic_network(AtomicNetwork::zeroed_with_stacks(4))
    }

    /// An engine with chess's network of zeros, which stores every layer
    /// stack, and the Atomic network given.
    fn engine_with_atomic_network(
        atomic: LargePageBox<AtomicNetwork>,
    ) -> (UciEngine, Buffer, Buffer) {
        let (mut engine, out, err) = engine();
        engine.engine.set_networks(Networks {
            chess: EvalFile::with_network(ChessNetwork::zeroed_with_stacks(RAW_LAYER_STACKS)),
            atomic: EvalFile::with_network(atomic),
            threecheck: EvalFile::default(),
            crazyhouse: EvalFile::default(),
            antichess: EvalFile::default(),
        });
        (engine, out, err)
    }

    /// The exit code and the output of an engine with a network of zeros.
    fn run(input: &str) -> (i32, String) {
        run_with(engine_with_network(), input)
    }

    /// The exit code and the output of an engine.
    fn run_with((mut engine, out, _): (UciEngine, Buffer, Buffer), input: &str) -> (i32, String) {
        let code = engine.run(&[], input.as_bytes());
        drop(engine);
        (code, text(&out))
    }

    /// The output of commands run one at a time, each search to its end.
    fn search(commands: &[&str]) -> String {
        search_with(engine_with_network(), commands)
    }

    /// The output of commands run one at a time by an engine, each search to
    /// its end.
    fn search_with((mut engine, out, _): (UciEngine, Buffer, Buffer), commands: &[&str]) -> String {
        for cmd in commands {
            assert!(matches!(engine.execute(cmd), Ok(true)), "{cmd}");
            engine.engine.wait_for_search_finished();
        }
        drop(engine);
        text(&out)
    }

    /// What `go` reports before it searches.
    fn go_info(threads: usize) -> String {
        format!(
            "info string Available processors: {}\ninfo string Using {threads} thread{}\n",
            available_processors(),
            if threads > 1 { "s" } else { "" }
        )
    }

    /// Where the network lives: shared between processes on Linux.
    #[cfg(target_os = "linux")]
    macro_rules! replica {
        () => {
            "info string Network replica 1: Shared memory.\n"
        };
    }
    #[cfg(not(target_os = "linux"))]
    macro_rules! replica {
        () => {
            "info string Network replica 1: Local memory.\n"
        };
    }

    const NETWORK_INFO: &str = concat!(
        "info string NNUE evaluation using chess-36f9fbc7c134.nnue \
         (141MiB, (131952, 1024, 32, 32, 1))\n",
        replica!()
    );

    #[test]
    fn uci_lists_the_options() {
        let (code, out) = run("uci\nisready\n");
        assert_eq!(code, 0);
        let max_threads = 1024.max(4 * crate::misc::get_hardware_concurrency());
        assert_eq!(
            out,
            format!(
                "id name varifish {VERSION}\nid author the varifish and Stockfish developers \
                 (see docs/AUTHORS)\n\n\
                 option name Threads type spin default 1 min 1 max {max_threads}\n\
                 option name Hash type spin default 16 min 1 max {MAX_HASH_MB}\n\
                 option name Clear Hash type button\n\
                 option name Ponder type check default false\n\
                 option name MultiPV type spin default 1 min 1 max 256\n\
                 option name Skill Level type spin default 20 min 0 max 20\n\
                 option name Move Overhead type spin default 10 min 0 max 5000\n\
                 option name nodestime type spin default 0 min 0 max 10000\n\
                 option name UCI_Chess960 type check default false\n\
                 option name UCI_Variant type combo default chess var chess var atomic var 3check var crazyhouse var antichess\n\
                 option name UCI_LimitStrength type check default false\n\
                 option name UCI_Elo type spin default 1320 min 1320 max 3190\n\
                 option name UCI_ShowWDL type check default false\n\
                 option name SyzygyPath type string default <empty>\n\
                 option name SyzygyProbeDepth type spin default 1 min 1 max 100\n\
                 option name Syzygy50MoveRule type check default true\n\
                 option name SyzygyProbeLimit type spin default 7 min 0 max 7\n\
                 option name Use NNUE type combo default true var true var pure\n\
                 option name EvalFile type string default <empty>\nuciok\n\
                 readyok\n"
            )
        );
    }

    #[test]
    fn perft_divides_the_root_moves() {
        let (code, out) = run("position startpos moves e2e4 e7e5\ngo perft 1\nquit\nisready\n");
        assert_eq!(code, 0);
        assert!(
            out.starts_with(&format!("{}{NETWORK_INFO}a2a3: 1\nb2b3: 1\n", go_info(1))),
            "{out}"
        );
        assert!(out.ends_with("e1e2: 1\n\nNodes searched: 29\n\n"), "{out}");
    }

    #[test]
    fn castling_is_written_as_the_king_moves_except_in_chess960() {
        let fen = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1";
        let (_, out) = run(&format!("position fen {fen}\ngo perft 1\n"));
        assert!(out.contains("e1g1: 1\ne1c1: 1\n"), "{out}");

        // White castles kingside, after which its rook on f1 stops Black
        // castling kingside.
        let (_, out) = run(&format!(
            "setoption name UCI_Chess960 value true\nposition fen {fen}\ngo perft 1\n\
             position fen {fen} moves E1H1\ngo perft 1\n"
        ));
        assert!(out.contains("e1h1: 1\ne1a1: 1\n"), "{out}");
        assert!(out.contains("e8a8: 1\n") && !out.contains("e8h8"), "{out}");
    }

    #[test]
    fn critical_errors_end_the_loop() {
        let (code, out) = run("position startpos moves e2e5\nisready\n");
        assert_eq!(code, 1);
        assert_eq!(
            out,
            "info string CRITICAL ERROR: Command `position startpos moves e2e5` failed. \
             Reason: Illegal move: e2e5\n\n"
        );

        let (code, out) = run("go perft\n");
        assert_eq!(code, 1);
        assert!(
            out.contains("Reason: Invalid argument for 'perft'"),
            "{out}"
        );

        let (code, out) = run("position fen 8/8/8/8/8/8/8/8 w - - 0 1\n");
        assert_eq!(code, 1);
        assert!(out.contains("Reason: Unsupported position. Incorrect number of kings."));
    }

    #[test]
    fn unknown_commands_and_comments() {
        let (_, out) = run("hello world\n# a comment\n\nsetoption name Foo value 1\n");
        assert_eq!(
            out,
            "Unknown command: 'hello world'. Type help for more information.\n\
             No such option: Foo\n"
        );
    }

    #[test]
    fn command_line_arguments_run_one_command() {
        let (mut engine, out, _) = engine_with_network();
        let args = ["go".to_string(), "perft".to_string(), "2".to_string()];
        assert_eq!(engine.run(&args, "isready\n".as_bytes()), 0);
        let out = text(&out);
        assert!(out.ends_with("\nNodes searched: 400\n\n"), "{out}");
    }

    #[test]
    fn searches_check_the_network_first() {
        let (code, out) = run("go perft 1\n");
        assert_eq!(code, 0);
        assert!(
            out.starts_with(&format!("{}{NETWORK_INFO}a2a3: 1\n", go_info(1))),
            "{out}"
        );

        let (mut engine, out, _) = engine();
        let code = engine.run(&[], "isready\ngo depth 1\nisready\n".as_bytes());
        assert_eq!(code, 1);
        assert_eq!(
            text(&out),
            format!(
                "readyok\n{}\
                 info string ERROR: Network evaluation parameters compatible with the engine \
                 must be available.\n\
                 info string ERROR: The network file chess-36f9fbc7c134.nnue was not loaded \
                 successfully.\n\
                 info string ERROR: The UCI option EvalFile might need to specify the full \
                 path, including the directory name, to the network file.\n\
                 info string ERROR: The default net can be downloaded from: \
                 https://github.com/aiorla/varifish/releases/download/networks/chess-36f9fbc7c134.nnue\n\
                 info string ERROR: The engine will be terminated now.\n",
                go_info(1)
            )
        );
    }

    #[test]
    fn a_network_that_does_not_load_leaves_the_one_loaded() {
        let (code, out) = run("setoption name EvalFile value no-such.nnue\neval\n");
        assert_eq!(code, 1);
        assert!(
            out.contains("ERROR: The network file no-such.nnue was not loaded successfully."),
            "{out}"
        );

        let (code, out) = run("setoption name EvalFile value no-such.nnue\n\
             setoption name EvalFile value <empty>\ngo perft 1\n");
        assert_eq!(code, 0);
        assert!(
            out.starts_with(&format!("{}{NETWORK_INFO}", go_info(1))),
            "{out}"
        );
    }

    #[test]
    fn eval_traces_the_evaluation() {
        let (code, out) = run("eval\n");
        assert_eq!(code, 0);
        // The start's stack: 32 pieces, both queens, pawns on both halves
        // and officers.
        let buckets: String = (0..RAW_LAYER_STACKS)
            .map(|b| {
                let used = if b == ((7 * 4 + 3) * 3) * 2 + 1 {
                    " <-- this bucket is used"
                } else {
                    ""
                };
                format!("|  {b:<10}|     0.00   |{used}\n")
            })
            .collect();
        assert_eq!(
            out,
            format!(
                "{NETWORK_INFO}\n\nNNUE network contributions (Normalized, White to move)\n\
                 +------------+------------+\n\
                 |   Bucket   | Evaluation |\n\
                 +------------+------------+\n\
                 {buckets}\
                 +------------+------------+\n\n\
                 NNUE evaluation          +0 (side to move, internal units)\n\
                 NNUE evaluation        +0.00 (white side)\n\
                 Final evaluation      +0.00 (white side) [with scaled NNUE, ...]\n\n"
            )
        );

        let (_, out) = run("position startpos moves f2f3 e7e5 g2g4 d8h4\neval\n");
        assert_eq!(
            out,
            format!("{NETWORK_INFO}\nFinal evaluation: none (in check)\n")
        );
    }

    #[test]
    fn export_net_needs_a_network() {
        let (mut engine, out, _) = engine();
        assert_eq!(engine.run(&[], "export_net\n".as_bytes()), 0);
        assert_eq!(
            text(&out),
            "Failed to export a net. No network file is currently loaded. \
             Please load a network file first.\n"
        );
    }

    #[test]
    fn node_limits_hold_from_the_start_of_each_search() {
        // The search before must not delay the first check.
        let out = search(&[
            "position startpos",
            "go depth 5",
            "position startpos moves e2e4 c7c5 g1f3",
            "go nodes 1",
        ]);
        let second = out.split("bestmove ").nth(1).unwrap();
        let nodes = second.split(" nodes ").nth(1).unwrap();
        let nodes: u64 = nodes.split(' ').next().unwrap().parse().unwrap();
        assert!(nodes < 10, "{out}");
    }

    /// The search ends with the iteration that reaches movetime, however few
    /// nodes the next ones take. A bare king's moves take one each.
    #[test]
    fn movetime_holds_after_every_iteration() {
        let out = search(&[
            "setoption name nodestime value 1",
            "ucinewgame",
            "position startpos",
            "go movetime 100",
        ]);
        let mut nodes = Vec::new();
        for info in out.split(" nodes ").skip(1) {
            nodes.push(info.split(' ').next().unwrap().parse::<u64>().unwrap());
        }
        nodes.dedup();
        let (last, before) = nodes.split_last().unwrap();
        assert!(*last >= 100 && before.iter().all(|&n| n < 100), "{out}");
    }

    /// The info lines and the best move of a search's output.
    fn output_lines(out: &str) -> Vec<&str> {
        out.lines()
            .filter(|line| !line.starts_with("info string"))
            .collect()
    }

    #[test]
    fn searches_report_each_depth_and_the_best_move() {
        let out = search(&["position startpos", "go depth 4"]);
        let lines = output_lines(&out);
        assert_eq!(lines.len(), 5, "{out}");
        for (depth, line) in lines[..4].iter().enumerate() {
            let prefix = format!("info depth {} seldepth ", depth + 1);
            assert!(line.starts_with(&prefix), "{out}");
            assert!(line.contains(" multipv 1 score cp "), "{out}");
            assert!(line.contains(" hashfull "), "{out}");
            assert!(line.contains(" tbhits 0 time "), "{out}");
        }
        let pv = lines[3].split(" pv ").nth(1).unwrap();
        let bestmove = lines[4].strip_prefix("bestmove ").unwrap();
        assert!(bestmove.starts_with(pv.split(' ').next().unwrap()), "{out}");
    }

    #[test]
    fn searches_find_mates() {
        // Scholar's mate, which Qxf7 gives.
        let fen = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4";
        let out = search(&[&format!("position fen {fen}"), "go depth 3"]);
        let lines = output_lines(&out);
        assert!(lines[2].contains(" score mate 1 "), "{out}");
        assert!(lines[2].ends_with(" pv h5f7"), "{out}");
        assert_eq!(*lines.last().unwrap(), "bestmove h5f7", "{out}");

        // Black to move is mated, or stalemated.
        let out = search(&["position startpos moves f2f3 e7e5 g2g4 d8h4", "go depth 3"]);
        assert_eq!(
            output_lines(&out),
            ["info depth 0 score mate 0", "bestmove (none)"]
        );
        let out = search(&["position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", "go depth 3"]);
        assert_eq!(
            output_lines(&out),
            ["info depth 0 score cp 0", "bestmove (none)"]
        );
    }

    #[test]
    fn searchmoves_restrict_the_root_moves() {
        let out = search(&["position startpos", "go depth 3 searchmoves a2a3 H2H4"]);
        let bestmove = *output_lines(&out).last().unwrap();
        assert!(
            bestmove.starts_with("bestmove a2a3") || bestmove.starts_with("bestmove h2h4"),
            "{out}"
        );
    }

    #[test]
    fn multipv_reports_each_line() {
        let out = search(&[
            "setoption name MultiPV value 3",
            "setoption name UCI_ShowWDL value true",
            "go depth 2",
        ]);
        let lines = output_lines(&out);
        assert_eq!(lines.len(), 7, "{out}");
        for (i, line) in lines[3..6].iter().enumerate() {
            assert!(
                line.starts_with("info depth 2 seldepth ")
                    && line.contains(&format!(" multipv {} score cp ", i + 1))
                    && line.contains(" wdl "),
                "{out}"
            );
        }
    }

    #[test]
    fn multipv_is_limited_to_legal_moves_and_leads_with_bestmove() {
        let out = search(&[
            "setoption name MultiPV value 30",
            "position startpos",
            "go depth 1",
        ]);
        let lines = output_lines(&out);
        assert_eq!(lines.len(), 21, "{out}");
        let mut moves = std::collections::BTreeSet::new();
        for (i, line) in lines[..20].iter().enumerate() {
            assert!(line.contains(&format!(" multipv {} ", i + 1)), "{line}");
            let first = line
                .split_once(" pv ")
                .unwrap()
                .1
                .split_whitespace()
                .next()
                .unwrap();
            assert!(moves.insert(first), "{line}");
        }
        let first = lines[0]
            .split_once(" pv ")
            .unwrap()
            .1
            .split_whitespace()
            .next();
        assert_eq!(lines[20].split_whitespace().nth(1), first, "{out}");
    }

    #[test]
    fn idle_stop_and_stopping_a_ponder_search_keep_uci_responsive() {
        let (mut engine, out, _) = engine_with_network();
        for cmd in [
            "stop",
            "isready",
            "position startpos",
            "go ponder depth 1",
            "stop",
        ] {
            assert!(engine.execute(cmd).unwrap());
        }
        engine.engine.wait_for_search_finished();
        assert!(engine.execute("isready").unwrap());
        let out = text(&out);
        assert_eq!(out.lines().filter(|s| *s == "readyok").count(), 2, "{out}");
        assert_eq!(
            out.lines().filter(|s| s.starts_with("bestmove ")).count(),
            1,
            "{out}"
        );
        assert!(!out.contains("bestmove (none)"), "{out}");
    }

    #[test]
    fn a_new_game_and_repeated_options_clear_a_used_hash() {
        let (mut engine, _, _) = engine_with_network();
        assert!(engine.execute("setoption name Hash value 1").unwrap());
        assert!(engine.execute("position startpos").unwrap());
        for reset in [
            "ucinewgame",
            "setoption name Hash value 1",
            "setoption name Threads value 1",
            "setoption name Clear Hash",
        ] {
            assert!(engine.execute(reset).unwrap());
            assert!(engine.execute("go nodes 5000").unwrap());
            engine.engine.wait_for_search_finished();
            assert!(engine.engine.get_hashfull(0) > 0);
            assert!(engine.execute(reset).unwrap());
            assert_eq!(engine.engine.get_hashfull(0), 0, "{reset}");
        }
    }

    #[test]
    fn helper_threads_search_too() {
        let out = search(&["setoption name Threads value 3", "go depth 5"]);
        assert!(out.starts_with("info string Using 3 threads\n"), "{out}");
        assert!(out.contains(&go_info(3)), "{out}");
        assert!(
            output_lines(&out).last().unwrap().starts_with("bestmove "),
            "{out}"
        );
    }

    #[test]
    fn immediate_stop_keeps_a_move_in_each_reported_pv() {
        let (mut engine, out, _) = engine_with_network();
        for command in [
            "setoption name MultiPV value 218",
            "position fen r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 10",
            "go infinite",
            "stop",
        ] {
            assert!(matches!(engine.execute(command), Ok(true)));
        }
        engine.engine.wait_for_search_finished();
        let out = text(&out);
        let mut lines = out
            .lines()
            .filter(|s| s.starts_with("info depth ") && s.contains(" pv"))
            .peekable();
        assert!(lines.peek().is_some(), "{out}");
        for line in lines {
            assert!(
                line.split_once(" pv")
                    .is_some_and(|(_, pv)| !pv.trim().is_empty()),
                "{line}"
            );
        }
        assert!(out.contains("\nbestmove "), "{out}");
    }

    #[test]
    fn stalemate_waits_for_stop_or_ponderhit() {
        use std::sync::mpsc::{self, RecvTimeoutError};
        use std::time::Duration;

        for (go, release) in [("go infinite", "stop"), ("go ponder", "ponderhit")] {
            let (mut engine, _, _) = engine_with_network();
            let (info, ready) = mpsc::channel();
            let (best, moves) = mpsc::channel();
            engine
                .engine
                .set_on_update_no_moves(Arc::new(move |_| info.send(()).unwrap()));
            engine
                .engine
                .set_on_bestmove(Arc::new(move |mv, _| best.send(mv.to_owned()).unwrap()));
            engine
                .execute("position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
                .unwrap();
            engine.execute(go).unwrap();
            // Wait for the worker to report the result before checking silence.
            ready.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(
                moves.recv_timeout(Duration::from_millis(25)),
                Err(RecvTimeoutError::Timeout),
                "{go}"
            );
            engine.execute(release).unwrap();
            let result = moves.recv_timeout(Duration::from_secs(5));
            engine.engine.stop();
            assert_eq!(result.unwrap(), "(none)", "{go}");
        }
    }

    #[test]
    fn stop_ends_an_infinite_search() {
        let (mut engine, out, _) = engine_with_network();
        assert!(matches!(engine.execute("go infinite"), Ok(true)));
        while !text(&out).contains("info depth 2 ") {
            std::thread::yield_now();
        }
        assert!(!text(&out).contains("bestmove"));
        assert!(matches!(engine.execute("stop"), Ok(true)));
        engine.engine.wait_for_search_finished();
        assert!(text(&out).ends_with('\n') && text(&out).contains("\nbestmove "));
    }

    #[test]
    fn quit_stops_the_search_and_waits_for_its_best_move() {
        let (code, out) = run("go infinite\nquit\n");
        assert_eq!(code, 0);
        assert!(
            output_lines(&out).last().unwrap().starts_with("bestmove "),
            "{out}"
        );
    }

    #[test]
    fn bench_reports_the_positions_and_the_nodes() {
        let (mut engine, out, err) = engine_with_network();
        assert!(matches!(engine.execute("bench 16 1 3"), Ok(true)));
        let err = text(&err);
        assert!(err.starts_with(
            "\nPosition: 1/51 (rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1)\n"
        ));
        assert!(err.contains(
            "\nPosition: 51/51 (nqbnrkrb/pppppppp/8/8/8/8/PPPPPPPP/NQBNRKRB w GEge - 0 1)\n"
        ));
        assert_eq!(text(&out).matches("bestmove").count(), 51);

        // The nodes are those of each search's last line.
        let nodes: u64 = text(&out)
            .split("\nbestmove")
            .filter_map(|search| {
                let last = search.lines().rfind(|l| l.starts_with("info depth"))?;
                last.split(" nodes ")
                    .nth(1)?
                    .split(' ')
                    .next()?
                    .parse::<u64>()
                    .ok()
            })
            .sum();
        assert!(
            err.contains(&format!("\nNodes searched  : {nodes}\n")),
            "{err}"
        );
    }

    const ATOMIC: &str = "setoption name UCI_Variant value atomic\n";

    const ATOMIC_NETWORK_INFO: &str = concat!(
        "info string NNUE evaluation using Atomic \
         FullThreats+PP_3Wide+K32H3 SFNNv20 \
         atomic-73d9477660ed.nnue (135MiB, (131952, 1024, 32, 32, 1))\n",
        replica!()
    );

    #[test]
    fn atomic_perft_needs_no_network() {
        let (mut engine, out, _) = engine();
        let input = format!("{ATOMIC}position startpos moves e2e4 d7d5\ngo perft 1\n");
        assert_eq!(engine.run(&[], input.as_bytes()), 0);
        let out = text(&out);
        // Captures come first.
        assert!(
            out.starts_with(&format!("{}e4d5: 1\na2a3: 1\n", go_info(1))),
            "{out}"
        );
        assert!(
            out.ends_with("\ne1e2: 1\n\nNodes searched: 31\n\n"),
            "{out}"
        );
    }

    #[test]
    fn atomic_searches_check_its_network_first() {
        let (mut uci, out, _) = engine();
        let input = format!("{ATOMIC}go depth 1\n");
        assert_eq!(uci.run(&[], input.as_bytes()), 1);
        assert_eq!(
            text(&out),
            format!(
                "{}\
                 info string ERROR: Network evaluation parameters compatible with the engine \
                 must be available.\n\
                 info string ERROR: The network file atomic-73d9477660ed.nnue was not loaded \
                 successfully.\n\
                 info string ERROR: The UCI option EvalFile might need to specify the full \
                 path, including the directory name, to the network file.\n\
                 info string ERROR: The default net can be downloaded from: \
                 https://github.com/aiorla/varifish/releases/download/networks/atomic-73d9477660ed.nnue\n\
                 info string ERROR: The engine will be terminated now.\n",
                go_info(1)
            )
        );
    }

    #[test]
    fn atomic_searches_explode_the_king() {
        // The queen explodes the king by taking the pawn next to it.
        let fen = "k7/1p6/8/8/8/8/8/4K2Q w - - 0 1";
        let out = search(&[ATOMIC.trim(), &format!("position fen {fen}"), "go depth 3"]);
        let lines = output_lines(&out);
        assert!(lines[2].contains(" score mate 1 "), "{out}");
        assert!(lines[2].ends_with(" pv h1b7"), "{out}");
        assert_eq!(*lines.last().unwrap(), "bestmove h1b7", "{out}");

        // Black, whose king has exploded, has lost, and no search starts.
        let out = search(&[
            ATOMIC.trim(),
            &format!("position fen {fen} moves h1b7"),
            "go depth 3",
        ]);
        assert_eq!(
            output_lines(&out),
            ["info depth 0 score mate 0", "bestmove (none)"]
        );

        // Atomic's scores go by its own win rate model, with its WDL.
        let out = search(&[
            ATOMIC.trim(),
            "setoption name UCI_ShowWDL value true",
            "go depth 3",
        ]);
        assert!(
            output_lines(&out)
                .iter()
                .any(|line| line.starts_with("info depth 3 ") && line.contains(" wdl ")),
            "{out}"
        );
    }

    #[test]
    fn atomic_principal_variations_end_with_the_explosion() {
        // White's reply explodes the black king below the root: in qsearch
        // at depth 1, in the main search at depth 2. Atomic-Stockfish's
        // cases: en passant, a capture that promotes, and a pinned bishop.
        let cases = [
            ("8/2kp4/8/4P3/8/8/8/K7 b - - 0 1", "d7d5", "e5d6"),
            ("6k1/6Pr/8/8/8/8/8/K7 b - - 0 1", "h7h8", "g7h8q"),
            ("1r4k1/7r/8/8/8/8/1B6/1K6 b - - 0 1", "h7h8", "b2h8"),
        ];
        for (fen, m, explosion) in cases {
            for depth in [1, 2] {
                let out = search(&[
                    ATOMIC.trim(),
                    &format!("position fen {fen}"),
                    &format!("go depth {depth} searchmoves {m}"),
                ]);
                let lines = output_lines(&out);
                let last = lines[lines.len() - 2];
                assert!(last.contains(" score mate -1 "), "{out}");
                assert!(last.ends_with(&format!(" pv {m} {explosion}")), "{out}");
            }
        }
    }

    #[test]
    fn atomic_evaluates_with_a_network_in_stockfish_design() {
        let (code, out) = run(&format!("{ATOMIC}eval\n"));
        assert_eq!(code, 0);
        // All 32 pieces and both queens: a raw stack the file does not
        // store, which falls back to the first.
        let buckets: String = (0..4)
            .map(|b| {
                let used = if b == 0 {
                    " <-- this bucket is used"
                } else {
                    ""
                };
                format!("|  {b:<10}|     0.00   |{used}\n")
            })
            .collect();
        assert_eq!(
            out,
            format!(
                "{ATOMIC_NETWORK_INFO}\n\n\
                 NNUE network contributions (Normalized, White to move)\n\
                 +------------+------------+\n\
                 |   Bucket   | Evaluation |\n\
                 +------------+------------+\n\
                 {buckets}\
                 +------------+------------+\n\n\
                 NNUE evaluation          +0 (side to move, internal units)\n\
                 NNUE evaluation        +0.00 (white side)\n\
                 Final evaluation      +0.00 (white side) [Use NNUE=true]\n\n"
            )
        );

        // Atomic-Stockfish evaluates positions in check too, but none
        // without a king.
        let (_, out) = run(&format!(
            "{ATOMIC}position startpos moves e2e4 d7d5 f1b5\neval\n"
        ));
        assert!(out.contains("\nFinal evaluation      +0.00 (white side) [Use NNUE=true]\n"));
        let (_, out) = run(&format!(
            "{ATOMIC}position fen k7/1p6/8/8/8/8/8/4K2Q w - - 0 1 moves h1b7\neval\n"
        ));
        assert_eq!(
            out,
            format!("{ATOMIC_NETWORK_INFO}\nFinal evaluation: none (Atomic terminal)\n")
        );

        // Searches update its accumulators through the explosions: the
        // queen explodes the king by taking the pawn next to it, and a
        // longer search plays on.
        let fen = "k7/1p6/8/8/8/8/8/4K2Q w - - 0 1";
        let out = search(&[ATOMIC.trim(), &format!("position fen {fen}"), "go depth 3"]);
        let lines = output_lines(&out);
        assert!(lines[2].contains(" score mate 1 "), "{out}");
        assert_eq!(*lines.last().unwrap(), "bestmove h1b7", "{out}");
        let out = search(&[ATOMIC.trim(), "position startpos", "go depth 8"]);
        assert!(
            output_lines(&out).last().unwrap().starts_with("bestmove "),
            "{out}"
        );
    }

    #[test]
    fn the_variant_starts_from_its_starting_position() {
        let out = search(&[
            "position startpos moves e2e4",
            ATOMIC.trim(),
            "d",
            "setoption name UCI_Variant value Chess",
            "position startpos moves e2e4",
            "setoption name UCI_Variant value chess",
            "d",
        ]);
        let fens: Vec<&str> = out.lines().filter(|l| l.starts_with("Fen: ")).collect();
        assert_eq!(
            fens,
            [
                "Fen: rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "Fen: rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
            ]
        );
    }

    #[test]
    fn the_atomic_bench_searches_atomic_stockfish_positions() {
        let (mut engine, out, err) = engine_with_network();
        assert!(matches!(engine.execute(ATOMIC.trim()), Ok(true)));
        assert!(matches!(engine.execute("bench 16 1 2"), Ok(true)));
        let err = text(&err);
        assert!(
            err.contains("\nPosition: 19/19 (6k1/p7/6p1/3n3p/3P4/P7/1P3r2/7K w - - 0 1)\n"),
            "{err}"
        );
        assert_eq!(text(&out).matches("bestmove").count(), 19);
    }

    #[test]
    fn an_embedded_network_chooses_the_variant() {
        let bytes = AtomicNetwork::zeroed_with_stacks(1).write(b"");
        let embedded = EmbeddedNetwork {
            name: "embedded.nnue",
            bytes: bytes.leak(),
        };
        let (out, err) = (Buffer::default(), Buffer::default());
        let engine = Engine::with_embedded(PathBuf::from("no such directory"), Some(embedded));
        let mut uci = UciEngine::with_engine(out.clone(), err.clone(), engine);

        // It stays chosen after another file, and is loaded again by name.
        for cmd in [
            "uci",
            "bench 16 1 1",
            "setoption name EvalFile value no-such.nnue",
            "setoption name EvalFile value embedded.nnue",
            "go depth 1",
        ] {
            assert!(matches!(uci.execute(cmd), Ok(true)), "{cmd}");
            uci.engine.wait_for_search_finished();
        }
        // The other variants still need their own files.
        assert!(matches!(
            uci.execute("setoption name UCI_Variant value chess"),
            Ok(true)
        ));
        assert!(uci.execute("go depth 1").is_err());

        let (out, err) = (text(&out), text(&err));
        assert!(
            out.contains("option name UCI_Variant type combo default atomic var chess var atomic"),
            "{out}"
        );
        assert!(
            out.contains("option name EvalFile type string default embedded.nnue\n"),
            "{out}"
        );
        assert!(err.contains("\nPosition: 19/19 ("), "{err}");
        assert_eq!(out.matches(" SFNNv20 embedded.nnue (").count(), 20, "{out}");
        assert!(
            out.contains("The network file chess-36f9fbc7c134.nnue was not loaded"),
            "{out}"
        );
    }

    #[test]
    fn scores_are_formatted_for_uci() {
        assert_eq!(format_score(&Score::Mate { plies: 1 }), "mate 1");
        assert_eq!(format_score(&Score::Mate { plies: 4 }), "mate 2");
        assert_eq!(format_score(&Score::Mate { plies: -2 }), "mate -1");
        assert_eq!(format_score(&Score::Mate { plies: -1 }), "mate -1");
        assert_eq!(format_score(&Score::Mate { plies: -3 }), "mate -2");
        assert_eq!(format_score(&Score::Mate { plies: -4 }), "mate -2");
        assert_eq!(format_score(&Score::Mate { plies: 0 }), "mate 0");
        assert_eq!(
            format_score(&Score::Tablebase {
                plies: 3,
                win: true
            }),
            "cp 19997"
        );
        assert_eq!(
            format_score(&Score::Tablebase {
                plies: -3,
                win: false
            }),
            "cp -19997"
        );
        assert_eq!(format_score(&Score::InternalUnits { value: -42 }), "cp -42");
    }

    #[test]
    fn wdl_splits_a_thousand() {
        let pos = Position::<Chess>::new();
        assert_eq!(wdl(0, &pos), "18 964 18");
        assert_eq!(wdl(-300, &pos), "0 442 558");
        assert_eq!(wdl(VALUE_MATE, &pos), "1000 0 0");

        // Atomic's model: on a full board the mover wins half its games at
        // 390, which prints as a pawn, where Atomic-Stockfish's pawn is 208.
        let pos = Position::<Atomic>::new();
        assert_eq!(wdl(0, &pos), "26 948 26");
        assert_eq!(wdl(-300, &pos), "2 695 303");
        assert_eq!(wdl(390, &pos), "501 498 1");
        assert_eq!(wdl(VALUE_MATE, &pos), "1000 0 0");
        assert_eq!(to_cp(390, &pos), 100);
        assert_eq!(to_cp(-390, &pos), -100);
        assert_eq!(to_cp(PAWN_VALUE, &pos), 53);
    }

    #[test]
    fn atomic_s_pawn_is_worth_more_with_less_material() {
        // The score of an even chance to win rises as the material falls,
        // and stays as it is at 17 below it.
        let pawns = |fen: &str| {
            let mut pos = Position::<Atomic>::new();
            pos.set(fen, false).unwrap();
            to_cp(1000, &pos)
        };
        // 78, then 58 (no queens, a pawn each less), 17 and 8
        assert_eq!(
            pawns("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
            257
        );
        assert_eq!(
            pawns("rnb1kbnr/ppppppp1/8/8/8/8/PPPPPPP1/RNB1KBNR w KQkq - 0 1"),
            236
        );
        assert_eq!(pawns("4k2r/ppppp3/8/8/8/8/PPPP4/4K1N1 w - - 0 1"), 165);
        assert_eq!(pawns("4k3/pppp4/8/8/8/8/PPPP4/4K3 w - - 0 1"), 165);
    }

    #[test]
    fn three_check_searches_find_third_check_wins() {
        const THREE_CHECK: &str = "setoption name UCI_Variant value 3check";

        // 1 check remaining: quiet check wins immediately (mate in 1).
        let out = search(&[
            THREE_CHECK,
            "position fen 4k3/8/8/8/8/8/3R4/4K3 w - - 1+3 0 1",
            "go depth 3",
        ]);
        assert!(out.contains("score mate 1"), "{out}");
        assert!(
            out.contains("bestmove d2e2") || out.contains("bestmove d2d8"),
            "{out}"
        );

        // 2 checks remaining: no checkmate possible, only a forced 2nd + 3rd check (mate in 2).
        let out = search(&[
            THREE_CHECK,
            "position fen 4k3/8/8/8/8/8/1Q6/4K3 w - - 2+3 0 1",
            "go depth 5",
        ]);
        assert!(out.contains("score mate 2"), "{out}");

        // Already 0 checks remaining for White -> Black has lost at depth 0.
        let out = search(&[
            THREE_CHECK,
            "position fen 4k3/8/8/8/8/8/4R3/4K3 b - - 0+3 0 1",
            "go depth 3",
        ]);
        assert!(out.contains("score mate 0"), "{out}");
        assert!(out.contains("bestmove (none)"), "{out}");
    }

    #[test]
    fn three_check_perft_eval_and_dedicated_network() {
        // Perft needs no network.
        let (code, out) = run_with(
            engine(),
            "setoption name UCI_Variant value 3check\ngo perft 2\nquit\n",
        );
        assert_eq!(code, 0);
        assert!(out.contains("Nodes searched: 400"), "{out}");

        // Bootstrap eval prints checks bonus.
        let (code, out) = run("setoption name UCI_Variant value 3check\n\
             position fen 4k3/8/8/8/8/8/8/4K3 w - - 1+3 0 1\n\
             eval\n\
             quit\n");
        assert_eq!(code, 0);
        assert!(out.contains("Three-check bootstrap"), "{out}");
        assert!(out.contains("Checks bonus"), "{out}");

        // Dedicated ThreeCheckNetwork loads and evaluates without bootstrap bonus.
        let (mut eng, out_buf, _err_buf) = engine();
        let net = crate::nnue::threecheck::ThreeCheckNetwork::zeroed_with_stacks(
            crate::nnue::threecheck::RAW_LAYER_STACKS,
        );
        eng.engine.set_networks(Networks {
            chess: EvalFile::default(),
            atomic: EvalFile::default(),
            threecheck: EvalFile::with_network(net),
            crazyhouse: EvalFile::default(),
            antichess: EvalFile::default(),
        });
        let (code, out) = run_with(
            (eng, out_buf, _err_buf),
            "setoption name UCI_Variant value 3check\n\
             position fen 4k3/8/8/8/8/8/8/4K3 w - - 1+3 0 1\n\
             eval\n\
             quit\n",
        );
        assert_eq!(code, 0);
        assert!(
            out.contains("Three-check FullThreats+PP_3Wide+K32H3+Checks SFNNv20"),
            "{out}"
        );
        assert!(!out.contains("Checks bonus"), "{out}");
    }

    #[test]
    fn crazyhouse_searches_eval_and_dedicated_network() {
        const CRAZYHOUSE: &str = "setoption name UCI_Variant value crazyhouse";

        // Perft needs no network.
        let (code, out) = run_with(
            engine(),
            "setoption name UCI_Variant value crazyhouse\n\
             position fen 2k5/8/8/8/8/8/8/4K3[QRBNPqrbnp] w - - 0 1\n\
             go perft 2\n\
             quit\n",
        );
        assert_eq!(code, 0);
        assert!(out.contains("Nodes searched: 75353"), "{out}");

        // Smothered mate in 1 by knight drop (N@f7#) and case-insensitive drop moves.
        let out = search(&[
            CRAZYHOUSE,
            "position fen 6rk/6pp/8/8/8/8/8/4K3[N] w - - 0 1",
            "go depth 4",
        ]);
        assert!(out.contains("score mate 1"), "{out}");
        assert!(out.contains("bestmove N@f7"), "{out}");

        let out = search(&[
            CRAZYHOUSE,
            "position fen 4k3/8/8/8/8/8/8/4K3[P] w - - 0 1 moves p@e4",
            "d",
        ]);
        assert!(out.contains("4k3/8/8/8/4P3/8/8/4K3[] b - - 0 1"), "{out}");

        // Bootstrap eval prints hand material bonus.
        let (code, out) = run("setoption name UCI_Variant value crazyhouse\n\
             position fen 4k3/8/8/8/8/8/8/4K3[QN] w - - 0 1\n\
             eval\n\
             quit\n");
        assert_eq!(code, 0);
        assert!(out.contains("Crazyhouse bootstrap"), "{out}");
        assert!(out.contains("Hand bonus"), "{out}");

        // Dedicated CrazyhouseNetwork loads and evaluates without bootstrap bonus.
        let (mut eng, out_buf, _err_buf) = engine();
        let net = crate::nnue::crazyhouse::CrazyhouseNetwork::zeroed_with_stacks(
            crate::nnue::crazyhouse::RAW_LAYER_STACKS,
        );
        eng.engine.set_networks(Networks {
            chess: EvalFile::default(),
            atomic: EvalFile::default(),
            threecheck: EvalFile::default(),
            crazyhouse: EvalFile::with_network(net),
            antichess: EvalFile::default(),
        });
        let (code, out) = run_with(
            (eng, out_buf, _err_buf),
            "setoption name UCI_Variant value crazyhouse\n\
             position fen 4k3/8/8/8/8/8/8/4K3[QN] w - - 0 1\n\
             eval\n\
             quit\n",
        );
        assert_eq!(code, 0);
        assert!(
            out.contains("Crazyhouse FullThreats+PP_3Wide+K32H3+Hands SFNNv20"),
            "{out}"
        );
        assert!(!out.contains("Hand bonus"), "{out}");
    }

    /// The score and the moves of each line that a search reports last.
    fn last_lines(out: &str, multi_pv: usize) -> Vec<(&str, Vec<&str>)> {
        let mut lines = Vec::new();
        for (info, pv) in out.lines().filter_map(|line| line.split_once(" pv ")) {
            let (_, score) = info.split_once(" score ").unwrap();
            let (score, _) = score.split_once(" nodes ").unwrap();
            lines.push((score, pv.split(' ').collect()));
        }
        lines.split_off(lines.len() - multi_pv)
    }

    /// The output of an Antichess search with varibases' tables of two pieces.
    fn search_with_distances(options: &[&str], position: &str, go: &str) -> String {
        search_with_kinds(&[Kind::Wdl, Kind::Dtw], options, position, go)
    }

    /// The same with these kinds of tables.
    fn search_with_kinds(kinds: &[Kind], options: &[&str], position: &str, go: &str) -> String {
        let dir = crate::misc::test_directory("varibases-uci");
        crate::varibases::tests::SOLVED.write(&dir, kinds);
        let path = format!("setoption name SyzygyPath value {}", dir.display());
        let mut commands = vec!["setoption name UCI_Variant value antichess", &path];
        commands.extend(options);
        commands.extend([position, go]);
        let out = search_with(engine(), &commands);
        let _ = std::fs::remove_dir_all(dir);
        out
    }

    /// The distances of the tables settle a root without a search. Each line
    /// goes on to the end of the game.
    #[test]
    fn distances_give_the_mate_and_its_whole_line() {
        const ROOK_AND_KING: &str = "position fen 8/8/8/8/8/7k/8/R7 w - - 0 1";
        let all = ["setoption name MultiPV value 14"];
        let out = search_with_distances(&all, ROOK_AND_KING, "go depth 1");
        let mates = [6, 10, 10, 11, 11, 11, 11, 11, 12, -2, -2, -2, -2, -2];
        let lines = last_lines(&out, mates.len());
        for ((score, line), mate) in lines.into_iter().zip(mates) {
            assert_eq!(score, format!("mate {mate}"), "{out}");
            // The loser makes the last move.
            let plies = if mate > 0 { 2 * mate } else { -2 * mate - 1 };
            assert_eq!(line.len() as i32, plies, "{out}");
            let end = format!("{ROOK_AND_KING} moves {}", line.join(" "));
            let end = search_with(
                engine(),
                &[
                    "setoption name UCI_Variant value antichess",
                    &end,
                    "go depth 1",
                ],
            );
            assert!(end.contains("score mate 0"), "{line:?}: {end}");
        }
        assert!(
            out.contains("depth 12 seldepth 12 multipv 1 score mate 6 nodes 0 "),
            "{out}"
        );
        assert!(out.contains("bestmove a1f1 "), "{out}");

        // The root moves asked for, and a player that is to err, get theirs.
        let out = search_with_distances(&[], ROOK_AND_KING, "go depth 1 searchmoves a1a6 a1a2");
        assert!(
            out.contains("score mate 12 ") && out.contains("bestmove a1a6"),
            "{out}"
        );
        let weak = ["setoption name Skill Level value 3"];
        let out = search_with_distances(&weak, ROOK_AND_KING, "go depth 1");
        assert!(
            !out.contains(" nodes 0 ") && out.contains("bestmove a1"),
            "{out}"
        );

        // A drawn root takes a search, though of its draws alone.
        const PAWNS: &str = "position fen 8/3P4/8/8/8/3p4/8/8 w - - 0 1";
        let out = search_with_distances(&["setoption name MultiPV value 5"], PAWNS, "go depth 8");
        let lines = last_lines(&out, 5);
        let mut draws = [lines[0].1[0], lines[1].1[0]];
        draws.sort_unstable();
        assert_eq!(draws, ["d7d8b", "d7d8k"], "{out}");
        assert!(lines[..2].iter().all(|line| line.0 == "cp 0"), "{out}");
        for (score, line) in &lines[2..] {
            let mate = score.strip_prefix("mate -").expect(&out);
            let plies = 2 * mate.parse::<usize>().unwrap() - 1;
            assert_eq!(line.len(), plies, "{out}");
        }
    }

    /// Where a draw may come before the mate and the search finds no other win, the
    /// quickest is played without a promise.
    #[test]
    fn distances_heed_the_50_move_rule_and_repetitions() {
        let root = |count: i32| format!("position fen 8/8/8/8/8/7k/8/R7 w - - {count} 90");
        let search = |options: &[&str], position: &str| {
            let out = search_with_distances(options, position, "go depth 4");
            assert!(out.contains("bestmove a1f1"), "{out}");
            out.contains("score mate 6 ")
        };
        assert!(search(&[], &root(88)));
        assert!(!search(&[], &root(89)));
        assert!(search(
            &["setoption name Syzygy50MoveRule value false"],
            &root(89)
        ));

        // The rook and the king went to and fro.
        let twice = format!("{} moves a1a8 h3h2 a8a1 h2h3", root(0));
        assert!(!search(&[], &twice));
    }

    /// The other two kinds of tables tell at once what stands: here the mate, as the
    /// pawn has to move in time. The lengths alone leave that to a search.
    #[test]
    fn every_kind_of_table_gives_a_late_mate() {
        const KINDS: [Kind; 4] = [Kind::Wdl, Kind::Dtw, Kind::Dtz, Kind::Dtw50];
        let search = |kinds: &[Kind], count: i32| {
            let position = format!("position fen n7/8/8/8/8/8/4P3/8 b - - {count} 100");
            search_with_kinds(kinds, &[], &position, "go depth 2")
        };
        let out = search(&KINDS, 98);
        let (score, line) = last_lines(&out, 1).remove(0);
        assert_eq!((score, line.len()), ("mate 8", 16), "{out}");
        assert!(out.contains(" nodes 0 "), "{out}");
        let out = search(&KINDS[..2], 98);
        assert!(!out.contains(" nodes 0 "), "{out}");
        let out = search(&KINDS, 99);
        assert!(!out.contains(" mate "), "{out}");
    }

    /// A pawn move starts the 50-move rule and the repetitions anew.
    #[test]
    fn a_pawn_move_makes_a_mate_stand() {
        use crate::varibases::tests::write_pawn;
        let dir = crate::misc::test_directory("varibases-pawn");
        let path = format!("setoption name SyzygyPath value {}", dir.display());
        let search = |position: &str| {
            let variant = "setoption name UCI_Variant value atomic";
            let position = format!("position fen {position}");
            search_with(
                engine_with_network(),
                &[variant, &path, &position, "go depth 12"],
            )
        };

        // The king has to step aside first, which the search finds out.
        write_pawn(&dir, |_, _| Some(3));
        let out = search("8/6k1/8/8/8/4K3/4P3/8 w - - 96 100");
        assert!(out.contains(" score mate 5 "), "{out}");
        assert!(out.contains("bestmove e3"), "{out}");
        // The table settles what a pawn move wins at once, also where the kings
        // went to and fro.
        let twice = "8/6k1/8/8/8/3K4/4P3/8 w - - 0 100 moves d3c3 g7g8 c3d3 g8g7";
        for position in ["8/6k1/8/8/8/3K4/4P3/8 w - - 96 100", twice] {
            let out = search(position);
            assert!(out.contains(" score mate 4 nodes 0 "), "{out}");
            assert!(out.contains("bestmove e2e"), "{out}");
        }

        // The quickest win puts the king before its pawn, which takes too long.
        // The one to find goes up with it first. To move the pawn at once draws, or
        // wins later.
        for at_once in [None, Some(8)] {
            write_pawn(&dir, |king, pawn| match king {
                32.. if pawn > 15 => Some(2),
                _ if pawn > 15 => at_once,
                _ if king == pawn + 8 => Some(3),
                _ => Some(4),
            });
            let out = search("7k/8/8/8/3K4/8/4P3/8 w - - 97 100");
            assert!(out.contains(" score mate 4 "), "{out}");
            assert!(!out.contains(" nodes 0 "), "{out}");
        }
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A line that enters the tables gets its mate from there, and goes on to the
    /// end of the game.
    #[test]
    fn a_search_takes_its_mates_from_the_distances() {
        // Both have to capture, and lead to an ending of a rook and a king.
        for (root, score, plies) in [
            ("8/8/8/8/6k1/7N/8/R7 b", "mate -7", 13),
            ("8/8/8/8/8/7k/R7/n7 w", "mate 11", 22),
        ] {
            let position = format!("position fen {root} - - 0 1");
            let out = search_with_distances(&[], &position, "go depth 2");
            let (told, line) = last_lines(&out, 1).remove(0);
            assert_eq!((told, line.len()), (score, plies), "{out}");
        }
    }

    /// Tables of another version are told of as soon as the folder is set, and the
    /// search goes on without them.
    #[test]
    fn a_search_does_without_tables_of_another_version() {
        use crate::varibases::tests::{SOLVED, make_old};
        let dir = crate::misc::test_directory("varibases-uci-old");
        SOLVED.write(&dir, &[Kind::Wdl, Kind::Dtw]);
        make_old(&dir, |_| true);
        let path = format!("setoption name SyzygyPath value {}", dir.display());
        let root = "position fen 8/8/8/8/8/7k/8/R7 w - - 0 1";
        let search = |path| {
            let variant = "setoption name UCI_Variant value antichess";
            search_with(engine(), &[variant, path, root, "go depth 4"])
        };
        let out = search(&path);
        let lines: Vec<_> = out.lines().filter(|line| line.contains("arib")).collect();
        let [found, told] = lines[..] else {
            panic!("{out}")
        };
        assert!(
            found.starts_with("info string Found 21 WDL, 21 DTW"),
            "{out}"
        );
        assert!(told.ends_with(". Such tables count as missing."), "{out}");
        let without = search("setoption name SyzygyPath value <empty>");
        let end = |out: &str| out.lines().last().map(str::to_string);
        assert!(
            end(&out).is_some_and(|line| line.starts_with("bestmove ")),
            "{out}"
        );
        assert_eq!(end(&out), end(&without), "{out}{without}");
        let _ = std::fs::remove_dir_all(dir);
    }

    /// A solved root still waits for the end of an infinite search.
    #[test]
    fn a_solved_root_waits_for_stop() {
        let (mut engine, out, _) = engine();
        let dir = crate::misc::test_directory("varibases-stop");
        crate::varibases::tests::SOLVED.write(&dir, &[Kind::Dtw]);
        for command in [
            "setoption name UCI_Variant value antichess",
            &format!("setoption name SyzygyPath value {}", dir.display()),
            "position fen 8/8/8/8/8/7k/8/R7 w - - 0 1",
            "go infinite",
        ] {
            assert!(matches!(engine.execute(command), Ok(true)), "{command}");
        }
        while !text(&out).contains("score mate 6 ") {
            std::thread::yield_now();
        }
        assert!(!text(&out).contains("bestmove"), "{}", text(&out));
        assert!(matches!(engine.execute("stop"), Ok(true)));
        engine.engine.wait_for_search_finished();
        assert!(text(&out).contains("bestmove a1f1"), "{}", text(&out));
        drop(engine);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn antichess_searches_eval_and_dedicated_network() {
        const ANTICHESS: &str = "setoption name UCI_Variant value antichess";

        // Perft from startpos at depth 3 (8067 in Lichess Antichess).
        let (code, out) = run_with(
            engine(),
            "setoption name UCI_Variant value antichess\n\
             position startpos\n\
             go perft 3\n\
             quit\n",
        );
        assert_eq!(code, 0);
        assert!(out.contains("Nodes searched: 8067"), "{out}");

        // King promotion move in UCI (`e7e8k`).
        let out = search(&[
            ANTICHESS,
            "position fen 8/4P3/8/8/8/8/6p1/8 w - - 0 1 moves e7e8k",
            "d",
        ]);
        assert!(out.contains("4K3/8/8/8/8/8/6p1/8 b - - 0 1"), "{out}");

        // White wins in 1 by forcing Black to capture White's last piece (a6 -> b7xa6).
        let out = search(&[
            ANTICHESS,
            "position fen 8/1p6/8/P7/8/8/8/8 w - - 0 1",
            "go depth 4",
        ]);
        assert!(out.contains("score mate 1"), "{out}");
        assert!(out.contains("bestmove a5a6"), "{out}");

        // Stalemate is an immediate win at the root (`score mate 0`).
        let out = search(&[
            ANTICHESS,
            "position fen 8/8/8/8/8/p7/P7/8 w - - 0 1",
            "go depth 2",
        ]);
        assert!(out.contains("score mate 0"), "{out}");
        assert!(out.contains("bestmove (none)"), "{out}");

        // A loss in one ply, here by taking White's last piece, is a loss in
        // one move.
        let out = search_with(
            engine(),
            &[
                ANTICHESS,
                "position fen 8/8/8/8/8/8/5K2/6k1 b - - 0 1",
                "go depth 2",
            ],
        );
        assert!(out.contains("score mate -1"), "{out}");
        assert!(out.contains("bestmove g1f2"), "{out}");

        // Most of White's moves lose at once here (Black's rook takes a pawn
        // and the queen has to take it), but not all: the search must not
        // report a loss, as it did when positions shared keys.
        let out = search_with(
            engine(),
            &[
                ANTICHESS,
                "position fen 8/Q7/5N2/8/P5P1/8/r1PP1P2/8 w - - 0 19",
                "go depth 3",
            ],
        );
        assert!(!out.contains("score mate"), "{out}");
        assert!(!out.contains("bestmove c2c3"), "{out}");

        // The capture search is bounded: with the queens loose, a depth 1
        // search took millions of nodes when qsearch played every capture
        // out.
        let out = search_with(
            engine(),
            &[
                ANTICHESS,
                "position fen rnb1k1nr/pppp1ppp/4p3/6q1/1P6/8/PPQPPPPP/RNB1KBNR w - - 0 1",
                "go depth 1",
            ],
        );
        let nodes: u64 = out
            .lines()
            .rev()
            .find_map(|line| line.split(" nodes ").nth(1))
            .and_then(|rest| rest.split(' ').next())
            .and_then(|nodes| nodes.parse().ok())
            .unwrap_or_else(|| panic!("no nodes in {out}"));
        assert!(nodes < 1000, "{nodes} nodes: {out}");

        // Bootstrap classical eval runs without any network file loaded.
        let (code, out) = run("setoption name UCI_Variant value antichess\n\
             position startpos\n\
             eval\n\
             quit\n");
        assert_eq!(code, 0);
        assert!(out.contains("Antichess bootstrap"), "{out}");

        // Dedicated AntichessNetwork loads and evaluates without bootstrap.
        let (mut eng, out_buf, _err_buf) = engine();
        let net = crate::nnue::antichess::AntichessNetwork::zeroed_with_stacks(
            crate::nnue::antichess::RAW_LAYER_STACKS,
        );
        eng.engine.set_networks(Networks {
            chess: EvalFile::default(),
            atomic: EvalFile::default(),
            threecheck: EvalFile::default(),
            crazyhouse: EvalFile::default(),
            antichess: EvalFile::with_network(net),
        });
        let (code, out) = run_with(
            (eng, out_buf, _err_buf),
            "setoption name UCI_Variant value antichess\n\
             position startpos\n\
             eval\n\
             go depth 2\n\
             quit\n",
        );
        assert_eq!(code, 0);
        assert!(
            out.contains("Antichess Threats+PP_3Wide+Psq SFNNv20"),
            "{out}"
        );
        assert!(!out.contains("Antichess bootstrap"), "{out}");
        assert!(out.contains("bestmove "), "{out}");
    }
}
