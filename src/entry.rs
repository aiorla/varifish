//! A translation into Rust, modified for varifish in 2026, of Stockfish's
//! `main.cpp`: Stockfish,
//! a UCI chess playing engine derived from Glaurung 2.1, Copyright (C)
//! 2004-2026 The Stockfish developers (see AUTHORS), under the GNU General
//! Public License, version 3 or later.
//!
//! It is the library's, not the program's, so that a universal build, which
//! links one library per ARCH, enters each through its own `main`, whose
//! code, the generics it reaches included, is compiled with that ARCH's
//! instructions.

use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::uci::{UciEngine, engine_info};

/// The directory of the binary that `argv0` names, where network files are
/// also looked for.
fn binary_directory(argv0: &str) -> PathBuf {
    match Path::new(argv0).parent() {
        Some(directory) if !directory.as_os_str().is_empty() => directory.to_path_buf(),
        _ => PathBuf::from("."),
    }
}

/// Runs the UCI loop on the program's arguments and standard input, and
/// returns the exit code.
pub fn main() -> i32 {
    let _ = writeln!(io::stdout(), "{}", engine_info(false));

    let args: Vec<String> = std::env::args_os()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    let directory = args
        .first()
        .map_or_else(PathBuf::new, |argv0| binary_directory(argv0));
    let out = Arc::new(Mutex::new(io::stdout()));
    let err = Arc::new(Mutex::new(io::stderr()));
    let mut engine = UciEngine::new(out, err, directory);
    engine.run(args.get(1..).unwrap_or_default(), io::stdin().lock())
}
