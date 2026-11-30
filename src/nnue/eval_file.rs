//! The networks varifish evaluates with, one per variant, each kept as
//! Stockfish keeps its own: the network last loaded, the name it was loaded
//! by, and the description in its file. EvalFile names a network of any
//! variant, which its file's header tells apart.
//!
//! A translation into Rust, modified for varifish in 2026, of the network's
//! parts of Stockfish's `nnue/network.cpp` and `engine.cpp`: Stockfish, a UCI
//! chess playing engine derived from Glaurung 2.1, Copyright (C) 2004-2026
//! The Stockfish developers (see AUTHORS), under the GNU General Public
//! License, version 3 or later.

use std::fs;
use std::path::{Path, PathBuf};

use super::antichess::AntichessNetwork;
use super::atomic::AtomicNetwork;
use super::crazyhouse::CrazyhouseNetwork;
use super::network::Network as ChessNetwork;
use super::threecheck::ThreeCheckNetwork;
use crate::memory::LargePageBox;
use crate::shm::SystemWideShared;

/// A network as its file holds it.
pub trait NetworkFile: Send + Sync + Sized + 'static {
    /// The file loaded when EvalFile is empty or names it
    const DEFAULT_NAME: &'static str;

    /// The network in the bytes of a network file, and the file's
    /// description, or None if the bytes are not a network of this kind.
    fn read(bytes: &[u8]) -> Option<(LargePageBox<Self>, Vec<u8>)>;

    /// The network's file, with the description given.
    fn write(&self, description: &[u8]) -> Vec<u8>;

    /// What the evaluation is called when verified
    fn kind(&self) -> &'static str;

    /// Where the default network can be downloaded
    fn download_url() -> String {
        format!(
            "https://github.com/aiorla/varifish/releases/download/networks/{}",
            Self::DEFAULT_NAME
        )
    }

    /// The size in MiB and the dimensions, as verify reports them.
    fn size_and_dimensions(&self) -> String;
}

/// A network, the name it was loaded by, and the description in its file.
/// The network is shared with the other varifish processes on the machine
/// that load the same one, as Stockfish shares its own.
pub struct EvalFile<N: NetworkFile> {
    network: Option<SystemWideShared<N>>,
    // Selected net name, either via uci option or default
    current: Option<PathBuf>,
    // Net description extracted from the net file
    net_description: Vec<u8>,
}

impl<N: NetworkFile> Default for EvalFile<N> {
    fn default() -> Self {
        EvalFile {
            network: None,
            current: None,
            net_description: Vec::new(),
        }
    }
}

impl<N: NetworkFile> EvalFile<N> {
    /// The network, once one is loaded.
    #[inline(always)]
    pub fn network(&self) -> Option<&N> {
        self.network.as_deref()
    }

    /// The name EvalFile gives, the default network's if it is empty.
    fn requested(eval_file_path: &Path) -> &Path {
        if eval_file_path.as_os_str().is_empty() {
            Path::new(N::DEFAULT_NAME)
        } else {
            eval_file_path
        }
    }

    /// Loads the network `eval_file_path` names, or the default one if it
    /// is empty, unless it is the one loaded: the file at that path,
    /// relative to the working directory or else to `root_directory`. The
    /// network loaded stays if neither is a network.
    pub fn load(&mut self, root_directory: &Path, eval_file_path: &Path) {
        let eval_file_path = Self::requested(eval_file_path);

        for directory in [Path::new(""), root_directory] {
            if !self.is_current(eval_file_path) {
                // A file that cannot be read loads nothing.
                if let Ok(bytes) = fs::read(directory.join(eval_file_path)) {
                    self.load_bytes(eval_file_path, &bytes);
                }
            }
        }
    }

    /// A network of zeros, as if loaded from the default network's file.
    #[cfg(test)]
    pub fn with_network(network: LargePageBox<N>) -> EvalFile<N> {
        EvalFile {
            network: Some(SystemWideShared::new(network, 0)),
            current: Some(PathBuf::from(N::DEFAULT_NAME)),
            net_description: Vec::new(),
        }
    }

    fn is_current(&self, path: &Path) -> bool {
        self.current.as_deref() == Some(path)
    }

    /// Loads the network in `bytes`, if they are one, by the name `name`.
    fn load_bytes(&mut self, name: &Path, bytes: &[u8]) {
        if let Some((network, description)) = N::read(bytes) {
            // The old network goes first, so that a process never holds two.
            self.network = None;
            self.network = Some(SystemWideShared::new(network, 0));
            self.current = Some(name.to_path_buf());
            self.net_description = description;
        }
    }

    /// Writes the network to `filename`, or for the default network to its
    /// name, and returns what to tell the user.
    pub fn save(&self, filename: Option<&Path>) -> String {
        let (Some(network), Some(current)) = (&self.network, &self.current) else {
            return "Failed to export a net. No network file is currently loaded. \
                    Please load a network file first."
                .to_string();
        };

        let default_name = Path::new(N::DEFAULT_NAME);
        if filename.is_none() && current != default_name {
            return "Failed to export a net. A net other than the default one can \
                    only be saved if the filename is specified"
                .to_string();
        }

        let actual_filename = filename.unwrap_or(default_name);
        let saved = fs::write(actual_filename, network.write(&self.net_description)).is_ok();

        if saved {
            format!(
                "Network saved successfully to {}",
                actual_filename.display()
            )
        } else {
            "Failed to export a net".to_string()
        }
    }

    /// The lines explaining that the network `path` names is not loaded,
    /// after which the engine must exit.
    fn not_loaded(path: &Path) -> String {
        let msg1 = "Network evaluation parameters compatible with the engine must be available.";
        let msg2 = format!(
            "The network file {} was not loaded successfully.",
            path.display()
        );
        let msg3 = "The UCI option EvalFile might need to specify the full path, \
                    including the directory name, to the network file.";
        let msg4 = format!(
            "The default net can be downloaded from: {}",
            N::download_url()
        );
        let msg5 = "The engine will be terminated now.";

        format!("ERROR: {msg1}\nERROR: {msg2}\nERROR: {msg3}\nERROR: {msg4}\nERROR: {msg5}\n")
    }

    /// The lines describing the network loaded, which is loaded, and where
    /// it lives, as Stockfish reports its network's replicas.
    fn describe(&self) -> String {
        format!("{}\n{}", self.description(), self.replica())
    }

    fn description(&self) -> String {
        let network = self.network().expect("a network is loaded");
        let current = self.current.as_deref().unwrap_or(Path::new(""));
        format!(
            "NNUE evaluation using {}{} {}",
            network.kind(),
            current.display(),
            network.size_and_dimensions()
        )
    }

    fn replica(&self) -> String {
        let network = self.network.as_ref().expect("a network is loaded");
        format!("Network replica 1: {}", network.status().describe())
    }
}

/// How variant evaluations apply scaling, as Atomic-Stockfish's "Use NNUE"
/// chooses: scaled as searches evaluate (`true`), or the network's raw output
/// alone (`pure`, as the training data is labelled). Chess always scales its network.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UseNnue {
    #[default]
    True,
    Pure,
}

impl UseNnue {
    pub const ALL: [UseNnue; 2] = [UseNnue::True, UseNnue::Pure];

    /// The mode "Use NNUE" names, in any case.
    pub fn from_name(name: &str) -> Option<UseNnue> {
        UseNnue::ALL
            .into_iter()
            .find(|mode| mode.name().eq_ignore_ascii_case(name))
    }

    pub fn name(self) -> &'static str {
        match self {
            UseNnue::True => "true",
            UseNnue::Pure => "pure",
        }
    }
}

/// The network of each variant.
#[derive(Default)]
pub struct Networks {
    pub chess: EvalFile<ChessNetwork>,
    pub atomic: EvalFile<AtomicNetwork>,
    pub threecheck: EvalFile<ThreeCheckNetwork>,
    pub crazyhouse: EvalFile<CrazyhouseNetwork>,
    pub antichess: EvalFile<AntichessNetwork>,
}

impl Networks {
    const DEFAULTS: [&'static str; 5] = [
        <ChessNetwork>::DEFAULT_NAME,
        AtomicNetwork::DEFAULT_NAME,
        ThreeCheckNetwork::DEFAULT_NAME,
        CrazyhouseNetwork::DEFAULT_NAME,
        AntichessNetwork::DEFAULT_NAME,
    ];

    /// Loads the network or networks EvalFile names, as EvalFile::load does,
    /// into the variant whose network the file holds: if EvalFile is empty,
    /// each variant's default network, and otherwise the file named, which
    /// is read once for all variants.
    pub fn load(&mut self, root_directory: &Path, eval_file_path: &Path) {
        if eval_file_path.as_os_str().is_empty() {
            self.chess.load(root_directory, eval_file_path);
            self.atomic.load(root_directory, eval_file_path);
            self.threecheck.load(root_directory, eval_file_path);
            self.crazyhouse.load(root_directory, eval_file_path);
            self.antichess.load(root_directory, eval_file_path);
            return;
        }

        let loaded = |networks: &Networks| networks.is_any_current(eval_file_path);

        for directory in [Path::new(""), root_directory] {
            if !loaded(self) {
                // A file that cannot be read loads nothing.
                if let Ok(bytes) = fs::read(directory.join(eval_file_path)) {
                    self.load_bytes(eval_file_path, &bytes);
                }
            }
        }
    }

    /// Loads the network in `bytes`, if they are one of any variant, by the
    /// name `name`.
    pub fn load_bytes(&mut self, name: &Path, bytes: &[u8]) {
        self.chess.load_bytes(name, bytes);
        self.atomic.load_bytes(name, bytes);
        self.threecheck.load_bytes(name, bytes);
        self.crazyhouse.load_bytes(name, bytes);
        self.antichess.load_bytes(name, bytes);
    }

    fn is_any_current(&self, path: &Path) -> bool {
        self.chess.is_current(path)
            || self.atomic.is_current(path)
            || self.threecheck.is_current(path)
            || self.crazyhouse.is_current(path)
            || self.antichess.is_current(path)
    }

    /// Checks that the network EvalFile names is loaded, and that the
    /// variant played, with its network `eval_file`, has one: Ok with a line
    /// describing the network, or Err with the lines explaining what is
    /// missing, after which the engine must exit. When EvalFile is empty or
    /// names the default network of a variant, it names the default network
    /// of the variant played.
    pub fn verify<N: NetworkFile>(
        &self,
        eval_file: &EvalFile<N>,
        eval_file_path: &Path,
    ) -> Result<String, String> {
        let requested = if Self::DEFAULTS
            .iter()
            .any(|&name| eval_file_path == Path::new(name))
        {
            Path::new(N::DEFAULT_NAME)
        } else {
            EvalFile::<N>::requested(eval_file_path)
        };
        if !self.is_any_current(requested) {
            return Err(EvalFile::<N>::not_loaded(requested));
        }
        if eval_file.network().is_none() {
            return Err(EvalFile::<N>::not_loaded(Path::new(N::DEFAULT_NAME)));
        }

        Ok(eval_file.describe())
    }

    /// Verifies a variant's network that can fall back to chess's network as a
    /// bootstrap before its own dedicated network is loaded, saying where its
    /// own network can be downloaded, as the bootstrap plays far weaker.
    fn verify_with_chess_bootstrap<N: NetworkFile>(
        &self,
        eval_file: &EvalFile<N>,
        eval_file_path: &Path,
        label: &str,
    ) -> Result<String, String> {
        let is_default = eval_file_path.as_os_str().is_empty()
            || Self::DEFAULTS
                .iter()
                .any(|&name| eval_file_path == Path::new(name));
        if !is_default && !self.is_any_current(eval_file_path) {
            return Err(EvalFile::<N>::not_loaded(eval_file_path));
        }
        if eval_file.network().is_some() {
            return Ok(eval_file.describe());
        }
        if self.chess.network().is_some() {
            return Ok(format!(
                "{} ({label} bootstrap; for {label}'s own network, save {} from {} next to the engine)\n{}",
                self.chess.description(),
                N::DEFAULT_NAME,
                N::download_url(),
                self.chess.replica()
            ));
        }
        Err(EvalFile::<N>::not_loaded(Path::new(N::DEFAULT_NAME)))
    }

    /// Verifies Three-check's network: uses a dedicated Three-check network
    /// when loaded, or falls back to the loaded chess network as a bootstrap.
    pub fn verify_threecheck(&self, eval_file_path: &Path) -> Result<String, String> {
        self.verify_with_chess_bootstrap(&self.threecheck, eval_file_path, "Three-check")
    }

    /// Verifies Crazyhouse's network: uses a dedicated Crazyhouse network
    /// when loaded, or falls back to the loaded chess network as a bootstrap.
    pub fn verify_crazyhouse(&self, eval_file_path: &Path) -> Result<String, String> {
        self.verify_with_chess_bootstrap(&self.crazyhouse, eval_file_path, "Crazyhouse")
    }

    /// Verifies Antichess's network: uses a dedicated Antichess network when
    /// loaded, or falls back to its classical bootstrap evaluation, far
    /// weaker, when EvalFile is empty or names a default network, saying
    /// where its own network can be downloaded.
    pub fn verify_antichess(&self, eval_file_path: &Path) -> Result<String, String> {
        let is_default = eval_file_path.as_os_str().is_empty()
            || Self::DEFAULTS
                .iter()
                .any(|&name| eval_file_path == Path::new(name));
        if !is_default && !self.is_any_current(eval_file_path) {
            return Err(EvalFile::<AntichessNetwork>::not_loaded(eval_file_path));
        }
        if self.antichess.network().is_some() {
            return Ok(self.antichess.describe());
        }
        Ok(format!(
            "Classical evaluation (Antichess bootstrap; for Antichess's own network, save {} from {} next to the engine)",
            AntichessNetwork::DEFAULT_NAME,
            AntichessNetwork::download_url()
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg_attr(target_os = "wasi", ignore = "WASI has no temporary directory")]
    fn files_load_into_the_variant_of_their_network() {
        let directory =
            std::env::temp_dir().join(format!("varifish-networks-{}", std::process::id()));
        fs::create_dir_all(&directory).unwrap();
        let chess_file = directory.join("chess.nnue");
        let atomic_file = directory.join("atomic.nnue");
        fs::write(
            &chess_file,
            <ChessNetwork>::zeroed_with_stacks(1).write(b"chess"),
        )
        .unwrap();
        fs::write(
            &atomic_file,
            AtomicNetwork::zeroed_with_stacks(1).write(b"atomic"),
        )
        .unwrap();

        let mut networks = Networks::default();
        networks.load(&directory, Path::new("atomic.nnue"));
        assert!(networks.chess.network().is_none());
        assert_eq!(
            networks.atomic.current.as_deref(),
            Some(Path::new("atomic.nnue"))
        );
        assert_eq!(networks.atomic.net_description, b"atomic");

        // The chess network loads beside it; neither file is the other's.
        networks.load(&directory, Path::new("chess.nnue"));
        assert_eq!(
            networks.chess.current.as_deref(),
            Some(Path::new("chess.nnue"))
        );
        assert_eq!(
            networks.atomic.current.as_deref(),
            Some(Path::new("atomic.nnue"))
        );

        let atomic = &networks.atomic;
        assert!(networks.verify(atomic, Path::new("chess.nnue")).is_ok());
        assert!(networks.verify(atomic, Path::new("atomic.nnue")).is_ok());
        let missing = networks
            .verify(atomic, Path::new("missing.nnue"))
            .unwrap_err();
        assert!(missing.contains("The network file missing.nnue was not loaded successfully."));

        // Without an Atomic network, Atomic cannot be evaluated, whatever
        // EvalFile names.
        let mut chess_only = Networks::default();
        chess_only.load(&directory, Path::new("chess.nnue"));
        let missing = chess_only
            .verify(&chess_only.atomic, Path::new("chess.nnue"))
            .unwrap_err();
        assert!(missing.contains(&format!(
            "The network file {} was not loaded successfully.",
            AtomicNetwork::DEFAULT_NAME
        )));
        assert!(
            chess_only
                .verify(&chess_only.chess, Path::new("chess.nnue"))
                .unwrap()
                .starts_with("NNUE evaluation using chess.nnue (")
        );

        fs::remove_dir_all(&directory).unwrap();
    }
}
