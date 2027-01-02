# varifish

varifish is a UCI chess engine ported from [Stockfish] to Rust.
For standard chess and Chess960 it follows Stockfish’s search and uses
its NNUE unchanged.
Atomic, Antichess, Crazyhouse and Three-check each have a dedicated network.

[Download](https://github.com/aiorla/varifish/releases/latest) ·
[Analyse online](https://solvedchess.com/varifish) ·
[User guide](docs/USAGE.md) ·
[Issues](https://github.com/aiorla/varifish/issues)

## Strength

| Variant | varifish | Opponent | TC (s) | ΔElo (95% CI) |
| --- | --- | --- | ---: | ---: |
| Atomic | 0.2.0 | [Atomic-Stockfish][asf-match] | 40+0.4 | **+38.7** [+33.6, +43.9] |
| Antichess | 0.3.0 | [Fairy-Stockfish][fsf-match] | 8+0.08 | **+53.6** [+42.6, +64.6] |
| Crazyhouse | 0.3.0 | [Fairy-Stockfish][fsf-match] | 8+0.08 | **+96.6** [+82.4, +111.0] |
| Three-check | 0.3.0 | [Fairy-Stockfish][fsf-match] | 8+0.08 | **+183.7** [+168.6, +199.5] |

Each match used 1,000 pairs of games from balanced Lichess openings and
one thread per engine on a Ryzen 7 7700. The Atomic and Antichess networks
have since changed.

For standard chess, we compare scores, PVs and best moves against
[Stockfish `8af363cd`][sf-ref] at fixed search limits.

<a name="getting-started"></a>

## Usage

Place the NNUE file beside `varifish` and select the variant in your UCI GUI.
For Chess960, also set `UCI_Chess960` to `true`.

| Analyse online | `UCI_Variant` | NNUE download |
| --- | --- | --- |
| [Standard chess](https://solvedchess.com/standard#analyse) | `chess` (default) | [`chess-36f9fbc7c134.nnue`][chess] |
| [Chess960](https://solvedchess.com/chess960#analyse) | `chess` | [`chess-36f9fbc7c134.nnue`][chess] |
| [Atomic](https://solvedchess.com/atomic#analyse) | `atomic` | [`atomic-73d9477660ed.nnue`][atomic] |
| [Antichess](https://solvedchess.com/antichess#analyse) | `antichess` | [`antichess-f0223e0d8dbd.nnue`][antichess] |
| [Crazyhouse](https://solvedchess.com/crazyhouse#analyse) | `crazyhouse` | [`crazyhouse-b39a7a9b9831.nnue`][crazyhouse] |
| [Three-check](https://solvedchess.com/three-check#analyse) | `3check` | [`3check-ae396b7e8123.nnue`][3check] |

Run `sh fetch.sh` in the extracted folder to download and verify all five
networks. On Windows, use Git Bash.

Set [`SyzygyPath`](docs/USAGE.md#options) to the folders of your endgame tables:
Syzygy’s for standard chess, Chess960, Atomic and Antichess, and those of
[varibases](docs/USAGE.md#varibases-tables) for the last two.

## Builds

Binaries are available for Windows x86-64, Linux x86-64 and ARM64
(glibc 2.34+), and macOS on Apple silicon.

With [Rust](https://rustup.rs), run `make build` for the host CPU.
The [build guide](docs/USAGE.md#building-from-source) covers other targets
and [WebAssembly](docs/USAGE.md#the-browser-build).

## Acknowledgements

- The [Stockfish] and [Atomic-Stockfish] developers are credited in
  [AUTHORS](docs/AUTHORS). Stockfish’s NNUE was trained on
  [Leela Chess Zero data][lc0] under the [ODbL].
- Atomic’s rules, search and tablebases originated in Belzedar’s
  [Atomic-Stockfish]. A fine-tuned version of his network scored the
  first self-play data. Later generations of varifish’s Atomic NNUE
  scored the games used to train their successors.
- [Fairy-Stockfish] contributed search code and scored training games with
  networks by nishibuya (Three-check), Belzedar (Crazyhouse) and Fabian
  Fichter (Antichess), used with permission. Antichess also used varifish
  self-play.

## License

varifish and its networks are licensed under the [GNU GPL v3 or later](LICENSE).

[Stockfish]: https://github.com/official-stockfish/Stockfish
[Atomic-Stockfish]: https://github.com/Belzedar94/Atomic-Stockfish
[Fairy-Stockfish]: https://github.com/fairy-stockfish/Fairy-Stockfish
[sf-ref]: https://github.com/official-stockfish/Stockfish/commit/8af363cdd7d1376b8fb81211508ac7df50934bd3
[asf-match]: https://github.com/Belzedar94/Atomic-Stockfish/commit/63238876
[fsf-match]: https://github.com/fairy-stockfish/Fairy-Stockfish/commit/52838835
[chess]: https://github.com/aiorla/varifish/releases/download/networks/chess-36f9fbc7c134.nnue
[atomic]: https://github.com/aiorla/varifish/releases/download/networks/atomic-73d9477660ed.nnue
[antichess]: https://github.com/aiorla/varifish/releases/download/networks/antichess-f0223e0d8dbd.nnue
[crazyhouse]: https://github.com/aiorla/varifish/releases/download/networks/crazyhouse-b39a7a9b9831.nnue
[3check]: https://github.com/aiorla/varifish/releases/download/networks/3check-ae396b7e8123.nnue
[lc0]: https://storage.lczero.org/files/training_data
[ODbL]: https://opendatacommons.org/licenses/odbl/odbl-10.txt
