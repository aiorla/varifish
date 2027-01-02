# Using varifish

See the [README](../README.md#getting-started) for downloads and the
network and UCI setting for each game. Standard chess works in UCI
interfaces such as [En Croissant](https://encroissant.org),
[Cute Chess](https://github.com/cutechess/cutechess),
[Nibbler](https://github.com/rooklift/nibbler) and [Arena](http://www.playwitharena.de).

## Game settings and notation

Select the game in your GUI or set `UCI_Variant` directly. Three-check,
Crazyhouse and Antichess play much more weakly without their networks.
varifish warns you when starting a search with a fallback network.

- **Chess960 (Fischer Random)** shares the chess network. Set
  `UCI_Variant` to `chess` and `UCI_Chess960` to `true`. In UCI, a
  castling move goes from the king’s square to the rook’s square.
- [**Atomic**](https://lichess.org/variant/atomic) uses `atomic`.
  Captures explode both pieces and all adjacent pieces except pawns.
- [**Three-check**](https://lichess.org/variant/threeCheck) accepts the
  remaining checks after the en passant field in FEN (`3+3` at the start,
  as on Lichess) or checks delivered at the end (`+0+0`, as in XBoard).
- [**Crazyhouse**](https://lichess.org/variant/crazyhouse) accepts pockets
  in brackets (`[QNp]`) or after an extra slash (`/QNp`). A tilde (`~`)
  marks a promoted piece. A pawn drop on e4 is `P@e4` in UCI.
- [**Antichess**](https://lichess.org/variant/antichess) requires captures
  whenever possible. There is no check or castling. Pawns can promote to a
  king (`e7e8k`). Losing all your pieces or being stalemated wins.

## Options

varifish uses Stockfish’s UCI commands. These are the main options.

| Option | Default | What it does |
| --- | --- | --- |
| `Threads` | 1 | The cores to search with. |
| `Hash` | 16 | The memory for the search, in MB. |
| `MultiPV` | 1 | The number of best lines to show. |
| `UCI_Variant` | `chess` | `chess`, `atomic`, `3check`, `crazyhouse` or `antichess`. |
| `UCI_Chess960` | `false` | Plays Chess960 (X-FEN / Shredder-FEN castling rights and king-to-rook castling moves). |
| `UCI_ShowWDL` | `false` | Reports win, draw and loss chances in search output (chess and Atomic). |
| `EvalFile` | empty | Path to a network file. Leave empty to use the game’s default network beside the program. |
| `SyzygyPath` | empty | Folders of endgame tables, separated by `:` (`;` on Windows). Syzygy tablebases: `.rtbw`/`.rtbz` for chess (up to 7 pieces), `.atbw`/`.atbz` for Atomic and `.gtbw`/`.stbw`/`.gtbz`/`.stbz` for Antichess (up to 6 pieces, which [Lichess offers](https://tablebase.lichess.ovh/tables/)). [Varibases tables](#varibases-tables) for Atomic and Antichess. None for Three-check or Crazyhouse. |
| `Syzygy50MoveRule` | `true` | Apply the 50-move rule to tablebase scores. Repetitions can still draw with this option off. |
| `nodestime` | 0 | A positive value sets the number of nodes per millisecond for clocks, increments and `movetime`. A `go nodes` limit is already in nodes. |

Win/draw/loss (WDL) tables can verify the line found by the search.
To extend the line beyond the search, varifish also needs distance-to-zeroing
(DTZ) tables, which count plies to a capture or pawn move that resets the
50-move clock, or to mate.

When the root position is in the tables, varifish searches all winning
moves together and all losing moves together. This lets it find a shorter
mate or a longer defense even when a different move resets the clock
sooner. If the search cannot establish a mate, the tablebase ranking
decides which move to play. Draws stay grouped by rank.

You can also pass a single command on the command line. For example,
`./varifish bench` runs the benchmark with the chess network beside the program.

## Varibases tables

For Atomic and Antichess varifish also reads the tables of
[varibases](https://github.com/aiorla/varibases). Each ending has up to four
files. The first two kinds work alone, together or beside Syzygy's, and the
other two add to them.

- `KRPvK.atomic.dtw.vbt` tells in how many moves a side wins. When the root
  position is in these tables, varifish shows the shortest win or the longest
  defense at once, with the whole line. A search that reaches them gets an
  exact mate score.
- `KRPvK.atomic.wdl.vbt` only tells who wins, by the 50-move rule. A lookup
  takes about half as long as in Syzygy's WDL tables, so the search asks these
  first.
- `KRPvK.atomic.dtz.vbt` tells how soon the winner can force a capture or pawn
  move and win from there. With the outcomes it does what Syzygy's DTZ tables do.
- `KRPvK.atomic.dtw50.vbt` tells how many moves longer a win takes when the
  50-move rule leaves little time. It needs the other three.

The moves to a win in a `dtw` file leave out the 50-move rule. When it could turn
the win into a draw, varifish shows the shortest win by that rule if it has all
four files. Otherwise it goes by DTZ tables. Without those it searches for a win
that stands and only reports a mate that it proves. If it finds none, it plays
the quickest win of the tables.

varibases has [all four to download](https://github.com/aiorla/varibases#download)
for all endings of up to five pieces, and can make them, from version 0.3.0 on as
this varifish needs them. Tables from before that version have another format.
varifish says so and goes on without them. The script of varibases gets the 251 MB
that tell who wins in Atomic:

```sh
sh varibases/download.sh atomic tables wdl 5
```

Then add the folder `tables` to `SyzygyPath`.

## Building from source

With `make`, `curl` and [Rust](https://rustup.rs):

```sh
make build chess-net
printf 'setoption name EvalFile value nets/chess-36f9fbc7c134.nnue\nbench\nquit\n' | ./varifish
```

`make build` builds for this computer. `make chess-net` downloads the chess
network into `nets/`. Use `make net` for all five or `make atomic-net`,
`3check-net`, `crazyhouse-net` or `antichess-net` for one. Each target
uses `data/fetch.sh` to check the files listed in `data/networks.txt`
and replace any damaged ones.

`EVALFILE` embeds a network and `EXE` sets where to put the binary:

```sh
make EXE=/path/to/varifish-atomic EVALFILE=nets/atomic-73d9477660ed.nnue
```

This build starts in the network's variant, here Atomic, and needs no
network file for it. `./varifish-atomic bench` runs the Atomic benchmark.
You can still choose another variant with `UCI_Variant` and its network
with `EvalFile`. OpenBench builds engines with this command.

Run `make help` for other targets. Releases use `ARCH=x86-64-universal`
or `ARCH=arm64-universal` to bundle builds for different CPUs. On Intel and
AMD the builds range from `x86-64` to `x86-64-avx512icl`. ARM builds use
`armv8` or `armv8-dotprod`. On Apple silicon, use `ARCH=apple-silicon`.
Two targets run every variant's benchmark to make the build faster.
`make bolt` has LLVM BOLT lay out the code, on Linux. `make pgo` has LLVM
optimise it, and needs `rustup component add llvm-tools`. Releases use
`make bolt` on Linux x86-64, `make pgo` on Linux ARM and macOS, and
`make build` on Windows.
Run `cargo test` for the test suite.

## The browser build

`web/build.sh` packages both WebAssembly builds (`ARCH=wasm32` for SIMD
and `ARCH=wasm32-relaxed-simd` for relaxed SIMD) with `web/varifish.js`
and its workers. The output directory defaults to `web/dist`.
`manifest.json` lists each game's compressed files under `games`.

```sh
rustup target add wasm32-wasip1-threads
make net
web/build.sh \
    --network chess=nets/chess-36f9fbc7c134.nnue \
    --network atomic=nets/atomic-73d9477660ed.nnue \
    --network 3check=nets/3check-ae396b7e8123.nnue \
    --network crazyhouse=nets/crazyhouse-b39a7a9b9831.nnue \
    --network antichess=nets/antichess-f0223e0d8dbd.nnue
```

Pass a different output directory as the last argument. `--tablebases DIR`
includes Atomic's 3- and 4-piece `.atbw` files. Repeat `--share DIR` to reference
identical files from a sibling build folder without copying them. See
[web/varifish.js](https://github.com/aiorla/varifish/blob/main/web/varifish.js)
for the JavaScript API. Because threads share memory, serve the page
cross-origin isolated
(`Cross-Origin-Opener-Policy: same-origin` and
`Cross-Origin-Embedder-Policy: require-corp`).
