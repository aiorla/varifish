#!/bin/sh
# Builds varifish for web pages: its two WebAssembly builds, from `make build
# ARCH=wasm32` and `ARCH=wasm32-relaxed-simd`, which play every variant, with
# the scripts that run them (uci-worker.js, varifish.js and
# varifish-worker.js), in a folder named after their contents, so that
# browsers never mix two builds; and the files the engine opens for each
# variant given: its network, and for Atomic the 3-4 piece tables of wins and
# losses from the tablebases given, if any (1.2 MB). Into web/dist, or into
# the directory given. manifest.json names them all, each variant's under
# `games`, and a page fetches it fresh and loads its variant's files alone;
# each file but the tables has a gzipped copy beside it, for servers that
# send it compressed (Atomic's network, atomic-b0d279b9e021, shrinks from 138
# to 92 MB).
#
# --network VARIANT=FILE gives a variant's network, as `UCI_Variant` names
# the variant: `atomic`, `chess` (Chess960's too, with `UCI_Chess960`),
# `3check`, `crazyhouse` or `antichess`; `make net` downloads each into nets/.
# A variant without a network is left out.
#
# With --share DIR, a folder served beside the one built (another engine's
# build, as provari's), a file whose bytes that folder already holds is named
# there rather than copied, so that a browser fetches it once for both pages;
# one that differs is copied. --share may be given more than once, and the
# build says which files it shares.
# Usage: web/build.sh --network VARIANT=FILE... [--tablebases DIR] [--share DIR]... [OUT]
set -e
usage() {
  echo "usage: web/build.sh --network VARIANT=FILE... [--tablebases DIR] [--share DIR]... [OUT]" >&2
  exit 2
}
# Paths given are taken from where the script is called.
absolute() {
  case $1 in
    /*) echo "$1" ;;
    *) echo "$PWD/$1" ;;
  esac
}
# The variants, as UCI_Variant names them.
games="atomic chess 3check crazyhouse antichess"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
tablebases=
shares=
out=
while [ $# -gt 0 ]; do
  case $1 in
    --network)
      [ $# -gt 1 ] || usage
      game=${2%%=*}
      file=${2#*=}
      case " $games " in
        *" $game "*) ;;
        *)
          echo "--network is for one of: $games" >&2
          exit 2
          ;;
      esac
      [ "$file" != "$2" ] && [ -n "$file" ] || usage
      absolute "$file" > "$work/network-$game"
      shift
      ;;
    --tablebases | --share)
      [ $# -gt 1 ] || usage
      path=$(absolute "$2")
      case $1 in
        --tablebases) tablebases=$path ;;
        --share) shares="$shares ${path%/}" ;;
      esac
      shift
      ;;
    -*) usage ;;
    *) out=$(absolute "$1") ;;
  esac
  shift
done
cd "$(dirname "$0")/.."
out=${out:-$PWD/web/dist}
out=${out%/}
given=
for game in $games; do
  if [ -f "$work/network-$game" ]; then
    if [ ! -f "$(cat "$work/network-$game")" ]; then
      echo "no such network: $(cat "$work/network-$game")" >&2
      exit 1
    fi
    given="$given $game"
  fi
done
[ -n "$given" ] || usage
if [ -n "$tablebases" ] && { [ ! -d "$tablebases" ] || [ ! -f "$work/network-atomic" ]; }; then
  echo "--tablebases needs its directory and Atomic's network (--network atomic=FILE)" >&2
  exit 1
fi
# A shared folder's files are named from the build's folder, as its siblings.
for share in $shares; do
  if [ ! -d "$share" ] || [ "$(dirname "$share")" != "$(dirname "$out")" ]; then
    echo "--share names a folder beside $out: $share" >&2
    exit 1
  fi
done
if command -v sha256sum >/dev/null 2>&1; then
  sha256() { sha256sum "$@"; }
elif command -v shasum >/dev/null 2>&1; then
  sha256() { shasum -a 256 "$@"; }
else
  echo "needs sha256sum or shasum" >&2
  exit 1
fi
digest() { sha256 "$1" | cut -c1-64; }

mkdir "$work/engine"
make build ARCH=wasm32
cp varifish.wasm "$work/engine/varifish-wasm32.wasm"
make build ARCH=wasm32-relaxed-simd
cp varifish.wasm "$work/engine/varifish-wasm32-relaxed-simd.wasm"
cp web/uci-worker.js web/varifish.js web/varifish-worker.js "$work/engine/"
engine=engine-$(cat "$work"/engine/* | sha256 | cut -c1-12)

mkdir -p "$out"
rm -rf "$out"/engine-* "$out"/network-*.nnue* "$out/tables" "$out/manifest.json"
mkdir "$out/$engine"
cp "$work"/engine/* "$out/$engine/"
gzip -9 -k -n "$out/$engine"/*

# The shared folders' files by their SHA-256, with their paths from the
# build's folder.
: > "$work/shared"
for share in $shares; do
  find "$share" -type f ! -name '*.gz' | while read -r file; do
    echo "$(digest "$file") ../$(basename "$share")/${file#"$share"/}"
  done >> "$work/shared"
done
# Prints the URL that the manifest names a file by, from the build's folder:
# a shared folder's file of the same bytes, if any, or else its copy at PATH
# in the build, which a file given twice shares.
place() {
  found=$(grep -m 1 "^$(digest "$1") " "$work/shared" | cut -d' ' -f2-)
  if [ -n "$found" ]; then
    echo "shares $found" >&2
    echo "$found"
    return
  fi
  if [ ! -f "$out/$2" ]; then
    mkdir -p "$(dirname "$out/$2")"
    cp "$1" "$out/$2"
    echo "copies $2" >&2
  fi
  echo "$2"
}

# Each variant's files: its network, under the name its file has, which
# EvalFile names, with its size decompressed, for a page's progress; and
# Atomic's tables.
entries=
for game in $given; do
  network=$(cat "$work/network-$game")
  url=$(place "$network" "network-$(digest "$network" | cut -c1-12).nnue")
  case $url in
    ../*) ;;
    *) [ -f "$out/$url.gz" ] || gzip -9 -k -n "$out/$url" ;;
  esac
  bytes=$(wc -c < "$network" | tr -d ' ')
  tables=
  if [ "$game" = atomic ] && [ -n "$tablebases" ]; then
    for table in "$tablebases"/*.atbw; do
      name=$(basename "$table")
      pieces=$(printf %s "${name%.*}" | tr -d v | wc -c)
      if [ -f "$table" ] && [ "$pieces" -le 4 ]; then
        tables="$tables${tables:+, }{\"name\": \"$name\", \"url\": \"$(place "$table" "tables/$name")\"}"
      fi
    done
    if [ -z "$tables" ]; then
      echo "no tables of 3 or 4 pieces (.atbw) in $tablebases" >&2
      exit 1
    fi
  fi
  entries="$entries${entries:+, }\"$game\": {\"network\": {\"name\": \"$(basename "$network")\", \"url\": \"$url\", \"bytes\": $bytes}, \"tables\": [$tables]}"
done

cat > "$out/manifest.json" <<JSON
{"engine": "$engine/uci-worker.js", "wasm": "$engine/varifish-wasm32.wasm", "relaxed": "$engine/varifish-wasm32-relaxed-simd.wasm", "games": {$entries}}
JSON
ls -la "$out/$engine"
