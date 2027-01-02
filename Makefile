# Builds varifish for the ARCH values of Stockfish's Makefile, so that both
# build alike from the same command:
#
#     make build ARCH=x86-64-bmi2
#
# The binary is copied to ./varifish, as Stockfish's is to ./stockfish. It
# embeds no network by default: each variant's, chess's included, is read
# from a file, which `make net` downloads into nets/ for all of them, or
# `make chess-net`, `make atomic-net` and so on for one. EVALFILE embeds a
# network, and the engine then starts in that network's variant. EXE names
# the binary's copy, by a full path or from this directory. So OpenBench's
# workers build it with
#
#     make EXE=<path> EVALFILE=<network>
#
# TARGET cross-compiles for a Rust target, as in
#
#     make build ARCH=armv8 TARGET=aarch64-unknown-linux-gnu
#
# The WebAssembly ARCH values build ./varifish.wasm for web pages, which
# fetch their network: with SIMD, and with relaxed SIMD's dot
# product for the browsers that have it. They need Rust's
# wasm32-wasip1-threads target, as `rustup target add` installs it.

ARCH ?= native
CARGO ?= cargo

# The x86-64 builds name their instruction sets on the generic x86-64, as
# Stockfish's builds name theirs without -march. The sets are those of
# x86-64-v2, of x86-64-v3 without FMA, as Stockfish builds avx2 and bmi2
# (where its compiler has FMA, it fuses multiply-adds, and varifish fuses
# the same ones), alone and with the dot products that Intel's processors
# without AVX-512 have since Alder Lake, of x86-64-v4, and of Ice Lake.
X86_64_V2 = +cmpxchg16b,+popcnt,+sse3,+sse4.1,+sse4.2,+ssse3
X86_64_V3 = $(X86_64_V2),+avx,+avx2,+bmi1,+bmi2,+f16c,+lzcnt,+movbe,+xsave
X86_64_V4 = $(X86_64_V3),+avx512bw,+avx512cd,+avx512dq,+avx512f,+avx512vl,+fma
X86_64_ICL = $(X86_64_V4),+adx,+aes,+avx512bitalg,+avx512ifma,+avx512vbmi,+avx512vbmi2,+avx512vnni,+avx512vpopcntdq,+gfni,+pclmulqdq,+rdrand,+rdseed,+sha,+vaes,+vpclmulqdq,+xsavec,+xsaveopt,+xsaves
X86_64_GENERIC = -C target-cpu=x86-64 -C target-feature=

# Each ARCH's instruction sets beyond its CPU's, which a universal build's
# program also checks the processor for before it runs that ARCH's code.
FEATURES_x86-64-sse41-popcnt = $(X86_64_V2)
FEATURES_x86-64-avx2 = $(X86_64_V3)
FEATURES_x86-64-bmi2 = $(X86_64_V3)
FEATURES_x86-64-avxvnni = $(X86_64_V3),+avxvnni
FEATURES_x86-64-avx512 = $(X86_64_V4)
FEATURES_x86-64-vnni512 = $(X86_64_V4),+avx512vnni
FEATURES_x86-64-avx512icl = $(X86_64_ICL)
FEATURES_armv8-dotprod = +dotprod

ifeq ($(ARCH),native)
	RUSTFLAGS_ARCH = -C target-cpu=native
else ifeq ($(ARCH),x86-64)
	RUSTFLAGS_ARCH = -C target-cpu=x86-64
else ifeq ($(ARCH),x86-64-sse41-popcnt)
	RUSTFLAGS_ARCH = $(X86_64_GENERIC)$(FEATURES_$(ARCH))
else ifeq ($(ARCH),x86-64-avx2)
	RUSTFLAGS_ARCH = $(X86_64_GENERIC)$(FEATURES_$(ARCH))
	PEXT = no
else ifeq ($(ARCH),x86-64-bmi2)
	RUSTFLAGS_ARCH = $(X86_64_GENERIC)$(FEATURES_$(ARCH))
	PEXT = yes
else ifeq ($(ARCH),x86-64-avxvnni)
	RUSTFLAGS_ARCH = $(X86_64_GENERIC)$(FEATURES_$(ARCH))
	PEXT = yes
else ifeq ($(ARCH),x86-64-avx512)
	RUSTFLAGS_ARCH = $(X86_64_GENERIC)$(FEATURES_$(ARCH))
	PEXT = yes
else ifeq ($(ARCH),x86-64-vnni512)
	RUSTFLAGS_ARCH = $(X86_64_GENERIC)$(FEATURES_$(ARCH))
	PEXT = yes
else ifeq ($(ARCH),x86-64-avx512icl)
	RUSTFLAGS_ARCH = $(X86_64_GENERIC)$(FEATURES_$(ARCH))
	PEXT = yes
else ifeq ($(ARCH),apple-silicon)
	RUSTFLAGS_ARCH = -C target-cpu=apple-m1
else ifeq ($(ARCH),armv8)
	RUSTFLAGS_ARCH = -C target-cpu=generic
else ifeq ($(ARCH),armv8-dotprod)
	RUSTFLAGS_ARCH = -C target-cpu=generic -C target-feature=$(FEATURES_$(ARCH))
else ifeq ($(ARCH),x86-64-universal)
	UNIVERSAL_ARCHES = x86-64 x86-64-sse41-popcnt x86-64-avx2 x86-64-bmi2 \
		x86-64-avxvnni x86-64-avx512 x86-64-vnni512 x86-64-avx512icl
	RUSTFLAGS_ARCH = -C target-cpu=x86-64
else ifeq ($(ARCH),arm64-universal)
	UNIVERSAL_ARCHES = armv8 armv8-dotprod
	RUSTFLAGS_ARCH = -C target-cpu=generic
else ifeq ($(ARCH),wasm32)
	RUSTFLAGS_ARCH = -C target-feature=+simd128 $(RUSTFLAGS_WASM)
	TARGET = wasm32-wasip1-threads
else ifeq ($(ARCH),wasm32-relaxed-simd)
	RUSTFLAGS_ARCH = -C target-feature=+simd128,+relaxed-simd $(RUSTFLAGS_WASM)
	TARGET = wasm32-wasip1-threads
else
	$(error Unsupported ARCH '$(ARCH)'; see 'make help')
endif

# A WebAssembly build may use all 4 GB of memory; the page that starts it
# gives it a memory of the size it chooses.
RUSTFLAGS_WASM = -C link-arg=--max-memory=4294967296

# Windows binaries, built there or cross-compiled, end in .exe, and carry
# their C runtime, which not every Windows has.
ifneq ($(findstring windows,$(TARGET)),)
	EXE_SUFFIX = .exe
else ifeq ($(TARGET)$(OS),Windows_NT)
	EXE_SUFFIX = .exe
endif
ifeq ($(EXE_SUFFIX),.exe)
	RUSTFLAGS_ARCH += -C target-feature=+crt-static
endif

ifeq ($(TARGET),wasm32-wasip1-threads)
	BIN = varifish.wasm
else
	BIN = varifish$(EXE_SUFFIX)
endif
# Cargo and rustc build BIN, which is then copied to EXE.
EXE = $(BIN)

# Each ARCH builds in its own directory, so switching does not rebuild all.
# The build names its Rust target, the machine's own without TARGET, so that
# cargo gives RUSTFLAGS to varifish alone: else build.rs gets them too, and
# it runs where it is built, which may lack the ARCH's instructions, as a
# runner without AVX-512 lacks those of x86-64-avx512.
TARGET_DIR = target/$(ARCH)
HOST_TARGET = $(shell $(CARGO) -vV | sed -n 's/^host: //p')
BUILD_TARGET = $(or $(TARGET),$(HOST_TARGET))
CARGO_FEATURES = $(if $(FEATURES),--features $(FEATURES))
# On x86-64 Linux Rust builds position-independent executables. Without that,
# as Stockfish builds there, the lookup tables are indexed directly. The
# program's address is then not randomized.
RUSTFLAGS_ARCH += $(if $(findstring x86_64-unknown-linux,$(BUILD_TARGET)),-C relocation-model=static)
RUSTFLAGS_BUILD = $(RUSTFLAGS_ARCH) $(PGO_FLAGS) $(LINK_FLAGS)
BUILD_ENV = VARIFISH_PEXT="$(PEXT)" VARIFISH_EVALFILE="$(EVALFILE)"
CARGO_BUILD = $(BUILD_ENV) RUSTFLAGS="$(RUSTFLAGS_BUILD)" $(CARGO) build --release --locked --target-dir $(TARGET_DIR) --target $(BUILD_TARGET) $(CARGO_FEATURES)
RELEASE_DIR = $(TARGET_DIR)/$(BUILD_TARGET)/release

.PHONY: build bolt pgo net chess-net atomic-net 3check-net crazyhouse-net antichess-net clean help

ifndef UNIVERSAL_ARCHES
build:
	$(CARGO_BUILD)
	cp $(RELEASE_DIR)/$(BIN) "$(EXE)"
else
# Each of its libraries would hold a copy of the network.
ifneq ($(EVALFILE),)
  $(error EVALFILE takes a single ARCH, not '$(ARCH)')
endif

# A universal build, as Stockfish's x86-64-universal and arm64-universal:
# varifish's library built once for each of UNIVERSAL_ARCHES, with that
# ARCH's flags, as `make build` builds it, and its own -C metadata, so that
# each is a crate of its own whose symbols do not collide; then
# src/universal.rs, built for the baseline CPU, links them all and runs the
# fastest the processor has. rustc links it with the release profile's
# flags, as cargo would. `make -j` builds the libraries in parallel.
UNIVERSAL_RUSTC ?= rustc
UNIVERSAL_EXTERNS = $(foreach a,$(UNIVERSAL_ARCHES),--extern $(subst -,_,$(a))=$(TARGET_DIR)/$(a)/$(BUILD_TARGET)/release/libvarifish.rlib)
UNIVERSAL_FEATURES = $(foreach a,$(UNIVERSAL_ARCHES),VARIFISH_FEATURES_$(subst -,_,$(a))="$(FEATURES_$(a))")
UNIVERSAL_LINK = $(UNIVERSAL_FEATURES) $(UNIVERSAL_RUSTC) --edition=2024 --crate-name varifish \
	--crate-type bin src/universal.rs -C opt-level=3 -C panic=abort -C lto=fat \
	-C codegen-units=1 -C strip=debuginfo --target $(BUILD_TARGET) \
	$(RUSTFLAGS_BUILD) $(UNIVERSAL_EXTERNS) -o $(TARGET_DIR)/$(BIN)

.PHONY: $(addprefix universal-lib-,$(UNIVERSAL_ARCHES))
build: $(addprefix universal-lib-,$(UNIVERSAL_ARCHES))
	+$(UNIVERSAL_LINK)
	cp $(TARGET_DIR)/$(BIN) "$(EXE)"

$(addprefix universal-lib-,$(UNIVERSAL_ARCHES)): universal-lib-%:
	$(MAKE) --no-print-directory universal-lib ARCH=$* TARGET=$(BUILD_TARGET) \
		UNIVERSAL_DIR=$(TARGET_DIR)
endif

# The ARCH values a universal build holds, none for another, for scripts
# that check each
.PHONY: universal-arches universal-lib
universal-arches:
	@echo $(UNIVERSAL_ARCHES)

# One ARCH's library for a universal build, in UNIVERSAL_DIR/ARCH
universal-lib:
	+VARIFISH_PEXT="$(PEXT)" RUSTFLAGS="$(RUSTFLAGS_BUILD) -C metadata=$(ARCH)" \
		$(CARGO) build --release --locked --lib --target-dir $(UNIVERSAL_DIR)/$(ARCH) \
		--target $(BUILD_TARGET)

# `make pgo` builds as `make build` does, but has LLVM optimize by a profile of
# the variants' benches: chess's bench, Atomic's bench 16 1 17, and
# Three-check's, Crazyhouse's and Antichess's benches, each on its network,
# which `make net` downloads into nets/. It needs llvm-profdata of rustc's own
# LLVM, which `rustup component add llvm-tools` installs. RUN_PREFIX runs the
# profiled binary under another program, as Intel's SDE runs one whose
# instructions the machine lacks, as in Stockfish's profile-build. A universal
# build's benches run with VARIFISH_ARCH set to each of PROFILE_ARCHES, by
# default all it holds, each skipped where the processor (or RUN_PREFIX) lacks
# its instructions: its library is then built without a profile, for one that
# counts nothing would have LLVM take all of its code for cold.
PROFILE_ARCHES ?= $(UNIVERSAL_ARCHES)

# The benches of one profiled run: $(1) the binary, $(2) the log directory,
# $(3) the ARCH for VARIFISH_ARCH (or empty), $(4) extra env vars (or empty).
# Each line ends early, with success, if the processor lacks that ARCH.
PROFILE_HAS = $(if $(3),VARIFISH_ARCH=$(3) $(RUN_PREFIX) $(1) quit > /dev/null 2>&1 || exit 0;)
PROFILE_RUN = $(4) $(if $(3),VARIFISH_ARCH=$(3)) $(RUN_PREFIX) $(1)
network = nets/$(shell awk '$$1 == "$(1)" {print $$2}' data/networks.txt)
define PROFILE_BENCHES
	$(call PROFILE_HAS,$(1),$(2),$(3)) printf 'setoption name EvalFile value %s\nbench\nquit\n' $(call network,chess) \
		| $(call PROFILE_RUN,$(1),$(2),$(3),$(4)) > $(2)/$(if $(3),$(3)-)chess.txt 2>&1
	$(call PROFILE_HAS,$(1),$(2),$(3)) printf 'setoption name UCI_Variant value atomic\nsetoption name EvalFile value %s\nbench 16 1 17\nquit\n' $(call network,atomic) \
		| $(call PROFILE_RUN,$(1),$(2),$(3),$(4)) > $(2)/$(if $(3),$(3)-)atomic.txt 2>&1
	$(call PROFILE_HAS,$(1),$(2),$(3)) printf 'setoption name UCI_Variant value 3check\nsetoption name EvalFile value %s\nbench\nquit\n' $(call network,3check) \
		| $(call PROFILE_RUN,$(1),$(2),$(3),$(4)) > $(2)/$(if $(3),$(3)-)3check.txt 2>&1
	$(call PROFILE_HAS,$(1),$(2),$(3)) printf 'setoption name UCI_Variant value crazyhouse\nsetoption name EvalFile value %s\nbench\nquit\n' $(call network,crazyhouse) \
		| $(call PROFILE_RUN,$(1),$(2),$(3),$(4)) > $(2)/$(if $(3),$(3)-)crazyhouse.txt 2>&1
	$(call PROFILE_HAS,$(1),$(2),$(3)) printf 'setoption name UCI_Variant value antichess\nsetoption name EvalFile value %s\nbench\nquit\n' $(call network,antichess) \
		| $(call PROFILE_RUN,$(1),$(2),$(3),$(4)) > $(2)/$(if $(3),$(3)-)antichess.txt 2>&1

endef
# All of them: $(1) the binary, $(2) the log directory, $(3) extra env vars.
PROFILE_ALL = $(if $(UNIVERSAL_ARCHES),$(foreach a,$(PROFILE_ARCHES),$(call PROFILE_BENCHES,$(1),$(2),$(a),$(3))),$(call PROFILE_BENCHES,$(1),$(2),,$(3)))

# The steps of a profile-guided build, each a make of its own that names the
# step: `generate` builds the binary that writes the profile and `use` the one
# that LLVM optimizes by it. On x86-64, LLVM peeling the first iterations off
# the loops that the profile finds short costs more than the rest gains, as
# GCC's peeling costs Stockfish.
RUSTC ?= rustc
HOST_EXE_SUFFIX = $(if $(findstring windows,$(HOST_TARGET)),.exe)
LLVM_PROFDATA ?= $(shell $(RUSTC) --print sysroot)/lib/rustlib/$(HOST_TARGET)/bin/llvm-profdata$(HOST_EXE_SUFFIX)
PGO_DIR = target/$(ARCH)-pgo
PGO_FLAGS_generate = -C profile-generate=$(PGO_DIR)
PGO_FLAGS_use = $(if $(wildcard $(PGO_DIR)/$(if $(UNIVERSAL_DIR),$(ARCH)-)chess.txt),-C profile-use=$(PGO_DIR)/merged.profdata) \
	$(if $(findstring x86_64,$(BUILD_TARGET)),-C llvm-args=-unroll-allow-peeling=false)
PGO_FLAGS = $(PGO_FLAGS_$(PGO_STEP))

pgo: net
	@test -x "$(LLVM_PROFDATA)" || { echo "llvm-profdata not found at $(LLVM_PROFDATA); install with: rustup component add llvm-tools" >&2; exit 1; }
	rm -rf $(PGO_DIR)
	mkdir -p $(PGO_DIR)
	+$(MAKE) build PGO_STEP=generate PGO_DIR=$(PGO_DIR) TARGET_DIR=$(PGO_DIR)-gen EXE=$(PGO_DIR)/$(BIN)
	$(call PROFILE_ALL,$(PGO_DIR)/$(BIN),$(PGO_DIR),LLVM_PROFILE_FILE=$(PGO_DIR)/%p-%m.profraw)
	"$(LLVM_PROFDATA)" merge -o $(PGO_DIR)/merged.profdata $(PGO_DIR)/*.profraw
	+$(MAKE) build PGO_STEP=use PGO_DIR=$(PGO_DIR) TARGET_DIR=$(PGO_DIR)-use

# `make bolt` has BOLT lay out the code of `make build`'s Linux binary by a
# profile of the same benches. It needs llvm-bolt and merge-fdata, named as
# LLVM 20's bolt package names them, and the linker's relocations, which the
# binary then keeps. The builds of a universal binary whose benches do not run
# keep the code LLVM laid out.
LLVM_BOLT ?= llvm-bolt-20
MERGE_FDATA ?= merge-fdata-20
BOLT_DIR = target/$(ARCH)-bolt
BOLT_FLAGS = -reorder-blocks=ext-tsp -reorder-functions=cdsort -split-functions \
	-split-all-cold -split-eh -dyno-stats -icf=all -use-gnu-stack

bolt: net
	rm -rf $(BOLT_DIR)
	mkdir -p $(BOLT_DIR)
	+$(MAKE) build TARGET_DIR=target/$(ARCH)-relocs EXE=$(BOLT_DIR)/$(BIN) LINK_FLAGS="-C link-arg=-Wl,--emit-relocs"
	$(LLVM_BOLT) $(BOLT_DIR)/$(BIN) -instrument -o $(BOLT_DIR)/instrumented \
		--instrumentation-file=$(CURDIR)/$(BOLT_DIR)/profile.fdata \
		--instrumentation-file-append-pid > $(BOLT_DIR)/instrument.log
	$(call PROFILE_ALL,$(BOLT_DIR)/instrumented,$(BOLT_DIR),)
	$(MERGE_FDATA) $(BOLT_DIR)/profile.fdata.*.fdata > $(BOLT_DIR)/merged.fdata 2> $(BOLT_DIR)/merge.log
	$(LLVM_BOLT) $(BOLT_DIR)/$(BIN) -o "$(EXE)" \
		-data=$(BOLT_DIR)/merged.fdata $(BOLT_FLAGS) > $(BOLT_DIR)/optimize.log

# Each request checks the cached file too. NETWORKS_URL can point at a mirror.
net: chess-net atomic-net 3check-net crazyhouse-net antichess-net
chess-net atomic-net 3check-net crazyhouse-net antichess-net: %-net:
	@VARIFISH_NETWORKS="$(or $(NETWORKS_URL),$(VARIFISH_NETWORKS))" sh data/fetch.sh nets $*

clean:
	$(CARGO) clean
	rm -f varifish varifish.exe varifish.wasm

help:
	@echo "make net: download every variant's network into nets/, chess's included"
	@echo "make build ARCH=<arch>, where <arch> is one of:"
	@echo "  native (the default), x86-64, x86-64-sse41-popcnt, x86-64-avx2,"
	@echo "  x86-64-bmi2, x86-64-avxvnni, x86-64-avx512, x86-64-vnni512,"
	@echo "  x86-64-avx512icl, apple-silicon, armv8, armv8-dotprod, wasm32,"
	@echo "  wasm32-relaxed-simd,"
	@echo "  x86-64-universal or arm64-universal (one binary that runs the fastest"
	@echo "  of the x86-64 or the ARMv8 builds the processor has)"
	@echo "make pgo ARCH=<arch>: the build optimized by a profile of the variants'"
	@echo "  benches (needs rustup's llvm-tools component; RUN_PREFIX runs them)"
	@echo "make bolt ARCH=<arch>: on Linux, the build laid out by BOLT from such a"
	@echo "  profile instead (needs LLVM's bolt)"
	@echo "make chess-net, atomic-net, 3check-net, crazyhouse-net or antichess-net:"
	@echo "  download that variant's network into nets/"
	@echo "EVALFILE=<network> embeds a network, whose variant the engine starts in"
	@echo "EXE=<path> names the binary, by default ./varifish"
	@echo "TARGET=<Rust target> cross-compiles, as TARGET=aarch64-unknown-linux-gnu"
	@echo "FEATURES=tune builds the search constants src/tune.rs lists as options"
