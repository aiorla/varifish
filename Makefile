# Builds varifish for the ARCH values of Stockfish's Makefile, so that both
# build alike from the same command:
#
#     make build ARCH=x86-64-bmi2
#
# The binary is copied to ./varifish, as Stockfish's is to ./stockfish. It
# embeds no network: each variant's, chess's included, is read from a file,
# which `make net` downloads into nets/ for all of them, or `make chess-net`,
# `make atomic-net` and so on for one. TARGET cross-compiles for a Rust target, as in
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
# the same ones), of x86-64-v4, and of Ice Lake.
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
		x86-64-avx512 x86-64-vnni512 x86-64-avx512icl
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
	EXE = varifish.wasm
else
	EXE = varifish$(EXE_SUFFIX)
endif

# Each ARCH builds in its own directory, so switching does not rebuild all.
# The build names its Rust target, the machine's own without TARGET, so that
# cargo gives RUSTFLAGS to varifish alone: else build.rs gets them too, and
# it runs where it is built, which may lack the ARCH's instructions, as a
# runner without AVX-512 lacks those of x86-64-avx512.
TARGET_DIR = target/$(ARCH)
BUILD_TARGET = $(or $(TARGET),$(shell $(CARGO) -vV | sed -n 's/^host: //p'))
CARGO_BUILD = VARIFISH_PEXT="$(PEXT)" RUSTFLAGS="$(RUSTFLAGS_ARCH)" $(CARGO) build --release --locked --target-dir $(TARGET_DIR) --target $(BUILD_TARGET)
RELEASE_DIR = $(TARGET_DIR)/$(BUILD_TARGET)/release
ifdef FEATURES
	CARGO_BUILD += --features $(FEATURES)
endif

.PHONY: build bolt evalspeed tablebases net chess-net atomic-net 3check-net crazyhouse-net antichess-net clean help

ifndef UNIVERSAL_ARCHES
build:
	$(CARGO_BUILD)
	cp $(RELEASE_DIR)/$(EXE) $(EXE)
else
# A universal build, as Stockfish's x86-64-universal and arm64-universal:
# varifish's library built once for each of UNIVERSAL_ARCHES, with that
# ARCH's flags, as `make build` builds it, and its own -C metadata, so that
# each is a crate of its own whose symbols do not collide; then
# universal/main.rs, built for the baseline CPU, links them all and runs the
# fastest the processor has. rustc links it with the release profile's
# flags, as cargo would. `make -j` builds the libraries in parallel.
UNIVERSAL_RUSTC ?= rustc
UNIVERSAL_EXTERNS = $(foreach a,$(UNIVERSAL_ARCHES),--extern $(subst -,_,$(a))=$(TARGET_DIR)/$(a)/$(BUILD_TARGET)/release/libvarifish.rlib)
UNIVERSAL_FEATURES = $(foreach a,$(UNIVERSAL_ARCHES),VARIFISH_FEATURES_$(subst -,_,$(a))="$(FEATURES_$(a))")
UNIVERSAL_LINK = $(UNIVERSAL_FEATURES) $(UNIVERSAL_RUSTC) --edition=2024 --crate-name varifish \
	--crate-type bin universal/main.rs -C opt-level=3 -C panic=abort -C lto=fat \
	-C codegen-units=1 -C strip=debuginfo --target $(BUILD_TARGET) \
	$(RUSTFLAGS_ARCH) $(UNIVERSAL_LINK_FLAGS) $(UNIVERSAL_EXTERNS) -o $(UNIVERSAL_OUT)
UNIVERSAL_OUT = $(TARGET_DIR)/$(EXE)

.PHONY: $(addprefix universal-lib-,$(UNIVERSAL_ARCHES))
build: $(addprefix universal-lib-,$(UNIVERSAL_ARCHES))
	+$(UNIVERSAL_LINK)
	cp $(TARGET_DIR)/$(EXE) $(EXE)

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
	+VARIFISH_PEXT="$(PEXT)" RUSTFLAGS="$(RUSTFLAGS_ARCH) -C metadata=$(ARCH)" \
		$(CARGO) build --release --locked --lib --target-dir $(UNIVERSAL_DIR)/$(ARCH) \
		--target $(BUILD_TARGET)

# `make bolt` builds a Linux binary as `make build` does, then has BOLT lay
# its code out by a profile of the variants' benches: chess's bench, Atomic's
# bench 16 1 17, and Three-check's, Crazyhouse's and Antichess's benches,
# each on its network, which `make net` downloads into nets/. It needs
# llvm-bolt and merge-fdata, named as LLVM 20's bolt package names them. RUN_PREFIX runs the profiled binary under
# another program, as Intel's SDE runs one whose instructions the machine
# lacks, as in Stockfish's profile-build. A universal build's benches run
# with VARIFISH_ARCH set to each of BOLT_ARCHES, the builds whose code BOLT
# lays out by them: by default all of them, each skipped where the processor
# (or RUN_PREFIX) lacks its instructions. Any build left out keeps the code
# LLVM laid out.
LLVM_BOLT ?= llvm-bolt-20
MERGE_FDATA ?= merge-fdata-20
BOLT_DIR = target/$(ARCH)-bolt
BOLT_FLAGS = -reorder-blocks=ext-tsp -reorder-functions=cdsort -split-functions \
	-split-all-cold -split-eh -dyno-stats -icf=all -use-gnu-stack
BOLT_ARCHES ?= $(UNIVERSAL_ARCHES)

# The benches of one profiled run: $(1) the ARCH it runs, or none. Each
# line ends early, with success, if the processor lacks that ARCH.
BOLT_HAS = $(if $(1),VARIFISH_ARCH=$(1) $(RUN_PREFIX) $(BOLT_DIR)/instrumented quit > /dev/null 2>&1 || exit 0;)
define BOLT_BENCHES
	$(call BOLT_HAS,$(1)) printf 'setoption name EvalFile value %s\nbench\nquit\n' nets/$(CHESS_NET) \
		| $(if $(1),VARIFISH_ARCH=$(1)) $(RUN_PREFIX) $(BOLT_DIR)/instrumented > $(BOLT_DIR)/$(if $(1),$(1)-)chess.txt 2>&1
	$(call BOLT_HAS,$(1)) printf 'setoption name UCI_Variant value atomic\nsetoption name EvalFile value %s\nbench 16 1 17\nquit\n' nets/$(ATOMIC_NET) \
		| $(if $(1),VARIFISH_ARCH=$(1)) $(RUN_PREFIX) $(BOLT_DIR)/instrumented > $(BOLT_DIR)/$(if $(1),$(1)-)atomic.txt 2>&1
	$(call BOLT_HAS,$(1)) printf 'setoption name UCI_Variant value 3check\nsetoption name EvalFile value %s\nbench\nquit\n' nets/$(THREE_CHECK_NET) \
		| $(if $(1),VARIFISH_ARCH=$(1)) $(RUN_PREFIX) $(BOLT_DIR)/instrumented > $(BOLT_DIR)/$(if $(1),$(1)-)3check.txt 2>&1
	$(call BOLT_HAS,$(1)) printf 'setoption name UCI_Variant value crazyhouse\nsetoption name EvalFile value %s\nbench\nquit\n' nets/$(CRAZYHOUSE_NET) \
		| $(if $(1),VARIFISH_ARCH=$(1)) $(RUN_PREFIX) $(BOLT_DIR)/instrumented > $(BOLT_DIR)/$(if $(1),$(1)-)crazyhouse.txt 2>&1
	$(call BOLT_HAS,$(1)) printf 'setoption name UCI_Variant value antichess\nsetoption name EvalFile value %s\nbench\nquit\n' nets/$(ANTICHESS_NET) \
		| $(if $(1),VARIFISH_ARCH=$(1)) $(RUN_PREFIX) $(BOLT_DIR)/instrumented > $(BOLT_DIR)/$(if $(1),$(1)-)antichess.txt 2>&1

endef

# BOLT reads the linker's relocations, which a build of its own keeps.
ifndef UNIVERSAL_ARCHES
bolt: TARGET_DIR = target/$(ARCH)-relocs
bolt: RUSTFLAGS_ARCH += -C link-arg=-Wl,--emit-relocs
bolt: BOLT_INPUT = $(RELEASE_DIR)/$(EXE)
bolt: net
	$(CARGO_BUILD)
else
bolt: BOLT_INPUT = $(TARGET_DIR)/relocs/$(EXE)
bolt: UNIVERSAL_OUT = $(TARGET_DIR)/relocs/$(EXE)
bolt: UNIVERSAL_LINK_FLAGS = -C link-arg=-Wl,--emit-relocs
bolt: net $(addprefix universal-lib-,$(UNIVERSAL_ARCHES))
	mkdir -p $(TARGET_DIR)/relocs
	+$(UNIVERSAL_LINK)
endif
	rm -rf $(BOLT_DIR)
	mkdir -p $(BOLT_DIR)
	$(LLVM_BOLT) $(BOLT_INPUT) -instrument -o $(BOLT_DIR)/instrumented \
		--instrumentation-file=$(CURDIR)/$(BOLT_DIR)/profile.fdata \
		--instrumentation-file-append-pid > $(BOLT_DIR)/instrument.log
	$(if $(UNIVERSAL_ARCHES),$(foreach a,$(BOLT_ARCHES),$(call BOLT_BENCHES,$(a))),$(call BOLT_BENCHES,))
	$(MERGE_FDATA) $(BOLT_DIR)/profile.fdata.*.fdata > $(BOLT_DIR)/merged.fdata 2> $(BOLT_DIR)/merge.log
	$(LLVM_BOLT) $(BOLT_INPUT) -o $(EXE) \
		-data=$(BOLT_DIR)/merged.fdata $(BOLT_FLAGS) > $(BOLT_DIR)/optimize.log

# The examples: the evaluation timed along random walks, and the tablebases'
# probes
evalspeed: chess-net
	$(CARGO_BUILD) --example evalspeed
	cp $(RELEASE_DIR)/examples/evalspeed$(EXE_SUFFIX) evalspeed$(EXE_SUFFIX)

tablebases:
	$(CARGO_BUILD) --example tablebases
	cp $(RELEASE_DIR)/examples/tablebases$(EXE_SUFFIX) tablebases$(EXE_SUFFIX)

# The variants' networks, those src/evaluate.rs (chess's) and
# src/nnue/atomic.rs, threecheck.rs, crazyhouse.rs and antichess.rs name,
# which varifish's `networks` release has, each checked against its whole
# SHA-256: the builds embed none, and `make bolt` profiles each variant's
# bench on its own. Chess's is Stockfish's nn-cffaa7088d7d.nnue, unchanged.
CHESS_NET = chess-cffaa7088d7d.nnue
ATOMIC_NET = atomic-b0d279b9e021.nnue
THREE_CHECK_NET = 3check-ae396b7e8123.nnue
CRAZYHOUSE_NET = crazyhouse-b39a7a9b9831.nnue
ANTICHESS_NET = antichess-9dde4091383a.nnue
$(CHESS_NET)_SHA256 = cffaa7088d7df0b0399bab6b7cc9116f928262890d32f9d28cdfe8a118709ee4
$(ATOMIC_NET)_SHA256 = b0d279b9e02158c73f0eca6f24603c11789e3e029e39715d351a54193920a638
$(THREE_CHECK_NET)_SHA256 = ae396b7e8123fd3923ecf781ef5b58b368303f404d41a7e5bc278d9941129dd1
$(CRAZYHOUSE_NET)_SHA256 = b39a7a9b9831241fda4df559e151a754779adfa4801e78b873ef50656fb7f3ab
$(ANTICHESS_NET)_SHA256 = 9dde4091383ab6c4b4421e7ab50c20a7ebf21b307a2589eb1f4d0e4a5beaf879
VARIANT_NETS = $(CHESS_NET) $(ATOMIC_NET) $(THREE_CHECK_NET) $(CRAZYHOUSE_NET) $(ANTICHESS_NET)
NETWORKS_URL = https://github.com/aiorla/varifish/releases/download/networks

net: $(addprefix nets/,$(VARIANT_NETS))
chess-net: nets/$(CHESS_NET)
atomic-net: nets/$(ATOMIC_NET)
3check-net: nets/$(THREE_CHECK_NET)
crazyhouse-net: nets/$(CRAZYHOUSE_NET)
antichess-net: nets/$(ANTICHESS_NET)

$(addprefix nets/,$(VARIANT_NETS)): nets/%:
	@echo "Downloading $(NETWORKS_URL)/$*"
	@if curl -fsSL -o $@.part "$(NETWORKS_URL)/$*" && \
		[ "$$( (sha256sum $@.part 2>/dev/null || shasum -a 256 $@.part) | cut -c1-64)" = "$($*_SHA256)" ]; then \
		mv $@.part $@; \
	else \
		rm -f $@.part; echo "Failed to download $*" >&2; exit 1; \
	fi

clean:
	$(CARGO) clean
	rm -f varifish varifish.exe varifish.wasm evalspeed evalspeed.exe tablebases tablebases.exe

help:
	@echo "make net: download every variant's network into nets/, chess's included"
	@echo "make build ARCH=<arch>, where <arch> is one of:"
	@echo "  native (the default), x86-64, x86-64-sse41-popcnt, x86-64-avx2,"
	@echo "  x86-64-bmi2, x86-64-avx512, x86-64-vnni512, x86-64-avx512icl,"
	@echo "  apple-silicon, armv8, armv8-dotprod, wasm32, wasm32-relaxed-simd,"
	@echo "  x86-64-universal or arm64-universal (one binary that runs the fastest"
	@echo "  of the x86-64 or the ARMv8 builds the processor has)"
	@echo "make bolt ARCH=<arch>: on Linux, the build laid out by BOLT from a profile"
	@echo "  of the variants' benches (needs LLVM's bolt; RUN_PREFIX runs the profile)"
	@echo "make chess-net, atomic-net, 3check-net, crazyhouse-net or antichess-net:"
	@echo "  download that variant's network into nets/"
	@echo "make evalspeed ARCH=<arch>: the example that times the evaluation"
	@echo "make tablebases ARCH=<arch>: the example that prints the tablebases' probes"
	@echo "TARGET=<Rust target> cross-compiles, as TARGET=aarch64-unknown-linux-gnu"
	@echo "FEATURES=tune builds the search constants src/tune.rs lists as options"
