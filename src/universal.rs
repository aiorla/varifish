//! The universal build's standalone program (compiled directly by the
//! Makefile, not a module of `lib.rs`), after Stockfish's
//! `universal/entry_x86.cpp` and `entry_arm64.cpp`: it links one varifish
//! library per ARCH, each
//! compiled with that ARCH's instructions, and runs the `main` of the fastest
//! one the processor has, chosen once as it starts, so the search runs that
//! build's own code. The Makefile builds it (`make build
//! ARCH=x86-64-universal` or `ARCH=arm64-universal`) and names each ARCH's
//! instructions in `VARIFISH_FEATURES_<arch>`, as it builds that ARCH's library
//! with them.
//!
//! `VARIFISH_ARCH`, set to an ARCH's name, runs that build instead, if the
//! processor has its instructions: for tests and timings of each one.

use std::process::exit;

/// An ARCH the binary holds: its name, the instructions its build was
/// compiled with, and its `main`.
struct Build {
    name: &'static str,
    features: &'static str,
    main: fn() -> i32,
}

#[cfg(target_arch = "x86_64")]
const BUILDS: &[Build] = &[
    Build {
        name: "x86-64",
        features: "",
        main: x86_64::main,
    },
    Build {
        name: "x86-64-sse41-popcnt",
        features: env!("VARIFISH_FEATURES_x86_64_sse41_popcnt"),
        main: x86_64_sse41_popcnt::main,
    },
    Build {
        name: "x86-64-avx2",
        features: env!("VARIFISH_FEATURES_x86_64_avx2"),
        main: x86_64_avx2::main,
    },
    Build {
        name: "x86-64-bmi2",
        features: env!("VARIFISH_FEATURES_x86_64_bmi2"),
        main: x86_64_bmi2::main,
    },
    Build {
        name: "x86-64-avxvnni",
        features: env!("VARIFISH_FEATURES_x86_64_avxvnni"),
        main: x86_64_avxvnni::main,
    },
    Build {
        name: "x86-64-avx512",
        features: env!("VARIFISH_FEATURES_x86_64_avx512"),
        main: x86_64_avx512::main,
    },
    Build {
        name: "x86-64-vnni512",
        features: env!("VARIFISH_FEATURES_x86_64_vnni512"),
        main: x86_64_vnni512::main,
    },
    Build {
        name: "x86-64-avx512icl",
        features: env!("VARIFISH_FEATURES_x86_64_avx512icl"),
        main: x86_64_avx512icl::main,
    },
];

#[cfg(target_arch = "aarch64")]
const BUILDS: &[Build] = &[
    Build {
        name: "armv8",
        features: "",
        main: armv8::main,
    },
    Build {
        name: "armv8-dotprod",
        features: env!("VARIFISH_FEATURES_armv8_dotprod"),
        main: armv8_dotprod::main,
    },
];

/// Whether the processor, and the system for the registers it saves, has
/// the instruction set that `-C target-feature` names `feature`, or None for
/// a name this program does not know.
#[cfg(target_arch = "x86_64")]
fn detected(feature: &str) -> Option<bool> {
    use std::arch::is_x86_feature_detected as has;
    Some(match feature {
        "adx" => has!("adx"),
        "aes" => has!("aes"),
        "avx" => has!("avx"),
        "avx2" => has!("avx2"),
        "avx512bitalg" => has!("avx512bitalg"),
        "avx512bw" => has!("avx512bw"),
        "avx512cd" => has!("avx512cd"),
        "avx512dq" => has!("avx512dq"),
        "avx512f" => has!("avx512f"),
        "avx512ifma" => has!("avx512ifma"),
        "avx512vbmi" => has!("avx512vbmi"),
        "avx512vbmi2" => has!("avx512vbmi2"),
        "avx512vl" => has!("avx512vl"),
        "avx512vnni" => has!("avx512vnni"),
        "avx512vpopcntdq" => has!("avx512vpopcntdq"),
        "avxvnni" => has!("avxvnni"),
        "bmi1" => has!("bmi1"),
        "bmi2" => has!("bmi2"),
        "cmpxchg16b" => has!("cmpxchg16b"),
        "f16c" => has!("f16c"),
        "fma" => has!("fma"),
        "gfni" => has!("gfni"),
        "lzcnt" => has!("lzcnt"),
        "movbe" => has!("movbe"),
        "pclmulqdq" => has!("pclmulqdq"),
        "popcnt" => has!("popcnt"),
        "rdrand" => has!("rdrand"),
        "rdseed" => has!("rdseed"),
        "sha" => has!("sha"),
        "sse3" => has!("sse3"),
        "sse4.1" => has!("sse4.1"),
        "sse4.2" => has!("sse4.2"),
        "ssse3" => has!("ssse3"),
        "vaes" => has!("vaes"),
        "vpclmulqdq" => has!("vpclmulqdq"),
        "xsave" => has!("xsave"),
        "xsavec" => has!("xsavec"),
        "xsaveopt" => has!("xsaveopt"),
        "xsaves" => has!("xsaves"),
        _ => return None,
    })
}

#[cfg(target_arch = "aarch64")]
fn detected(feature: &str) -> Option<bool> {
    use std::arch::is_aarch64_feature_detected as has;
    Some(match feature {
        "dotprod" => has!("dotprod"),
        _ => return None,
    })
}

/// The instruction sets the build was compiled with, beyond its CPU's.
fn instruction_sets(build: &Build) -> impl Iterator<Item = &'static str> {
    build
        .features
        .split(',')
        .filter_map(|f| f.strip_prefix('+'))
}

/// Whether the processor has every instruction set the build was compiled
/// with.
fn runs(build: &Build) -> bool {
    instruction_sets(build).all(|feature| detected(feature) == Some(true))
}

/// Whether this is an AMD Excavator, Zen 1 or Zen 2 (families 21 and 23),
/// whose pext and pdep run in slow microcode: those take the avx2 build, as
/// Stockfish's `has_slow_bmi2` sends them.
#[cfg(target_arch = "x86_64")]
fn has_slow_bmi2() -> bool {
    use std::arch::x86_64::__cpuid;
    let vendor = __cpuid(0);
    let amd = (vendor.ebx, vendor.edx, vendor.ecx) == (0x6874_7541, 0x6974_6e65, 0x444d_4163);
    let eax = __cpuid(1).eax;
    let family = (eax >> 8) & 0xf;
    let family = if family == 0xf {
        family + ((eax >> 20) & 0xff)
    } else {
        family
    };
    amd && (family == 21 || family == 23)
}

/// The fastest build the processor runs: the last of `BUILDS` that it runs,
/// but the one that uses pext where that is slow. A processor may lack the
/// instructions of a build and still run a later one, as those with AVX-512
/// before Sapphire Rapids and Zen 5 lack AVX-VNNI.
fn choose() -> &'static Build {
    let fast = |build: &Build| {
        #[cfg(target_arch = "x86_64")]
        if build.name == "x86-64-bmi2" && has_slow_bmi2() {
            return false;
        }
        runs(build)
    };
    let fastest = BUILDS.iter().rev().find(|build| fast(build));
    fastest.unwrap_or(&BUILDS[0])
}

fn main() {
    // Every name is checked, so that one this program does not know fails
    // on any processor rather than only on those that reach its build.
    for build in BUILDS {
        if let Some(feature) = instruction_sets(build).find(|f| detected(f).is_none()) {
            eprintln!(
                "varifish: unknown instruction set {feature} in {}",
                build.name
            );
            exit(1);
        }
    }
    let build = match std::env::var("VARIFISH_ARCH") {
        Ok(name) if !name.is_empty() => match BUILDS.iter().find(|build| build.name == name) {
            Some(build) if runs(build) => build,
            Some(_) => {
                eprintln!("varifish: this processor cannot run the {name} build");
                exit(1)
            }
            None => {
                let names: Vec<&str> = BUILDS.iter().map(|build| build.name).collect();
                eprintln!("varifish: no {name} build here, only {}", names.join(", "));
                exit(1)
            }
        },
        _ => choose(),
    };
    // A critical error exits at once, as Stockfish does, with any search
    // still running.
    exit((build.main)());
}
