//! The program: varifish's UCI loop, which the library's `main` runs, as a
//! universal build's entry runs the one of the build it chooses.

fn main() {
    // A critical error exits at once, as Stockfish does, with any search
    // still running.
    std::process::exit(varifish::main());
}
