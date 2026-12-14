//! Build helper: `cargo build --features python --release` produces the
//! cdylib; this bin simply re-exports nothing at runtime — the Python
//! extension module is `ouroboros_mem_rust` (see src/pybridge.rs).
fn main() {
    println!("ouroboros_mem_rust PyO3 bridge (build with --features python)");
}
