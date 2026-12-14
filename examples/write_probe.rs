use ouroboros_mem::{MemoryCore, Source, WriteOpts};
fn main() {
    let path = std::env::args().nth(1).expect("usage: write_probe <db-path>");
    let core = MemoryCore::open(&path).expect("open failed");
    let src = Source::new("interaction", 0.9);
    let r = core.write("semantic", "Rust写入探针条目-端口8080", &src, &WriteOpts::default()).expect("write failed");
    println!("RUST_WRITE {} {}", r.id.clone().unwrap_or_default(), r.status);
}
