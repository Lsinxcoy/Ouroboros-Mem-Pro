use ouroboros_mem::{MemoryCore, QueryOpts};
fn main() {
    let path = std::env::args().nth(1).expect("usage: compat_check <db-path>");
    let core = MemoryCore::open(&path).expect("open failed");
    let n = core.store.count_items().expect("count failed");
    println!("RUST_ITEMS={n}");
    let hits = core.query("部署窗口", 4, &QueryOpts { track: Some(false), record_event: Some(false), ..Default::default() }).expect("query failed");
    println!("RUST_HITS={}", hits.len());
    for h in &hits { println!("RUST_HIT {} {:.4}", h.item.id, h.score); }
    // also list first item content if any
    let items = core.list_items(Some(3)).expect("list failed");
    for it in &items { println!("RUST_ITEM {} {} {}", it.id, it.kind, it.content); }
}
