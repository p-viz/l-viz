//! Debug: dump a preset's block sources and per-block errors.
//! Run: cargo run -p webgpu-milk-cli --example dump -- <file.milk> [warp|composite]

use webgpu_milk::transpile;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let file = args.get(1).expect("file");
    let only = args.get(2).cloned();
    let text = std::fs::read_to_string(file).expect("read");
    let report = transpile(&text);
    for b in &report.blocks {
        let kind = b.id.split('.').next().unwrap();
        if let Some(only) = &only {
            if only != kind {
                continue;
            }
        }
        println!(
            "----- [{kind}] transpiled={} validated={}\nerror={:?}",
            b.transpiled, b.validated, b.error
        );
        if let Some(w) = &b.wgsl {
            println!("--- wgsl ---\n{w}");
        }
    }
}
