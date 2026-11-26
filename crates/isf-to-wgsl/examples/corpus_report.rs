//! Corpus measurement: run parse -> AST -> WGSL codegen -> naga validation over
//! every `.fs` file under a directory (recursively) and print a summary report
//! plus per-file failures.
//!
//! ```
//! cargo run -p isf-to-wgsl --example corpus-report -- <dir>
//! ```

use std::path::Path;

fn validate(wgsl: &str) -> Result<(), String> {
    let module = naga::front::wgsl::parse_str(wgsl).map_err(|e| format!("wgsl parse: {e:?}"))?;
    let mut v = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    v.validate(&module)
        .map(|_| ())
        .map_err(|e| format!("naga: {e:?}"))
}

fn main() {
    let dir = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: corpus-report <dir>");
        std::process::exit(2);
    });
    let mut files: Vec<std::path::PathBuf> = Vec::new();
    fn walk(d: &Path, out: &mut Vec<std::path::PathBuf>) {
        if let Ok(rd) = std::fs::read_dir(d) {
            for e in rd.flatten() {
                if e.path().is_dir() {
                    walk(&e.path(), out);
                } else if e.path().extension().is_some_and(|x| x == "fs") {
                    out.push(e.path());
                }
            }
        }
    }
    walk(Path::new(&dir), &mut files);
    files.sort();
    let total = files.len();

    let mut parsed = 0usize;
    let mut generated = 0usize;
    let mut validated = 0usize;
    let mut fails: Vec<(String, String)> = Vec::new();

    for f in &files {
        let text = std::fs::read_to_string(f).unwrap_or_default();
        let program = match isf_frontend::parse_shader(&text) {
            Ok(p) => {
                parsed += 1;
                p
            }
            Err(e) => {
                fails.push((f.display().to_string(), format!("parse: {e}")));
                continue;
            }
        };
        let wgsl = match l_viz_isf_to_wgsl::render_wgsl(&program) {
            Ok(w) => {
                generated += 1;
                w
            }
            Err(e) => {
                fails.push((f.display().to_string(), format!("codegen: {e}")));
                continue;
            }
        };
        match validate(&wgsl) {
            Ok(()) => validated += 1,
            Err(e) => fails.push((f.display().to_string(), e)),
        }
    }

    let pct = |n: usize| {
        if total == 0 {
            0.0
        } else {
            100.0 * n as f64 / total as f64
        }
    };
    println!("parse:    {parsed}/{total} ({:.2}%)", pct(parsed));
    println!("codegen:  {generated}/{total} ({:.2}%)", pct(generated));
    println!("naga-ok:  {validated}/{total} ({:.2}%)", pct(validated));
    if !fails.is_empty() {
        println!("\n{}/{} failed:", fails.len(), total);
        for (name, why) in fails.iter().take(60) {
            println!("  {name}: {why}");
        }
    }
}
