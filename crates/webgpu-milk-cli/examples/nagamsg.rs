//! Count distinct naga parse/validate diagnostic messages for shipped blocks.
//! Run: cargo run -p webgpu-milk-cli --example nagamsg -- [dir] [limit]

fn main() {
    let dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "shaders/full-shader-suite".to_string());
    let limit: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(20000);
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "milk"))
        .collect();
    files.sort();
    files.truncate(limit);

    use std::collections::BTreeMap as Map;
    let mut parse: Map<String, (usize, String)> = Map::new();
    let mut valid: Map<String, (usize, String)> = Map::new();

    for f in files {
        let text = std::fs::read_to_string(&f).unwrap_or_default();
        let report = webgpu_milk::transpile(&text);
        let name = f.file_name().unwrap().to_string_lossy().into_owned();
        for b in &report.blocks {
            if b.transpiled && b.validated {
                continue;
            }
            if let Some(e) = &b.error {
                if let Some(rest) = e.strip_prefix("wgsl parse:") {
                    let key = extract(rest).to_string();
                    let e = parse.entry(key).or_insert((0, name.clone()));
                    e.0 += 1;
                } else if let Some(rest) = e.strip_prefix("naga validate:") {
                    let key = extract(rest).to_string();
                    let e = valid.entry(key).or_insert((0, name.clone()));
                    e.0 += 1;
                }
            }
        }
    }

    println!("=== WGSL PARSE ===");
    let mut v: Vec<_> = parse.into_iter().collect();
    v.sort_by_key(|(_, (n, _))| std::cmp::Reverse(*n));
    for (k, (n, f)) in v {
        println!("{n:>6}  {k}   [{f}]");
    }
    println!("=== NAGA VALIDATE ===");
    let mut v: Vec<_> = valid.into_iter().collect();
    v.sort_by_key(|(_, (n, _))| std::cmp::Reverse(*n));
    for (k, (n, f)) in v {
        println!("{n:>6}  {k}   [{f}]");
    }
}

/// Collapse a naga diagnostic to its first quoted message / error kind.
fn extract(msg: &str) -> String {
    if let Some(e) = msg.split('{').nth(1) {
        if let Some(inner) = e.split("error: ").nth(1) {
            return inner.trim().chars().take(90).collect();
        }
        // naga::valid errors look like: WithSpan { inner: EntryPoint { .. name: "x" ..) }
        if let Some(n) = msg.find("source: Function(") {
            return msg[n..].chars().take(80).collect();
        }
        return msg
            .split('{')
            .nth(1)
            .unwrap_or("")
            .trim()
            .chars()
            .take(70)
            .collect();
    }
    msg.chars().take(90).collect()
}
