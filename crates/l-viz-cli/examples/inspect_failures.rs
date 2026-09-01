use l_viz::transpile;
use std::collections::BTreeMap;
use std::path::PathBuf;

fn main() {
    let dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "shaders/milkdrop/test-shaders".to_string());
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .expect("read dir")
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "milk"))
        .collect();
    files.sort();

    let mut samples: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for file in &files {
        let text = std::fs::read_to_string(file).unwrap_or_default();
        let report = transpile(&text);
        let name = file.file_name().unwrap().to_string_lossy().into_owned();
        for b in &report.blocks {
            if b.transpiled && b.validated {
                continue;
            }
            let kind = b.id.split('.').next().unwrap_or(&b.id).to_string();
            let err = b.error.as_deref().unwrap_or("(no error field)").to_string();
            let key = if let Some(idx) = err.find("expected") {
                format!("{kind}::{}", &err[..idx.min(err.len()) + 20])
            } else if let Some(idx) = err.find("naga") {
                format!("{kind}::{}", &err[idx..idx + 40.min(err.len() - idx)])
            } else {
                format!("{kind}::{}", &err[..40.min(err.len())])
            };
            samples
                .entry(key)
                .or_default()
                .push(format!("{name} -> {err}"));
        }
    }

    let mut sample_vec: Vec<_> = samples.into_iter().collect();
    sample_vec.sort_by_key(|(_, list)| std::cmp::Reverse(list.len()));
    for (err_key, list) in sample_vec.iter().take(30) {
        println!("=== {err_key} (count: {}) ===", list.len());
        for f in list.iter().take(3) {
            println!("  {f}");
        }
    }
}
