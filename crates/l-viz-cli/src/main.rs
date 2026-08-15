//! Command-line transpiler for `.milk` presets: single-file conversion with
//! naga validation, and batch reports across a corpus (e.g. `full-shader-suite`).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

use l_viz::{transpile, Report};

#[derive(Parser)]
#[command(
    name = "l-viz",
    about = "Core shader transpilation and audio visualization processing CLI"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Transpile a single .milk preset and naga-validate the emitted WGSL.
    Transpile {
        /// Path to the .milk preset.
        preset: PathBuf,
        /// Write each emitted WGSL module to `<dir>/<name>__<block>.wgsl`.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Batch report across every .milk file in a directory (default: full corpus).
    Report {
        /// Directory of .milk presets.
        #[arg(default_value = "shaders/full-shader-suite")]
        dir: PathBuf,
        /// Write a detailed JSON report to this path.
        #[arg(long)]
        json: Option<PathBuf>,
        /// Only scan the first N presets (for quick runs).
        #[arg(long)]
        limit: Option<usize>,
        /// Render a plain (non-JSON) per-file pass/fail list.
        #[arg(short, long)]
        verbose: bool,
    },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Command::Transpile { preset, out } => transpile_single(&preset, out.as_deref()),
        Command::Report {
            dir,
            json,
            limit,
            verbose,
        } => run_report(&dir, json.as_deref(), limit, verbose),
    }
}

fn transpile_single(preset: &Path, out: Option<&Path>) -> Result<()> {
    let bytes = fs::read(preset).with_context(|| format!("reading {}", preset.display()))?;
    let text = String::from_utf8_lossy(&bytes);
    let report = transpile(&text);
    print_single_report(preset, &report);

    if let Some(dir) = out {
        fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
        let stem = preset
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("preset");
        let mut written = 0usize;
        for b in &report.blocks {
            if let Some(wgsl) = &b.wgsl {
                let name = format!("{stem}__{}.wgsl", b.id.replace('.', "_"));
                fs::write(dir.join(name), wgsl)
                    .with_context(|| format!("writing wgsl for block {}", b.id))?;
                written += 1;
            }
        }
        println!("wrote {written} WGSL module(s) to {}", dir.display());
    }

    if report.e2e_ok() {
        Ok(())
    } else {
        Err(anyhow::anyhow!("preset did not fully transpile"))
    }
}

fn print_single_report(path: &Path, report: &Report) {
    println!("=== {} ===", path.display());
    println!("parse: {}", if report.parse_ok { "OK" } else { "FAIL" });
    if let Some(e) = &report.parse_error {
        println!("  parse error: {e}");
    }
    for b in &report.blocks {
        if b.transpiled && b.validated {
            println!("  [ok]    {}", b.id);
        } else if b.transpiled {
            println!(
                "  [warn]  {} (naga validation failed: {})",
                b.id,
                b.error.as_deref().unwrap_or("?")
            );
        } else {
            println!("  [fail]  {}: {}", b.id, b.error.as_deref().unwrap_or("?"));
        }
    }
}

fn run_report(dir: &Path, json: Option<&Path>, limit: Option<usize>, verbose: bool) -> Result<()> {
    let mut files: Vec<PathBuf> = Vec::new();
    for entry in fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().is_some_and(|x| x == "milk") {
            files.push(path);
        }
    }
    files.sort();
    if let Some(n) = limit {
        files.truncate(n);
    }
    let total = files.len();
    println!("scanning {total} preset(s) in {}", dir.display());

    // Transpile in parallel over the corpus, then re-sort by path.
    let results: Vec<(PathBuf, Report)> = {
        use rayon::prelude::*;
        use std::sync::Mutex;
        let out = Mutex::new(Vec::new());
        files.into_par_iter().for_each(|p| {
            let bytes = fs::read(&p).unwrap_or_default();
            let text = String::from_utf8_lossy(&bytes);
            let report = transpile(&text);
            out.lock().unwrap().push((p, report));
        });
        out.into_inner().unwrap()
    };
    let mut results = results;
    results.sort_by(|a, b| a.0.cmp(&b.0));

    let parse_ok = results.iter().filter(|(_, r)| r.parse_ok).count();
    let e2e_ok = results.iter().filter(|(_, r)| r.e2e_ok()).count();

    let mut blocks_total = 0usize;
    let mut blocks_transpiled = 0usize;
    let mut blocks_validated = 0usize;
    let mut failures_by_kind: std::collections::BTreeMap<String, usize> =
        std::collections::BTreeMap::new();
    let mut failed_files: Vec<String> = Vec::new();

    for (path, r) in &results {
        if !r.e2e_ok() {
            failed_files.push(
                path.file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path.display().to_string()),
            );
        }
        for b in &r.blocks {
            blocks_total += 1;
            if b.transpiled {
                blocks_transpiled += 1;
            }
            if b.validated {
                blocks_validated += 1;
            }
            if !(b.transpiled && b.validated) {
                let kind = b.id.split('.').next().unwrap_or(&b.id).to_string();
                *failures_by_kind.entry(kind).or_insert(0) += 1;
            }
        }
    }

    let pct = |n: usize, d: usize| -> f64 {
        if d == 0 {
            100.0
        } else {
            100.0 * n as f64 / d as f64
        }
    };

    println!("----- report -----");
    println!(
        "parse ok:        {parse_ok}/{total} ({:.2}%)",
        pct(parse_ok, total)
    );
    println!(
        "e2e ok:          {e2e_ok}/{total} ({:.2}%)",
        pct(e2e_ok, total)
    );
    println!("blocks total:    {blocks_total}");
    println!(
        "blocks transpile:{blocks_transpiled} ({:.2}%)",
        pct(blocks_transpiled, blocks_total)
    );
    println!(
        "blocks valid:    {blocks_validated} ({:.2}%)",
        pct(blocks_validated, blocks_total)
    );
    if !failures_by_kind.is_empty() {
        println!("failures by block kind:");
        for (kind, count) in &failures_by_kind {
            println!("  {kind:<14} {count}");
        }
    }

    if verbose {
        println!("----- failures -----");
        for f in &failed_files {
            println!("{f}");
        }
    }

    if let Some(path) = json {
        let report = serde_json::json!({
            "total": total,
            "parse_ok": parse_ok,
            "e2e_ok": e2e_ok,
            "blocks_total": blocks_total,
            "blocks_transpiled": blocks_transpiled,
            "blocks_validated": blocks_validated,
            "failures_by_kind": failures_by_kind,
            "failed_files": failed_files,
        });
        let text = serde_json::to_string_pretty(&report)?;
        fs::write(path, text).with_context(|| format!("writing {}", path.display()))?;
        println!("wrote JSON report to {}", path.display());
    }

    Ok(())
}
