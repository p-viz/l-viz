//! Command-line transpiler for `.milk` presets: single-file conversion with
//! naga validation, and batch reports across a corpus (e.g. the curated
//! `test-shaders` regression fixtures).

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};

use l_viz::{Report, transpile, transpile_isf, transpile_shadertoy};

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
    /// Transpile an ISF (Interactive Shader Format 2.x) `.fs` shader (or a
    /// `.zip` archive containing one) to WGSL.
    IsfTranspile {
        /// Path to the .fs shader (or .zip archive containing one).
        shader: PathBuf,
        /// Write the emitted WGSL module to this path.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Batch report across every .milk file in a directory (default: the
    /// curated MilkDrop regression corpus).
    Report {
        /// Directory of .milk presets.
        #[arg(default_value = "shaders/milkdrop/test-shaders")]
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
    /// Batch report over every ISF `.fs` shader in a directory.
    IsfReport {
        /// Directory tree of `.fs` ISF shaders.
        dir: PathBuf,
        /// Write a detailed JSON report to this path.
        #[arg(long)]
        json: Option<PathBuf>,
    },
    /// Transpile a Shadertoy JSON shader to WGSL (Image pass).
    ShadertoyTranspile {
        /// Path to the .json shader (or a .zip archive containing one).
        shader: PathBuf,
        /// Write the emitted WGSL module to this path.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Dump the contract-targeted warp/composite/per-pixel WGSL for a .milk
    /// preset (the modules a host renderer would build pipelines from).
    Contract {
        /// Path to the .milk preset.
        preset: PathBuf,
        /// Write `<stem>__{warp,composite,per_pixel}.wgsl` into this directory
        /// instead of printing to stdout.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Batch report over every Shadertoy `.json` shader (loose or in a
    /// `.zip` archive) in a directory.
    ShadertoyReport {
        /// Directory tree of Shadertoy shaders (.json / .zip).
        dir: PathBuf,
        /// Write a detailed JSON report to this path.
        #[arg(long)]
        json: Option<PathBuf>,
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
        Command::IsfTranspile { shader, out } => isf_transpile_single(&shader, out.as_deref()),
        Command::Report {
            dir,
            json,
            limit,
            verbose,
        } => run_report(&dir, json.as_deref(), limit, verbose),
        Command::IsfReport { dir, json } => isf_run_report(&dir, json.as_deref()),
        Command::ShadertoyTranspile { shader, out } => {
            shadertoy_transpile_single(&shader, out.as_deref())
        }
        Command::Contract { preset, out } => contract_dump(&preset, out.as_deref()),
        Command::ShadertoyReport { dir, json } => shadertoy_run_report(&dir, json.as_deref()),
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

/// Transpile and validate a single `.fs` ISF shader (loose or inside a `.zip`
/// archive), optionally writing the emitted WGSL module to disk.
fn isf_transpile_single(shader: &Path, out: Option<&Path>) -> Result<()> {
    let (_entry, text) = read_shader_text(shader, ".fs")?;
    let outcome = match transpile_isf(&text) {
        Ok(o) => o,
        Err(e) => return Err(anyhow::anyhow!("ISF transpile failed: {e}")),
    };
    println!(
        "{}: {} ({})",
        shader.display(),
        if outcome.validated {
            "naga-valid"
        } else {
            "naga-invalid"
        },
        outcome.error.as_deref().unwrap_or("ok")
    );
    if let Some(path) = out {
        fs::write(path, &outcome.wgsl).with_context(|| format!("writing {}", path.display()))?;
        println!("wrote WGSL to {}", path.display());
    }
    if outcome.validated {
        Ok(())
    } else {
        Err(anyhow::anyhow!("shader did not naga-validate"))
    }
}

/// Recursively collect ISF `.fs` shaders (loose or inside `.zip` archives)
/// under `dir`.
fn collect_fs(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_fs(&path, out)?;
        } else if path.extension().is_some_and(|x| x == "fs" || x == "zip") {
            out.push(path);
        }
    }
    Ok(())
}

/// Aggregate parse/codegen/naga metrics over a tree of ISF shaders.
fn isf_run_report(dir: &Path, json: Option<&Path>) -> Result<()> {
    let mut files = Vec::new();
    collect_fs(dir, &mut files)?;
    files.sort();
    let total = files.len();
    println!("scanning {total} ISF shader(s) in {}", dir.display());

    // Transpile in parallel over the corpus, then re-sort by path.
    let results: Vec<(PathBuf, bool, bool, Option<String>)> = {
        use rayon::prelude::*;
        use std::sync::Mutex;
        let out = Mutex::new(Vec::new());
        files.into_par_iter().for_each(|f| {
            let text = match read_shader_text(&f, ".fs") {
                Ok((_, t)) => t,
                Err(e) => {
                    out.lock()
                        .unwrap()
                        .push((f, false, false, Some(format!("read: {e:#}"))));
                    return;
                }
            };
            let program = match isf_frontend::parse_shader(&text) {
                Ok(p) => p,
                Err(e) => {
                    out.lock()
                        .unwrap()
                        .push((f, false, false, Some(format!("parse: {e}"))));
                    return;
                }
            };
            let wgsl = match isf_to_wgsl::render_wgsl(&program) {
                Ok(w) => w,
                Err(e) => {
                    out.lock()
                        .unwrap()
                        .push((f, true, false, Some(format!("codegen: {e}"))));
                    return;
                }
            };
            if let Err(e) = naga_check(&wgsl) {
                out.lock().unwrap().push((f, true, true, Some(e)));
            } else {
                out.lock().unwrap().push((f, true, true, None));
            }
        });
        out.into_inner().unwrap()
    };
    let mut results = results;
    results.sort_by(|a, b| a.0.cmp(&b.0));

    let parsed = results.iter().filter(|(_, p, _, _)| *p).count();
    let generated = results.iter().filter(|(_, _, g, _)| *g).count();
    let validated = results
        .iter()
        .filter(|(_, _, _, err)| err.is_none())
        .count();
    let failed: Vec<(PathBuf, String)> = results
        .into_iter()
        .filter_map(|(path, _, _, err)| err.map(|e| (path, e)))
        .collect();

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
    for (name, why) in &failed {
        println!(
            "  fail {}: {why}",
            name.file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default()
        );
    }

    if let Some(path) = json {
        let report = serde_json::json!({
            "total": total,
            "parsed": parsed,
            "generated": generated,
            "validated": validated,
            "failed": failed.iter().map(|(p, w)| (p.display().to_string(), w.clone())).collect::<Vec<_>>(),
        });
        let text = serde_json::to_string_pretty(&report)?;
        fs::write(path, text).with_context(|| format!("writing {}", path.display()))?;
        println!("wrote JSON report to {}", path.display());
    }
    Ok(())
}

fn shadertoy_transpile_single(shader: &Path, out: Option<&Path>) -> Result<()> {
    let (_entry, text) = read_shader_text(shader, ".json")?;
    let outcome = transpile_shadertoy(&text)
        .map_err(|e| anyhow::anyhow!("Shadertoy transpile failed: {e}"))?;
    println!(
        "{}: {} ({})",
        shader.display(),
        if outcome.validated {
            "naga-valid"
        } else {
            "naga-invalid"
        },
        outcome.error.as_deref().unwrap_or("ok")
    );
    if let Some(path) = out {
        fs::write(path, &outcome.wgsl).with_context(|| format!("writing {}", path.display()))?;
        println!("wrote WGSL to {}", path.display());
    }
    if outcome.validated {
        Ok(())
    } else {
        Err(anyhow::anyhow!("shader did not naga-validate"))
    }
}

fn collect_shadertoy(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_shadertoy(&path, out)?;
        } else if path.extension().is_some_and(|x| x == "json" || x == "zip") {
            out.push(path);
        }
    }
    Ok(())
}

fn shadertoy_run_report(dir: &Path, json: Option<&Path>) -> Result<()> {
    let mut files = Vec::new();
    collect_shadertoy(dir, &mut files)?;
    files.sort();
    let total = files.len();
    println!("scanning {total} Shadertoy shader(s) in {}", dir.display());
    let results: Vec<(PathBuf, bool, bool, Option<String>)> = {
        use rayon::prelude::*;
        use std::sync::Mutex;
        let out = Mutex::new(Vec::new());
        files.into_par_iter().for_each(|f| {
            let text = match read_shader_text(&f, ".json") {
                Ok((_, t)) => t,
                Err(e) => {
                    out.lock()
                        .unwrap()
                        .push((f, false, false, Some(format!("read: {e}"))));
                    return;
                }
            };
            let program = match shadertoy_frontend::parse_shader(&text) {
                Ok(p) => p,
                Err(e) => {
                    out.lock()
                        .unwrap()
                        .push((f, false, false, Some(format!("parse: {e}"))));
                    return;
                }
            };
            // Render Image pass (or first)
            let pass = program.passes.first().unwrap();
            let wgsl = match shadertoy_to_wgsl::render_pass_wgsl(pass) {
                Ok(w) => w,
                Err(e) => {
                    out.lock()
                        .unwrap()
                        .push((f, true, false, Some(format!("codegen: {e}"))));
                    return;
                }
            };
            if let Err(e) = naga_check(&wgsl) {
                out.lock().unwrap().push((f, true, true, Some(e)));
            } else {
                out.lock().unwrap().push((f, true, true, None));
            }
        });
        out.into_inner().unwrap()
    };
    let mut results = results;
    results.sort_by(|a, b| a.0.cmp(&b.0));
    let parsed = results.iter().filter(|(_, p, _, _)| *p).count();
    let generated = results.iter().filter(|(_, _, g, _)| *g).count();
    let validated = results
        .iter()
        .filter(|(_, _, _, err)| err.is_none())
        .count();
    let failed: Vec<(PathBuf, String)> = results
        .into_iter()
        .filter_map(|(path, _, _, err)| err.map(|e| (path, e)))
        .collect();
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
    for (name, why) in &failed {
        println!(
            "  fail {}: {why}",
            name.file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default()
        );
    }
    if let Some(path) = json {
        let report = serde_json::json!({
            "total": total,
            "parsed": parsed,
            "generated": generated,
            "validated": validated,
            "failed": failed.iter().map(|(p, w)| (p.display().to_string(), w.clone())).collect::<Vec<_>>(),
        });
        let text = serde_json::to_string_pretty(&report)?;
        fs::write(path, text).with_context(|| format!("writing {}", path.display()))?;
        println!("wrote JSON report to {}", path.display());
    }
    Ok(())
}

/// Read shader text from a loose file or from the first entry with `ext`
/// inside a `.zip` archive (mirrors t-viz's `zip_loader::read_zip_entry`:
/// first matching entry, UTF-8 lossy). Returns `(entry_name, text)`; for
/// loose files the entry name is the file name.
fn read_shader_text(path: &Path, ext: &str) -> Result<(String, String)> {
    if path
        .extension()
        .is_some_and(|x| x.eq_ignore_ascii_case("zip"))
    {
        let file = fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let mut archive =
            zip::ZipArchive::new(file).with_context(|| format!("reading {}", path.display()))?;
        for i in 0..archive.len() {
            let mut entry = archive
                .by_index(i)
                .with_context(|| format!("reading entry of {}", path.display()))?;
            let name = entry
                .name()
                .with_context(|| format!("reading entry name of {}", path.display()))?
                .into_owned();
            if entry.is_dir() || !name.ends_with(ext) {
                continue;
            }
            let mut buf = Vec::new();
            std::io::Read::read_to_end(&mut entry, &mut buf)
                .with_context(|| format!("reading {name} from {}", path.display()))?;
            return Ok((name, String::from_utf8_lossy(&buf).into_owned()));
        }
        Err(anyhow::anyhow!(
            "no '{ext}' entry found in {}",
            path.display()
        ))
    } else {
        let bytes = fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        Ok((
            path.file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default(),
            String::from_utf8_lossy(&bytes).into_owned(),
        ))
    }
}

fn naga_check(wgsl: &str) -> Result<(), String> {
    let module = naga::front::wgsl::parse_str(wgsl).map_err(|e| format!("wgsl parse: {e:?}"))?;
    let mut v = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    v.validate(&module)
        .map(|_| ())
        .map_err(|e| format!("naga validate: {e:?}"))
}

/// Dump the contract-targeted WGSL for a preset; each stage is naga-validated
/// (mirroring the host gate) and written to `<dir>/<stem>__<stage>.wgsl` or
/// printed with its validation status.
fn contract_dump(preset: &Path, out_dir: Option<&Path>) -> Result<()> {
    let bytes = fs::read(preset).with_context(|| format!("reading {}", preset.display()))?;
    let text = String::from_utf8_lossy(&bytes);
    let out = l_viz::transpile_contract(&text)
        .map_err(|e| anyhow::anyhow!("contract transpile failed: {e}"))?;

    let stem = preset
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("preset")
        .to_string();
    let stages = [
        ("warp", out.warp.as_deref()),
        ("composite", out.composite.as_deref()),
        ("per_pixel", out.per_pixel.as_deref()),
    ];
    if let Some(dir) = out_dir {
        fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    for (stage, wgsl) in stages {
        let Some(wgsl) = wgsl else { continue };
        let status = match naga_check(wgsl) {
            Ok(()) => "naga-valid".to_string(),
            Err(e) => format!("NAGA-FAIL: {e}"),
        };
        println!("{stage}: {status}");
        match out_dir {
            Some(dir) => {
                let path = dir.join(format!("{stem}__{stage}.wgsl"));
                fs::write(&path, wgsl).with_context(|| format!("writing {}", path.display()))?;
                println!("  wrote {}", path.display());
            }
            None => {
                println!("----- {stage} -----");
                println!("{wgsl}");
            }
        }
    }
    Ok(())
}

fn collect_milk(dir: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    for entry in fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_milk(&path, out)?;
        } else if path.extension().is_some_and(|x| x == "milk") {
            out.push(path);
        }
    }
    Ok(())
}

fn run_report(dir: &Path, json: Option<&Path>, limit: Option<usize>, verbose: bool) -> Result<()> {
    let mut files: Vec<PathBuf> = Vec::new();
    collect_milk(dir, &mut files)?;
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

#[cfg(test)]
mod zip_tests {
    use super::*;

    /// Write a minimal two-entry zip and verify `read_shader_text` extracts
    /// the requested extension (first-match, mirroring t-viz's loader).
    #[test]
    fn reads_fs_entry_from_zip() {
        let dir = std::env::temp_dir().join("l-viz-cli-zip-test");
        fs::create_dir_all(&dir).unwrap();
        let zip_path = dir.join("BitStreamer.zip");

        let file = fs::File::create(&zip_path).unwrap();
        let mut archive = zip::ZipWriter::new(file);
        let options = zip::write::SimpleFileOptions::default();
        archive.start_file("BitStreamer.fs", options).unwrap();
        std::io::Write::write_all(&mut archive, b"shader_body { ret = vec3(0); }").unwrap();
        archive.start_file("BitStreamer.vs", options).unwrap();
        std::io::Write::write_all(&mut archive, b"void main() {}").unwrap();
        archive.finish().unwrap();

        let (entry, text) = read_shader_text(&zip_path, ".fs").unwrap();
        assert_eq!(entry, "BitStreamer.fs");
        assert!(text.contains("shader_body"));

        // Loose files read straight through.
        let loose = dir.join("loose.fs");
        fs::write(&loose, b"shader_body { ret = vec3(0); }").unwrap();
        let (entry, text) = read_shader_text(&loose, ".fs").unwrap();
        assert_eq!(entry, "loose.fs");
        assert!(text.contains("shader_body"));
    }
}
