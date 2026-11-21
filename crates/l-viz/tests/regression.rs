//! Regression gate: run the full `.milk` -> WGSL pipeline over every fixture in
//! `shaders/test-shaders/` and assert end-to-end success.
//!
//! This is the permanent CI gate from the PRD: every row in TEST-SHADERS.md must
//! parse and produce naga-valid WGSL for its code blocks.

use std::path::{Path, PathBuf};

use l_viz::transpile;

fn test_shaders_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../shaders/milkdrop/test-shaders")
        .canonicalize()
        .expect("shaders/milkdrop/test-shaders/ should exist")
}

fn fixture_names() -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(test_shaders_dir())
        .expect("read test-shaders dir")
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "milk"))
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

#[test]
fn every_fixture_parses_and_pipeline_is_green() {
    let names = fixture_names();
    assert!(!names.is_empty(), "no fixtures found");

    // Structural parse must succeed for every file.
    for name in &names {
        let text = std::fs::read_to_string(test_shaders_dir().join(name))
            .unwrap_or_else(|e| panic!("read {name}: {e}"));
        if let Err(e) = milk_parser::parse(&text) {
            panic!("{name}: structural parse failed: {e}");
        }
    }

    // Every block in every fixture must transpile and naga-validate.
    let mut total_blocks = 0usize;
    let mut failed: Vec<String> = Vec::new();
    for name in &names {
        let text = std::fs::read_to_string(test_shaders_dir().join(name))
            .unwrap_or_else(|e| panic!("read {name}: {e}"));
        let report = transpile(&text);
        assert!(report.parse_ok, "{name}: pipeline parse failed");
        total_blocks += report.blocks.len();
        for b in &report.blocks {
            if !(b.transpiled && b.validated) {
                failed.push(format!(
                    "{name} [{id}]: {err}",
                    id = b.id,
                    err = b.error.as_deref().unwrap_or("naga-validate failed")
                ));
            }
        }
    }

    assert!(
        failed.is_empty() && total_blocks > 0,
        "{} fixture block(s) failed:\n{}",
        failed.len(),
        failed.join("\n")
    );
}

#[test]
fn fixture_gate_is_not_empty_guard() {
    // Sanity: the gate actually exercises code, shaders and shapes.
    let text =
        std::fs::read_to_string(test_shaders_dir().join("272-shape-init-frame.milk")).unwrap();
    let report = transpile(&text);
    assert!(report.e2e_ok());
    assert!(!report.blocks.is_empty());

    let text =
        std::fs::read_to_string(test_shaders_dir().join("260-compshader-noise_lq.milk")).unwrap();
    let report = transpile(&text);
    assert!(report.e2e_ok());
}

#[test]
fn milkdrop_equalizer_transpiles_and_naga_validates() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../p-viz-preset-pack/milkdrop/MilkDropEqualizer1OG.milk");
    if !path.exists() {
        return;
    }
    let text = std::fs::read_to_string(&path).expect("read MilkDropEqualizer1OG.milk");
    let contract =
        l_viz::transpile_contract(&text).expect("transpile_contract MilkDropEqualizer1OG");
    let warp = contract.warp.expect("warp WGSL should exist");
    assert!(
        warp.contains("tex_sampler_audio"),
        "must declare tex_sampler_audio"
    );
    assert!(
        warp.contains("samp_sampler_audio"),
        "must declare samp_sampler_audio"
    );
    assert!(
        warp.contains("textureSampleLevel(tex_sampler_audio, samp_sampler_audio"),
        "must sample audio texture"
    );

    // Validate with naga
    let module = naga::front::wgsl::parse_str(&warp).expect("warp WGSL parse failed");
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator.validate(&module).expect("naga validation failed");
}
