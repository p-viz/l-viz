//! Regression gate for the Shadertoy WGSL-IN pipeline: run every `.json` in
//! `shaders/shadertoy/test-shaders/` through parse -> AST -> WGSL codegen -> naga
//! validation and assert end-to-end green.
//!
//! Mirrors `isf_regression.rs` for the ISF migration.

use std::path::{Path, PathBuf};

use l_viz::transpile_shadertoy;

fn test_shaders_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../shaders/shadertoy/test-shaders")
        .canonicalize()
        .expect("shaders/shadertoy/test-shaders/ should exist")
}

fn fixture_names() -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(test_shaders_dir())
        .expect("read test-shaders dir")
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

#[test]
fn every_shadertoy_fixture_is_green() {
    let names = fixture_names();
    assert!(!names.is_empty(), "no Shadertoy fixtures found");

    let mut failed: Vec<String> = Vec::new();
    for name in &names {
        let text = std::fs::read_to_string(test_shaders_dir().join(name))
            .unwrap_or_else(|e| panic!("read {name}: {e}"));
        match transpile_shadertoy(&text) {
            Ok(outcome) => {
                if !outcome.validated {
                    failed.push(format!(
                        "{name}: {}",
                        outcome
                            .error
                            .unwrap_or_else(|| "naga-validate failed".into())
                    ));
                }
            }
            Err(e) => failed.push(format!("{name}: {e}")),
        }
    }

    assert!(
        failed.is_empty(),
        "{} Shadertoy fixture(s) failed:\n{}",
        failed.len(),
        failed.join("\n")
    );
}

#[test]
fn shadertoy_gate_is_not_empty_guard() {
    for (name, needle) in [
        ("070-ichannel.json", "tex_iChannel0"),
        ("050-matrix.json", "mat2x2"),
        ("060-audio-reactivity.json", "tex_iChannel0"),
    ] {
        let text = std::fs::read_to_string(test_shaders_dir().join(name))
            .unwrap_or_else(|e| panic!("read {name}: {e}"));
        let outcome = transpile_shadertoy(&text).expect("transpile");
        assert!(outcome.validated, "{name} must naga-validate");
        assert!(
            outcome.wgsl.contains(needle),
            "{name} must contain {needle}"
        );
    }
}
