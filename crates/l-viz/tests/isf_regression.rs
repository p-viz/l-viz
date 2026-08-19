//! Regression gate for the ISF WGSL-IN pipeline: run every `.fs` in
//! `shaders/isf/test-shaders/` through parse -> AST -> WGSL codegen -> naga
//! validation and assert end-to-end green.
//!
//! This is the permanent CI gate for the ISF migration (the analogue of
//! `regression.rs` for the MilkDrop pipeline, and of `TEST-SHADERS.md` for the
//! ISF corpus).

use std::path::{Path, PathBuf};

use l_viz::transpile_isf;

fn test_shaders_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../shaders/isf/test-shaders")
        .canonicalize()
        .expect("shaders/isf/test-shaders/ should exist")
}

fn fixture_names() -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(test_shaders_dir())
        .expect("read test-shaders dir")
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "fs"))
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

#[test]
fn every_isf_fixture_is_green() {
    let names = fixture_names();
    assert!(!names.is_empty(), "no ISF fixtures found");

    let mut failed: Vec<String> = Vec::new();
    for name in &names {
        let text = std::fs::read_to_string(test_shaders_dir().join(name))
            .unwrap_or_else(|e| panic!("read {name}: {e}"));
        match transpile_isf(&text) {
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
        "{} ISF fixture(s) failed:\n{}",
        failed.len(),
        failed.join("\n")
    );
}

#[test]
fn isf_gate_is_not_empty_guard() {
    // The gate must exercise real work: uniforms, images, matrices and audio.
    for (name, needle) in [
        ("070-image-input.fs", "tex_iChannel0"),
        ("050.matrix.fs", "mat2x2"),
        ("060-audio-reactivity.fs", "audio.bass"),
    ] {
        let text = std::fs::read_to_string(test_shaders_dir().join(name))
            .unwrap_or_else(|e| panic!("read {name}: {e}"));
        let outcome = transpile_isf(&text).expect("transpile");
        assert!(outcome.validated, "{name} must naga-validate");
        assert!(
            outcome.wgsl.contains(needle),
            "{name} must contain {needle}"
        );
    }
}
