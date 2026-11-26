//! Fixture regression gate: run every `.fs` in `shaders/isf/test-shaders/`
//! through parse -> AST -> WGSL codegen -> naga validation, asserting end-to-end
//! green. This is the permanent TDD/CI gate for the ISF WGSL-IN pipeline.

use std::path::{Path, PathBuf};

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

fn validate(wgsl: &str) -> Result<(), String> {
    let module = naga::front::wgsl::parse_str(wgsl).map_err(|e| format!("wgsl parse: {e:?}"))?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .map(|_| ())
        .map_err(|e| format!("naga validate: {e:?}"))
}

#[test]
fn every_fixture_transpiles_and_naga_validates() {
    let names = fixture_names();
    assert!(!names.is_empty(), "no fixtures found");

    let mut failed: Vec<String> = Vec::new();
    for name in &names {
        let text = std::fs::read_to_string(test_shaders_dir().join(name))
            .unwrap_or_else(|e| panic!("read {name}: {e}"));

        let program = match isf_frontend::parse_shader(&text) {
            Ok(p) => p,
            Err(e) => {
                failed.push(format!("{name}: parse: {e}"));
                continue;
            }
        };
        let wgsl = match l_viz_isf_to_wgsl::render_wgsl(&program) {
            Ok(w) => w,
            Err(e) => {
                failed.push(format!("{name}: codegen: {e}"));
                continue;
            }
        };
        if let Err(e) = validate(&wgsl) {
            failed.push(format!("{name}: {e}"));
        }
    }

    assert!(
        failed.is_empty(),
        "{} fixture(s) failed:\n{}",
        failed.len(),
        failed.join("\n")
    );
}

#[test]
fn gate_exercises_non_trivial_shaders() {
    // The 300/090/021 fixtures use matrices, helper functions, switche and
    // noise — make sure the gate actually exercises them.
    for name in [
        "090-noise-fbm.fs",
        "021-globals-consts.fs",
        "300-audio-orbs.fs",
    ] {
        let text = std::fs::read_to_string(test_shaders_dir().join(name))
            .unwrap_or_else(|e| panic!("read {name}: {e}"));
        let program = isf_frontend::parse_shader(&text).expect("parse");
        let wgsl = l_viz_isf_to_wgsl::render_wgsl(&program).expect("codegen");
        assert!(validate(&wgsl).is_ok(), "{name} must naga-validate");
    }
}
