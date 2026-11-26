//! Fixture regression gate: run every `.json` in `shaders/shadertoy/test-shaders/`
//! through parse -> AST -> WGSL codegen -> naga validation, asserting end-to-end
//! green. This is the permanent TDD/CI gate for the Shadertoy WGSL-IN pipeline
//! (mirrors `isf-to-wgsl/tests/fixture_regression.rs`).

use std::path::{Path, PathBuf};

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
    assert!(!names.is_empty(), "no Shadertoy fixtures found");

    let mut failed: Vec<String> = Vec::new();
    for name in &names {
        let text = std::fs::read_to_string(test_shaders_dir().join(name))
            .unwrap_or_else(|e| panic!("read {name}: {e}"));

        let program = match shadertoy_frontend::parse_shader(&text) {
            Ok(p) => p,
            Err(e) => {
                failed.push(format!("{name}: parse: {e}"));
                continue;
            }
        };
        // Validate each pass in the program
        for pass in &program.passes {
            let wgsl = match l_viz_shadertoy_to_wgsl::render_pass_wgsl(pass) {
                Ok(w) => w,
                Err(e) => {
                    failed.push(format!("{name} pass '{}': codegen: {e}", pass.name));
                    continue;
                }
            };
            if let Err(e) = validate(&wgsl) {
                failed.push(format!("{name} pass '{}': {e}", pass.name));
            }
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
fn gate_exercises_non_trivial_shaders() {
    for name in [
        "090-noise-fbm.json",
        "060-audio-reactivity.json",
        "100-multipass.json",
    ] {
        let text = std::fs::read_to_string(test_shaders_dir().join(name))
            .unwrap_or_else(|e| panic!("read {name}: {e}"));
        let program = shadertoy_frontend::parse_shader(&text).expect("parse");
        for pass in &program.passes {
            let wgsl = l_viz_shadertoy_to_wgsl::render_pass_wgsl(pass).expect("codegen");
            assert!(
                validate(&wgsl).is_ok(),
                "{name} pass '{}' must naga-validate",
                pass.name
            );
        }
    }
}
