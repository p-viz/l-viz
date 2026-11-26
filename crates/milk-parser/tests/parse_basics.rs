use std::path::{Path, PathBuf};

use l_viz_milk_parser::Preset;

/// Path to the repository's curated regression corpus.
fn corpus_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../shaders/milkdrop/test-shaders")
        .canonicalize()
        .expect("shaders/milkdrop/test-shaders/ directory should exist at repo root")
}

fn parse_fixture(name: &str) -> Preset {
    let path = corpus_dir().join(name);
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("failed to read fixture {name}: {e}"));
    l_viz_milk_parser::parse(&text)
        .unwrap_or_else(|e| panic!("failed to parse fixture {name}: {e}"))
}

#[test]
fn parses_000_empty() {
    let preset = parse_fixture("000-empty.milk");

    // The file is `[preset00]` + comments + one parameter.
    assert_eq!(preset.name, Some("preset00".to_string()));
    assert_eq!(preset.params().count(), 1);
    assert_eq!(preset.get("wave_r"), Some("1"));
}

#[test]
fn parses_001_line() {
    let preset = parse_fixture("001-line.milk");

    assert_eq!(preset.name, Some("preset00".to_string()));

    // Parameters are keyed case-insensitively.
    assert_eq!(preset.get("fdecay"), Some("0"));
    assert_eq!(preset.get("nWaveMode"), Some("6"));

    // Values may carry a stray trailing ';' which is preserved verbatim at this
    // stage (NS-EEL2 / codegen stages own normalization).
    assert_eq!(preset.get("warp"), Some("0;"));

    // Ten parameters: fdecay, warp, nWaveMode, fWaveScale, fwavesmoothing,
    // wave_r, wave_g, wave_b, wave_x, wave_y.
    assert_eq!(preset.params().count(), 10);
}

#[test]
fn params_are_case_insensitive() {
    let preset = parse_fixture("001-line.milk");
    assert_eq!(
        preset.get("NWAVEMODE"),
        Some("6"),
        "lookup should not depend on key casing"
    );
}

#[test]
fn comments_and_blank_lines_are_skipped_as_params() {
    let preset = parse_fixture("000-empty.milk");
    // The file's two leading `//` comments must not surface as parameters.
    for (key, _) in preset.params() {
        assert!(!key.starts_with('/'), "comment leaked into params: {key}");
    }
}
