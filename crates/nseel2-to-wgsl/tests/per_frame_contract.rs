//! P1 per-frame contract compute module tests: emission shape, standard
//! parameter seeding, and naga validation.

use std::collections::BTreeMap;

use l_viz_nseel2_to_wgsl::render_per_frame_contract_wgsl;

fn naga_validate(wgsl: &str) {
    let module = naga::front::wgsl::parse_str(wgsl)
        .unwrap_or_else(|e| panic!("wgsl parse failed: {e:?}\n---\n{wgsl}"));
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .unwrap_or_else(|e| panic!("naga validation failed: {e:?}\n---\n{wgsl}"));
}

#[test]
fn per_frame_module_is_naga_valid() {
    let program = nseel2::parse(
        "zoom = zoom + 0.01 * sin(time);\nq1 = q1 + bass;\nmyvar = myvar + 0.5;\nwarp = q2 * 2;",
    )
    .unwrap();
    let params = BTreeMap::from([
        ("zoom".to_string(), 1.0),
        ("warp".to_string(), 1.0),
        ("bass".to_string(), 0.0),
        ("q2".to_string(), 0.0),
    ]);
    let wgsl = render_per_frame_contract_wgsl(&program, &params).unwrap();
    assert!(wgsl.contains("@compute @workgroup_size(1)"), "{wgsl}");
    assert!(wgsl.contains("fn cs_main()"), "{wgsl}");
    assert!(
        wgsl.contains("@group(0) @binding(25) var<storage, read_write> q_vars: array<f32, 44>;"),
        "{wgsl}"
    );
    assert!(validate_q_writeback(&wgsl), "{wgsl}");
    naga_validate(&wgsl);
}

#[test]
fn per_frame_seeds_standard_params_from_map() {
    let program = nseel2::parse("q3 = zoomexp + wave_r;").unwrap();
    let params = BTreeMap::from([("zoomexp".to_string(), 1.25), ("wave_r".to_string(), 0.5)]);
    let wgsl = render_per_frame_contract_wgsl(&program, &params).unwrap();
    // Baked constants appear as initialiser literals.
    assert!(wgsl.contains("var zoomexp = 1.25;"), "{wgsl}");
    assert!(wgsl.contains("var wave_r = 0.5;"), "{wgsl}");
    // Unknown (non-standard) names default to zero.
    let program2 = nseel2::parse("q4 = totallyunknown;").unwrap();
    let wgsl2 = render_per_frame_contract_wgsl(&program2, &params).unwrap();
    assert!(wgsl2.contains("var totallyunknown = 0.0;"), "{wgsl2}");
}

#[test]
fn per_frame_seeds_audio_and_aspect_inputs() {
    let program = nseel2::parse("q5 = aspectx + pixelsy + treble_att;").unwrap();
    let wgsl = render_per_frame_contract_wgsl(&program, &BTreeMap::new()).unwrap();
    assert!(
        wgsl.contains("var aspectx = min(_res_h / _res_w, 1.0);"),
        "{wgsl}"
    );
    assert!(
        wgsl.contains("var pixelsy = _res_h * _pixel_scale;"),
        "{wgsl}"
    );
    assert!(
        wgsl.contains("var treble_att = uniforms.treble_att;"),
        "{wgsl}"
    );
    naga_validate(&wgsl);
}

fn validate_q_writeback(wgsl: &str) -> bool {
    for i in 0..32 {
        if !wgsl.contains(&format!("q_vars[{i}] = q{};", i + 1)) {
            return false;
        }
    }
    ["dx", "dy", "cx", "cy", "sx", "sy", "warp", "zoom", "rot"]
        .iter()
        .enumerate()
        .all(|(k, name)| wgsl.contains(&format!("q_vars[{}] = {name};", 32 + k)))
}
