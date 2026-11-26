use l_viz::transpile_isf;
use std::path::Path;

#[test]
fn test_all_10_shaders_transpile() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/isf/test-shaders");
    let shaders = [
        ("BitStreamer", "BitStreamer.fs"),
        ("Cubes", "Cubes.fs"),
        ("Cubes+Spheres", "Cubes+Spheres.fs"),
        ("DotWorld", "DotWorld.fs"),
        ("FluidDynamics", "FluidDynamics.fs"),
        ("HoleWorld1", "HoleWorld1.fs"),
        ("Jazz Universe", "Jazz Universe.fs"),
        ("VoxelEngine", "VoxelEngine.fs"),
        ("PhiPiSpiral", "PhiPiSpiral.fs"),
        ("RepeatedObjects", "RepeatedObjects.fs"),
    ];

    for (name, file) in shaders {
        let src = std::fs::read_to_string(dir.join(file))
            .unwrap_or_else(|e| panic!("failed to read {file}: {e}"));
        let outcome = transpile_isf(&src).unwrap_or_else(|e| panic!("{name} transpile error: {e}"));
        println!("=== {name} (validated={}) ===", outcome.validated);
        assert!(
            outcome.validated,
            "{name} naga validation failed: {:?}",
            outcome.error
        );
    }
}

#[test]
fn test_wgsl_pointer_params() {
    let wgsl = r#"
fn bar(p_x: ptr<function, f32>) {
    (*p_x) += 1.0;
}

fn foo(p_x: ptr<function, f32>, p_v: ptr<function, vec3f>) -> f32 {
    bar(p_x);
    (*p_v) = vec3f(1.0, 2.0, 3.0);
    return (*p_x);
}

@fragment
fn fs_main(@builtin(position) pos: vec4f) -> @location(0) vec4f {
    var a: f32 = 0.0;
    var b: vec3f = vec3f(0.0);
    let r = foo(&a, &b);
    return vec4f(b + vec3f(a + r), 1.0);
}
"#;
    let module = naga::front::wgsl::parse_str(wgsl).expect("naga parse");
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator.validate(&module).expect("naga validate");
}
