use l_viz::transpile_isf;

#[test]
fn test_all_10_shaders_transpile() {
    let shaders = [
        (
            "BitStreamer",
            include_str!("../../../shaders/isf/full-shader-suite/BitStreamer.fs"),
        ),
        (
            "Cubes",
            include_str!("../../../shaders/isf/full-shader-suite/Cubes.fs"),
        ),
        (
            "Cubes+Spheres",
            include_str!("../../../shaders/isf/full-shader-suite/Cubes+Spheres.fs"),
        ),
        (
            "DotWorld",
            include_str!("../../../shaders/isf/full-shader-suite/DotWorld.fs"),
        ),
        (
            "FluidDynamics",
            include_str!("../../../shaders/isf/full-shader-suite/FluidDynamics.fs"),
        ),
        (
            "HoleWorld1",
            include_str!("../../../shaders/isf/full-shader-suite/HoleWorld1.fs"),
        ),
        (
            "Jazz Universe",
            include_str!("../../../shaders/isf/full-shader-suite/Jazz Universe.fs"),
        ),
        (
            "VoxelEngine",
            include_str!("../../../shaders/isf/full-shader-suite/VoxelEngine.fs"),
        ),
        (
            "PhiPiSpiral",
            include_str!("../../../shaders/isf/full-shader-suite/PhiPiSpiral.fs"),
        ),
        (
            "RepeatedObjects",
            include_str!("../../../shaders/isf/full-shader-suite/RepeatedObjects.fs"),
        ),
    ];

    for (name, src) in shaders {
        let outcome = transpile_isf(src).unwrap_or_else(|e| panic!("{name} transpile error: {e}"));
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
