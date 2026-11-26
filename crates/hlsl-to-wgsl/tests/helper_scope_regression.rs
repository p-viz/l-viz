//! Regression gate for §9.2.3 / RENDER-CONTRACT 9.3: helper functions must be
//! able to reference shader-body (module-level HLSL) declarations, and
//! sibling-scope redeclarations must stay scope-local in the emitted WGSL.
//!
//! Failure classes covered:
//! 1. Helper-referenced body declarations hoisted to module `var<private>`
//!    (previously: `no definition in scope for identifier: res`).
//! 2. Scope-aware declarations — a local declared independently inside
//!    sibling `if`/`else` branches and again at body top level must emit a
//!    fresh `var` per scope (previously: the 2nd/3rd declarations became
//!    assignments to an out-of-scope variable,
//!    `no definition in scope for identifier: ret7`).

use hlsl_frontend::parse;
use l_viz_hlsl_to_wgsl::{FragmentKind, render_contract_wgsl, render_wgsl};

fn naga_ok(wgsl: &str) -> bool {
    let module = naga::front::wgsl::parse_str(wgsl).expect("wgsl parse");
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .is_ok()
}

/// Distilled from the corpus repro (mandelbox-style warp shader): module-level
/// state seeded from constants, helpers reading it, and `ret7` redeclared in
/// sibling branches + at body top level.
const REPRO: &str = r#"
static const float res = 128, res2 = 64, change = 0.25;
float limit, dist, struc;
float2 fstep2(float2 xy) { return 1.0/res*round(res*xy); }
float GetDist(float2 uvi) { float2 tmp; tmp = fstep2(tex2D(sampler_main, uvi).gb);
  return 1-(tmp.y + 1.0/res2*(tmp.x-.505)); }
float3 Get1(float2 uvi) { return lerp(GetPixel(uvi), GetBlur1(uvi), change*4); }
shader_body {
  dist = GetDist(uv);
  limit = 40 + 80 * dist;
  struc = length(dist.xx) * 0.03;
  if (rad < 0.5) {
    float3 ret7 = ret;
    ret.z = 0.71 - ret7.x;
  } else {
    float3 ret7 = ret;
    ret.x = 0.71 - ret7.y;
  }
  float3 ret7 = ret;
  ret.y = 0.71 - ret7.z;
  ret = lerp(ret, Get1(uv_orig), 0.1);
}
"#;

#[test]
fn contract_mode_hoists_helper_referenced_decls_and_naga_validates() {
    let program = parse(REPRO).unwrap();
    let wgsl = render_contract_wgsl(&program, FragmentKind::Warp).unwrap();

    // The module-level declarations the helpers reference are hoisted.
    assert!(
        wgsl.contains("var<private> res: f32"),
        "res must be hoisted to module scope:\n{wgsl}"
    );
    assert!(
        wgsl.contains("var<private> res2: f32"),
        "res2 must be hoisted to module scope:\n{wgsl}"
    );
    assert!(
        wgsl.contains("var<private> change: f32"),
        "change must be hoisted to module scope:\n{wgsl}"
    );
    // Body-only declarations are not hoisted (they stay fs_main locals).
    assert!(
        !wgsl.contains("var<private> dist: f32"),
        "dist is not helper-referenced and must stay a local:\n{wgsl}"
    );
    assert!(
        naga_ok(&wgsl),
        "contract warp module must be naga-valid:\n{wgsl}"
    );
}

#[test]
fn contract_mode_redeclarations_stay_scope_local() {
    let program = parse(REPRO).unwrap();
    let wgsl = render_contract_wgsl(&program, FragmentKind::Warp).unwrap();

    // Three separate declarations: then-branch, else-branch, body top level.
    let decls = wgsl.matches("var ret7: vec3f").count();
    assert_eq!(
        decls, 3,
        "each scope must declare its own ret7 (got {decls}):\n{wgsl}"
    );
    assert!(
        naga_ok(&wgsl),
        "branch-local redeclarations must validate:\n{wgsl}"
    );
}

#[test]
fn standalone_mode_scope_fix_holds() {
    // The scope-aware `declared` handling is shared with the legacy
    // standalone path; the same repro must validate there too.
    let program = parse(REPRO).unwrap();
    let wgsl = render_wgsl(&program).unwrap();
    assert!(
        naga_ok(&wgsl),
        "standalone module must be naga-valid:\n{wgsl}"
    );
}

/// Corpus-soak regression (t-viz, 2026-08-30): a body declaration named like
/// a q-var (`float zoom`) that a helper references must NOT hoist to a second
/// module-scope declaration next to the q-var copy
/// (`redefinition of \`zoom\``). Helpers read the existing q-var module copy;
/// the body's declaration stays a fs_main local that shadows it.
#[test]
fn contract_mode_hoist_does_not_collide_with_qvar_module_decls() {
    let program = parse(REPRO_QVAR_COLLISION).unwrap();
    let wgsl = render_contract_wgsl(&program, FragmentKind::Warp).unwrap();
    let decls = wgsl.matches("var<private> zoom").count();
    assert_eq!(
        decls, 1,
        "zoom must be declared exactly once at module scope (got {decls}):\n{wgsl}"
    );
    assert!(
        naga_ok(&wgsl),
        "qvar/hoist collision must still naga-validate:\n{wgsl}"
    );
}

const REPRO_QVAR_COLLISION: &str = r#"
float zoom = 1.0;
float GetZoomed(float2 uvi) { return tex2D(sampler_main, uv * zoom).x; }
shader_body {
  zoom = q7;
  ret = vec3(GetZoomed(uv), rad, 0.0);
}
"#;

/// Corpus regression (2026-08-30, ofs family — 60 presets): HLSL matrix *
/// scalar is element-wise and keeps the matrix type. Coercing the scalar to
/// a vector turned `mat2x2(...) * 4` into a mat-vec product (-> vec2) and
/// broke module-level matrix declarations
/// (`the type of \`ofs\` is expected to be mat2x2<f32>, but got vec2<f32>`).
#[test]
fn matrix_scalar_mul_keeps_matrix_shape() {
    let program = parse(REPRO_OFS).unwrap();
    let wgsl = render_contract_wgsl(&program, FragmentKind::Warp).unwrap();
    // The matrix declaration survives as a matrix (element-wise scalar mul).
    assert!(
        wgsl.contains("var ofs: mat2x2<f32>"),
        "ofs must stay a mat2x2:\n{wgsl}"
    );
    assert!(
        naga_ok(&wgsl),
        "matrix*scalar module must be naga-valid:\n{wgsl}"
    );
}

const REPRO_OFS: &str = r#"
static float2x2 ofs = float2x2(texsize.z, 0, 0, texsize.w) * 4;
static float2x2 ofs2 = 4.0 * float2x2(1, 0, 0, 1);
shader_body {
  dx = tex2D(sampler_main, uv + ofs[0]).x - tex2D(sampler_main, uv - ofs[1]).x;
  ret = tex2D(sampler_main, uv * ofs).xyz;
}
"#;

/// Matrix-typed implicit inputs that are not part of the contract (the
/// `rot_s*/rot_d*` family) must emit correctly typed fallbacks — previously
/// `shape_ty`'s catch-all emitted them as scalar f32 and any indexed access
/// (`rot_d1[1].x`) failed with `Invalid sub-access into type [0]`.
#[test]
fn contract_mode_matrix_inputs_emit_typed_fallbacks() {
    let program = parse(REPRO_ROT).unwrap();
    let wgsl = render_contract_wgsl(&program, FragmentKind::Warp).unwrap();
    assert!(
        wgsl.contains("var<private> rot_d1: mat4x4<f32>"),
        "rot_d1 must be declared as mat4x4 fallback:\n{wgsl}"
    );
    assert!(
        naga_ok(&wgsl),
        "indexed matrix input must naga-validate:\n{wgsl}"
    );
}

const REPRO_ROT: &str = r#"
shader_body {
  float3 ret1 = float3(
    GetPixel(uv + q4 * 0.06 * abs(rot_d1[1].x)).x,
    GetPixel(uv + float2(0.0, rot_d1[1].y)).y,
    GetPixel(uv).z);
  ret = ret1;
}
"#;

/// The canonical corpus repro: the full mandelbox preset whose warp module
/// exercised both failure classes on hardware (t-viz hidden error, 2026-08-30).
#[test]
fn mandelbox_preset_contract_modules_naga_validate() {
    let src = include_str!("fixtures/mandelbox_helper_scope.milk");
    let preset = milk_parser::parse(src).expect("preset parse");
    let ir = milk_ir::from_preset(&preset);

    let stages = [
        (FragmentKind::Warp, &ir.shaders.warp),
        (FragmentKind::Composite, &ir.shaders.composite),
    ];
    for (kind, text) in stages {
        assert!(!text.trim().is_empty(), "stage {kind:?} unexpectedly empty");
        let program = parse(text).unwrap();
        let wgsl = render_contract_wgsl(&program, kind).unwrap();
        assert!(
            naga_ok(&wgsl),
            "{kind:?} contract module must be naga-valid:\n{wgsl}"
        );
    }
}
