//! The frozen render contract (see `webgpu-milk/docs/RENDER-CONTRACT.md`).
//!
//! Canonical WGSL-side definitions shared with host renderers like t-viz:
//! fixed binding indices and the `Uniforms` struct layout. Frontends that
//! emit warp/composite shaders target exactly these so a host renderer can
//! stay unchanged.

/// Fixed binding indices (canonical form of t-viz `renderer::bindings`).
pub const BINDING_UNIFORM: u32 = 0;
pub const BINDING_FFT_STORAGE: u32 = 1;
pub const BINDING_ISF_UNIFORM: u32 = 2;
pub const BINDING_FEEDBACK: u32 = 3;
pub const BINDING_SAMPLER: u32 = 24;
pub const BINDING_MILKDROP_Q: u32 = 25;
pub const BINDING_HUE: u32 = 26;
pub const BINDING_GEOM_CONSTS: u32 = 31;
pub const BINDING_WARP_FIELD: u32 = 35;

/// iChannel `n`: texture at `4 + 2n`, sampler at `5 + 2n`.
pub const fn ichannel_texture(n: u32) -> u32 {
    4 + n * 2
}
pub const fn ichannel_sampler(n: u32) -> u32 {
    5 + n * 2
}

/// `(wgsl_type, field)` for every field of the canonical `Uniforms` struct, in
/// layout order. Mirrors t-viz `ShaderUniforms`/`AudioBlock` so a host writes
/// it exactly once and every frontend reads it identically.
pub const UNIFORM_FIELDS: &[(&str, &str)] = &[
    ("f32", "bass"),
    ("f32", "mid"),
    ("f32", "treble"),
    ("f32", "total_energy"),
    ("f32", "spectral_flux"),
    ("u32", "beat"),
    ("f32", "time"),
    ("f32", "delta_time"),
    ("vec2<f32>", "resolution"),
    ("f32", "bass_att"),
    ("f32", "mid_att"),
    ("f32", "treble_att"),
    ("f32", "total_energy_att"),
    ("f32", "i_audio_level_l"),
    ("f32", "i_audio_level_r"),
    ("f32", "i_audio"),
    ("f32", "i_date_year"),
    ("f32", "i_date_month"),
    ("f32", "i_date_day"),
    ("f32", "i_date_seconds"),
    ("f32", "progress"),
    ("u32", "frame"),
    ("array<vec4<f32>, 10>", "i_channel_resolution"),
    ("vec4<f32>", "i_mouse"),
    ("u32", "i_mouse_button"),
    ("f32", "i_sample_rate"),
    ("vec4<f32>", "rand_frame"),
];

/// Emit the canonical `Uniforms` struct declaration.
pub fn uniforms_struct() -> String {
    let mut out = String::from("struct Uniforms {\n");
    for (ty, name) in UNIFORM_FIELDS {
        out.push_str(&format!("    {name}: {ty},\n"));
    }
    out.push_str("}\n");
    out
}

/// MilkDrop scalar/vec inputs readable directly from the shared `Uniforms`
/// block (or the feedback varyings). Returns `Some(src)` if `name` maps onto
/// a contract field; `None` if it needs another source.
pub fn uniform_source(name: &str) -> Option<&'static str> {
    match name {
        "uv" | "uv_orig" => Some("varying"),
        "treb" => Some("treble"),
        "vol" => Some("total_energy"),
        "treb_att" => Some("treble_att"),
        "vol_att" => Some("total_energy_att"),
        _ => {
            for (_, field) in UNIFORM_FIELDS {
                if *field == name {
                    return Some(field);
                }
            }
            None
        }
    }
}

/// MilkDrop inputs derived from the live `Uniforms` (resolution/time) rather
/// than stored as fields. Returns the WGSL expression the renderer can use to
/// (a) declare the module-scope private and (b) (re)assign it each frame.
/// These mirror t-viz's `generate_milkdrop_preamble` macros.
pub fn computed_source(name: &str) -> Option<&'static str> {
    match name {
        "aspect" => Some(
            "vec4f(params.resolution.x / max(params.resolution.y, 1.0), 1.0, 1.0, params.resolution.y / max(params.resolution.x, 1.0))",
        ),
        "texsize" => Some(
            "vec4f(max(params.resolution.x, 1.0), max(params.resolution.y, 1.0), 1.0 / max(params.resolution.x, 1.0), 1.0 / max(params.resolution.y, 1.0))",
        ),
        "texsize_noise_lq" | "texsize_noise_mq" | "texsize_noise_hq" => {
            Some("vec4f(256.0, 256.0, 0.00390625, 0.00390625)")
        }
        "texsize_noisevol_hq" => Some("vec4f(32.0, 32.0, 32.0, 0.03125)"),
        "texsize_noisevol_lq" => Some("vec4f(16.0, 16.0, 16.0, 0.0625)"),
        "slow_roam_cos" => Some(
            "vec4f(cos(params.time * 0.005), cos(params.time * 0.005 + 1.256), cos(params.time * 0.005 + 2.256), cos(params.time * 0.005 + 3.256))",
        ),
        "slow_roam_sin" => Some(
            "vec4f(sin(params.time * 0.005), sin(params.time * 0.005 + 1.256), sin(params.time * 0.005 + 2.256), sin(params.time * 0.005 + 3.256))",
        ),
        "roam_cos" => Some(
            "vec4f(cos(params.time * 0.3), cos(params.time * 0.3 + 1.256), cos(params.time * 0.3 + 2.256), cos(params.time * 0.3 + 3.256))",
        ),
        "roam_sin" => Some(
            "vec4f(sin(params.time * 0.3), sin(params.time * 0.3 + 1.256), sin(params.time * 0.3 + 2.256), sin(params.time * 0.3 + 3.256))",
        ),
        // Non-zero per-preset seed so `normalize(rand_preset)` never yields NaN.
        // ponytail: deterministic constant; upgrade to a per-load uniform if per-run variance is wanted.
        "rand_preset" | "rand_start" => Some("vec4f(0.3713, 0.7191, 0.5237, 0.8419)"),
        "fps" => Some("select(60.0, 1.0 / max(params.delta_time, 1e-4), params.delta_time > 1e-6)"),
        s if s.starts_with("texsize_") => Some("vec4f(256.0, 256.0, 0.00390625, 0.00390625)"),
        _ => None,
    }
}

/// Explicit UV address-mode override encoded in a MilkDrop sampler prefix
/// (`fw_`/`pw_`/`bw_` = wrap; `fc_`/`pc_`/`bc_` = clamp). Bare samplers return
/// `None` and defer to the host sampler's address mode (`bTexWrap` / Repeat).
pub fn sampler_uv_override(name: &str) -> Option<&'static str> {
    let base = name.strip_prefix("sampler_").unwrap_or(name);
    if base.starts_with("fw_") || base.starts_with("pw_") || base.starts_with("bw_") {
        Some("wrap")
    } else if base.starts_with("fc_") || base.starts_with("pc_") || base.starts_with("bc_") {
        Some("clamp")
    } else {
        None
    }
}

/// Whether an input is the per-vertex `rad`/`ang` pair (composite only: the
/// composite mesh feeds these at fragment location 2 as `rad_ang`).
pub fn is_radial_vertex(name: &str) -> bool {
    matches!(name, "rad" | "ang")
}

/// Canonical MilkDrop sampler identifier for a referenced sampler name, folding
/// `fw_`/`bw_`/`pw_`/`pc_` aliases and texpack/texture-pack names onto their
/// shared binding slot. Mirrors t-viz's `generate_milkdrop_preamble` aliases.
pub fn canonical_sampler(name: &str) -> String {
    let base = name.strip_prefix("sampler_").unwrap_or(name);
    let mut b = base;
    for p in ["fw_", "fc_", "bw_", "bc_", "pw_", "pc_"] {
        if let Some(r) = b.strip_prefix(p) {
            b = r;
            break;
        }
    }
    match b {
        "main" => "sampler_main".to_string(),
        "worms" => "sampler_noise_lq".to_string(),
        "audio" => "sampler_audio".to_string(),
        "noise_lq" | "noise_mq" | "noise_hq" => format!("sampler_{b}"),
        // noisevol_lq aliases the hq volume atlas (t-viz preamble).
        "noisevol_lq" | "noisevol_hq" => "sampler_noisevol_hq".to_string(),
        "blur1" | "blur2" | "blur3" => format!("sampler_{b}"),
        // All sampler_randNN tiles live in the one rand atlas.
        b if b.starts_with("rand") => "sampler_rand".to_string(),
        // Anything else (the texture-pack family, sampler_smalltiled, custom)
        // resolves to the texpack slot.
        _ => "sampler_texpack".to_string(),
    }
}

/// Fixed (texture_binding, sampler_binding) for a canonical sampler, matching
/// the frozen render contract Part B and t-viz's MilkDrop bind group.
pub fn sampler_slot(canonical: &str) -> Option<(u32, u32)> {
    match canonical {
        "sampler_main" => Some((3, 24)),
        "sampler_audio" => Some((4, 5)),
        "sampler_noise_lq" => Some((6, 7)),
        "sampler_noise_mq" => Some((8, 9)),
        "sampler_noise_hq" => Some((10, 11)),
        "sampler_noisevol_hq" => Some((12, 13)),
        "sampler_blur1" => Some((14, 15)),
        "sampler_blur2" => Some((16, 17)),
        "sampler_blur3" => Some((18, 19)),
        "sampler_rand" => Some((20, 21)),
        "sampler_texpack" => Some((22, 23)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computed_sources_and_uv_overrides() {
        let rp = computed_source("rand_preset").expect("rand_preset");
        assert!(rp.contains("vec4f(") && !rp.contains("vec4f(0.0"));
        assert!(computed_source("fps").is_some());
        assert!(computed_source("texsize_custom").is_some());

        assert_eq!(sampler_uv_override("sampler_fw_main"), Some("wrap"));
        assert_eq!(sampler_uv_override("sampler_pw_noise_lq"), Some("wrap"));
        assert_eq!(sampler_uv_override("sampler_fc_main"), Some("clamp"));
        assert_eq!(sampler_uv_override("sampler_pc_main"), Some("clamp"));
        assert_eq!(sampler_uv_override("sampler_main"), None);
    }

    #[test]
    fn tex3d_and_fw_fc_emit_valid_wgsl() {
        let hlsl = r#"
        shader_body {
            float3 a = tex2D(sampler_fw_main, uv).xyz;
            float3 b = tex2D(sampler_fc_main, uv).xyz;
            float4 n = tex3D(sampler_noisevol_hq, float3(uv, time));
            ret = (a + b) * 0.5 + n.xyz;
        }
        "#;
        let prog = hlsl_frontend::parse(hlsl).unwrap();
        let wgsl = crate::render_contract_wgsl(&prog, crate::FragmentKind::Warp).unwrap();
        assert!(wgsl.contains("fract("), "fw_ sampler should wrap UV");
        assert!(wgsl.contains("clamp("), "fc_ sampler should clamp UV");
        assert!(
            wgsl.contains("fn _tex3d_atlas("),
            "tex3D should emit atlas helper"
        );
        naga::front::wgsl::parse_str(&wgsl).expect("WGSL must validate in naga");
    }
}
