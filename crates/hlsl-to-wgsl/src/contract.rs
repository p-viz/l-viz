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
