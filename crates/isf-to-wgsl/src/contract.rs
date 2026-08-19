//! The frozen render contract (see `docs/RENDER-CONTRACT.md`).
//!
//! Canonical WGSL-side definitions shared with host renderers (t-viz, g-viz):
//! fixed binding indices, the `Uniforms` struct layout, and the iChannel
//! mappings ISF shaders consume. Mirrors `hlsl-to-wgsl::contract` so a single
//! bind group layout serves both MilkDrop and ISF pipelines.

/// Fixed binding indices (canonical form of t-viz `renderer::bindings`).
pub const BINDING_UNIFORM: u32 = 0;
pub const BINDING_FFT_STORAGE: u32 = 1;
pub const BINDING_ISF_UNIFORM: u32 = 2;
pub const BINDING_FEEDBACK: u32 = 3;
pub const BINDING_SAMPLER_FEEDBACK: u32 = 24;

/// iChannel `n`: texture at `4 + 2n`, sampler at `5 + 2n`.
pub const fn ichannel_texture(n: u32) -> u32 {
    4 + n * 2
}
pub const fn ichannel_sampler(n: u32) -> u32 {
    5 + n * 2
}

/// `(wgsl_type, field)` for every field of the canonical ISF-facing `AudioBlock`
/// struct, in layout order. Mirrors t-viz `_isf_audio_block` / the ISF `Uniforms`
/// contract so a host writes it once and ISF shaders read it identically.
pub const AUDIO_FIELDS: &[(&str, &str)] = &[
    ("f32", "bass"),
    ("f32", "mid"),
    ("f32", "treble"),
    ("f32", "total_energy"),
    ("f32", "spectral_flux"),
    ("u32", "beat"),
    ("f32", "time"),
    ("f32", "delta_time"),
    ("vec2<f32>", "resolution"),
    ("f32", "i_audio_level_l"),
    ("f32", "i_audio_level_r"),
    ("f32", "i_audio_total"),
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

/// Emit the canonical `AudioBlock` struct declaration.
pub fn audio_block_struct() -> String {
    let mut out = String::from("struct AudioBlock {\n");
    for (ty, name) in AUDIO_FIELDS {
        out.push_str(&format!("    {name}: {ty},\n"));
    }
    out.push_str("}\n");
    out
}

/// ISF scalar/vec input names that read directly from the shared `AudioBlock`.
/// Returns `Some(expr)` referencing `audio` (the block instance) or `None` if
/// the name needs a table look-up instead (iMouse etc. are handled by the
/// codegen's own mapping).
pub fn uniform_source(name: &str) -> Option<&'static str> {
    match name {
        "TIME" | "iTime" => Some("audio.time"),
        "TIMEDELTA" | "iTimeDelta" => Some("audio.delta_time"),
        "RENDERSIZE" | "iResolution" => Some("vec2f(audio.resolution.x, audio.resolution.y)"),
        "iMouse" => Some("audio.i_mouse.xy"),
        "DATE" | "iDate" => Some(
            "vec4f(audio.i_date_year, audio.i_date_month, audio.i_date_day, audio.i_date_seconds)",
        ),
        "u_bass" | "iBass" => Some("audio.bass"),
        "u_mid" | "iMid" => Some("audio.mid"),
        "u_treble" | "iTreble" => Some("audio.treble"),
        "u_energy" => Some("audio.total_energy"),
        "u_spectral_flux" => Some("audio.spectral_flux"),
        "FRAMEINDEX" => Some("i32(audio.time * 60.0)"),
        "iChannelResolution" => Some("audio.i_channel_resolution"),
        "iSampleRate" => Some("audio.i_sample_rate"),
        "iMouse_button" | "iMouseButton" => Some("f32(audio.i_mouse_button)"),
        _ => None,
    }
}
