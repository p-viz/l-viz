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
/// struct, in layout order. This is the WGSL mirror of the host renderer's
/// binding-0 uniform struct (t-viz `ShaderUniforms`), field-for-field and
/// byte-for-byte, so a host that writes `ShaderUniforms` once serves every ISF
/// `AudioBlock` readback identically. The `i_channel_pad` / `pad` members hold
/// the host's explicit std140 alignment so the WGSL struct never deviates from
/// the C-side layout (including around the 16-byte-aligned vec4 members).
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
    // 12-byte pad aligns i_channel_resolution (array<vec4>) to 16 bytes.
    ("f32", "i_channel_pad0"),
    ("f32", "i_channel_pad1"),
    ("f32", "i_channel_pad2"),
    ("array<vec4<f32>, 10>", "i_channel_resolution"),
    ("vec4<f32>", "i_mouse"),
    ("u32", "i_mouse_button"),
    ("f32", "i_sample_rate"),
    // 8-byte pad aligns rand_frame (vec4) to 16 bytes.
    ("f32", "pad0"),
    ("f32", "pad1"),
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Byte size of a WGSL type (as laid out in a `var<uniform>` block).
    fn wgsl_type_size(ty: &str) -> usize {
        match ty {
            "f32" | "u32" => 4,
            "vec2<f32>" => 8,
            "vec3<f32>" => 12,
            "vec4<f32>" => 16,
            "array<vec4<f32>, 10>" => 160,
            _ => panic!("unknown AudioBlock field type {ty}"),
        }
    }

    /// The WGSL `AudioBlock` must be a byte-for-byte mirror of the host
    /// binding-0 uniform struct (t-viz `ShaderUniforms`): same field order,
    /// types, padding, and total size (304 bytes = 19 × vec4).
    #[test]
    fn audio_block_mirrors_host_shader_uniforms() {
        let names: Vec<&str> = AUDIO_FIELDS.iter().map(|(_, n)| *n).collect();
        let expect_first = [
            "bass",
            "mid",
            "treble",
            "total_energy",
            "spectral_flux",
            "beat",
            "time",
            "delta_time",
            "resolution",
        ];
        assert!(
            names.starts_with(&expect_first),
            "leading host fields must match ShaderUniforms, got {names:?}"
        );
        assert_eq!(AUDIO_FIELDS[9], ("f32", "bass_att"));
        assert_eq!(AUDIO_FIELDS[10], ("f32", "mid_att"));
        assert_eq!(AUDIO_FIELDS[11], ("f32", "treble_att"));
        assert_eq!(AUDIO_FIELDS[12], ("f32", "total_energy_att"));
        assert_eq!(AUDIO_FIELDS[13], ("f32", "i_audio_level_l"));
        assert_eq!(AUDIO_FIELDS[14], ("f32", "i_audio_level_r"));
        assert_eq!(AUDIO_FIELDS[15], ("f32", "i_audio"));
        assert_eq!(AUDIO_FIELDS[20], ("f32", "i_channel_pad0"));
        assert_eq!(AUDIO_FIELDS[21], ("f32", "i_channel_pad1"));
        assert_eq!(AUDIO_FIELDS[22], ("f32", "i_channel_pad2"));
        assert_eq!(
            AUDIO_FIELDS[23],
            ("array<vec4<f32>, 10>", "i_channel_resolution")
        );
        assert_eq!(AUDIO_FIELDS[24], ("vec4<f32>", "i_mouse"));
        assert_eq!(AUDIO_FIELDS[25], ("u32", "i_mouse_button"));
        assert_eq!(AUDIO_FIELDS[26], ("f32", "i_sample_rate"));
        assert_eq!(AUDIO_FIELDS[27], ("f32", "pad0"));
        assert_eq!(AUDIO_FIELDS[28], ("f32", "pad1"));
        assert_eq!(AUDIO_FIELDS[29], ("vec4<f32>", "rand_frame"));

        let total: usize = AUDIO_FIELDS.iter().map(|(ty, _)| wgsl_type_size(ty)).sum();
        assert_eq!(
            total, 304,
            "AudioBlock must total 304 bytes (ShaderUniforms)"
        );
        assert!(total % 16 == 0, "AudioBlock size must stay 16-byte aligned");
    }

    /// The WGSL struct emission must include every mirrored field so offsets
    /// never collapse around a skipped member.
    #[test]
    fn audio_block_struct_emits_every_field() {
        let block = audio_block_struct();
        for (_, name) in AUDIO_FIELDS {
            assert!(
                block.contains(&format!("{name}:")),
                "AudioBlock must declare `{name}`:\n{block}"
            );
        }
    }
}
