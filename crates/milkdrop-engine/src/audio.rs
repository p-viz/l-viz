/// Host-agnostic audio snapshot consumed by [`crate::MathEngine`].
///
/// Mirrors the subset of t-viz's `AudioFeatures` the equations actually
/// read. Hosts convert their own FFT feature struct into this at the call
/// boundary (see `t-viz`'s `From<&AudioFeatures>` impl).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngineAudio {
    /// Absolute (unnormalized) bands, carried for host parity/tests.
    pub bass: f32,
    pub mid: f32,
    pub treble: f32,
    pub bass_rel: f32,
    pub mid_rel: f32,
    pub treble_rel: f32,
    pub bass_att: f32,
    pub mid_att: f32,
    pub treble_att: f32,
    /// MilkDrop-normalized spectrum bands (left channel).
    pub milkdrop_bins_l: [f32; 512],
    /// MilkDrop-normalized spectrum bands (right channel).
    pub milkdrop_bins_r: [f32; 512],
    /// Mono waveform, carried for host parity/tests.
    pub waveform: [f32; 512],
    /// Waveform samples (left channel).
    pub waveform_l: [f32; 512],
    /// Waveform samples (right channel).
    pub waveform_r: [f32; 512],
}

impl Default for EngineAudio {
    fn default() -> Self {
        Self {
            bass: 0.0,
            mid: 0.0,
            treble: 0.0,
            bass_rel: 0.0,
            mid_rel: 0.0,
            treble_rel: 0.0,
            bass_att: 0.0,
            mid_att: 0.0,
            treble_att: 0.0,
            milkdrop_bins_l: [0.0; 512],
            milkdrop_bins_r: [0.0; 512],
            waveform: [0.0; 512],
            waveform_l: [0.0; 512],
            waveform_r: [0.0; 512],
        }
    }
}
