#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct WarpVertex {
    pub position: [f32; 2],
    pub uv: [f32; 2],
}

#[derive(Debug, Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct GeometryVertex {
    pub position: [f32; 2],
    pub color: [f32; 4],
    /// Texture coordinates for textured custom shapes; unused generators
    /// emit [0, 0]. Sampled against the feedback texture when the fill
    /// pipeline is one of the textured variants.
    pub uv: [f32; 2],
}

#[derive(Debug, Clone)]
pub struct DynamicDrawCall {
    pub pipeline_type: String,
    pub vertex_offset: u32,
    pub vertex_count: u32,
}
