import re

base = r'D:\code\github\l-viz\crates\milkdrop-engine\src'

# 1. custom_shapes.rs — add sources param + push per draw block
p = base + r'\custom_shapes.rs'
c = open(p, newline='').read()
nl = '\r\n' if '\r\n' in c else '\n'
c = c.replace(
    '    shape_states: &mut [Vec<nseel2::Scope>],\n    out_vertices: &mut Vec<GeometryVertex>,\n    out_draw_calls: &mut Vec<DynamicDrawCall>,',
    '    shape_states: &mut [Vec<nseel2::Scope>],\n    out_vertices: &mut Vec<GeometryVertex>,\n    out_draw_calls: &mut Vec<DynamicDrawCall>,\n    sources: &mut Vec<crate::math_engine::GeomDrawSource>,')
# push source after each of the 3 push sites in this file (fill, border, thick)
c = c.replace('''            out_draw_calls.push(DynamicDrawCall {
                pipeline_type: fill_pipeline.to_string(),
                vertex_offset: fill_offset,
                vertex_count: fill_count,
            });''', '''            out_draw_calls.push(DynamicDrawCall {
                pipeline_type: fill_pipeline.to_string(),
                vertex_offset: fill_offset,
                vertex_count: fill_count,
            });
            sources.push(crate::math_engine::GeomDrawSource::Shape(s_idx));''')
c = c.replace('''            out_draw_calls.push(DynamicDrawCall {
                pipeline_type: border_pipeline.to_string(),
                vertex_offset: border_offset,
                vertex_count: border_count,
            });''', '''            out_draw_calls.push(DynamicDrawCall {
                pipeline_type: border_pipeline.to_string(),
                vertex_offset: border_offset,
                vertex_count: border_count,
            });
            sources.push(crate::math_engine::GeomDrawSource::Shape(s_idx));''')
c = c.replace('''                out_draw_calls.push(DynamicDrawCall {
                    pipeline_type: border_pipeline.to_string(),
                    vertex_offset: thick_offset,
                    vertex_count: thick_count,
                });''', '''                out_draw_calls.push(DynamicDrawCall {
                    pipeline_type: border_pipeline.to_string(),
                    vertex_offset: thick_offset,
                    vertex_count: thick_count,
                });
                sources.push(crate::math_engine::GeomDrawSource::Shape(s_idx));''')
open(p, 'w', newline='').write(c)

# 2. custom_waves.rs
p = base + r'\custom_waves.rs'
c = open(p, newline='').read()
c = c.replace('    custom_wave_t_vars: &mut [[f64; 8]; 4],\n    out_vertices: &mut Vec<GeometryVertex>,\n    out_draw_calls: &mut Vec<DynamicDrawCall>,',
              '    custom_wave_t_vars: &mut [[f64; 8]; 4],\n    out_vertices: &mut Vec<GeometryVertex>,\n    out_draw_calls: &mut Vec<DynamicDrawCall>,\n    sources: &mut Vec<crate::math_engine::GeomDrawSource>,')
c = c.replace('''            out_draw_calls.push(DynamicDrawCall {
                pipeline_type: pt_name.clone(),
                vertex_offset: offset,
                vertex_count: count,
            });''', '''            out_draw_calls.push(DynamicDrawCall {
                pipeline_type: pt_name.clone(),
                vertex_offset: offset,
                vertex_count: count,
            });
            sources.push(crate::math_engine::GeomDrawSource::Wave(w_idx));''')
c = c.replace('''                out_draw_calls.push(DynamicDrawCall {
                    pipeline_type: pt_name,
                    vertex_offset: offset,
                    vertex_count: count,
                });''', '''                out_draw_calls.push(DynamicDrawCall {
                    pipeline_type: pt_name,
                    vertex_offset: offset,
                    vertex_count: count,
                });
                sources.push(crate::math_engine::GeomDrawSource::Wave(w_idx));''')
open(p, 'w', newline='').write(c)

# 3. builtin_waves.rs
p = base + r'\builtin_waves.rs'
c = open(p, newline='').read()
c = c.replace('    out_vertices: &mut Vec<GeometryVertex>,\n    out_draw_calls: &mut Vec<DynamicDrawCall>,\n) {',
              '    out_vertices: &mut Vec<GeometryVertex>,\n    out_draw_calls: &mut Vec<DynamicDrawCall>,\n    sources: &mut Vec<crate::math_engine::GeomDrawSource>,\n) {')
c = c.replace('''        out_draw_calls.push(DynamicDrawCall {
            pipeline_type: pipeline_type.clone(),
            vertex_offset: offset,
            vertex_count: count,
        });''', '''        out_draw_calls.push(DynamicDrawCall {
            pipeline_type: pipeline_type.clone(),
            vertex_offset: offset,
            vertex_count: count,
        });
        sources.push(crate::math_engine::GeomDrawSource::BuiltinWave);''')
c = c.replace('''            out_draw_calls.push(DynamicDrawCall {
                pipeline_type: pipeline_type.clone(),
                vertex_offset: offset,
                vertex_count: count,
            });''', '''            out_draw_calls.push(DynamicDrawCall {
                pipeline_type: pipeline_type.clone(),
                vertex_offset: offset,
                vertex_count: count,
            });
            sources.push(crate::math_engine::GeomDrawSource::BuiltinWave);''')
open(p, 'w', newline='').write(c)

# 4. motion_vectors.rs
p = base + r'\motion_vectors.rs'
c = open(p, newline='').read()
c = c.replace('    out_draw_calls: &mut Vec<DynamicDrawCall>,\n) {',
              '    out_draw_calls: &mut Vec<DynamicDrawCall>,\n    sources: &mut Vec<crate::math_engine::GeomDrawSource>,\n) {')
c = c.replace('''        out_draw_calls.push(DynamicDrawCall {
            pipeline_type: "line".to_string(), // drawn as standard lines
            vertex_offset: start_offset,
            vertex_count: count,
        });''', '''        out_draw_calls.push(DynamicDrawCall {
            pipeline_type: "line".to_string(), // drawn as standard lines
            vertex_offset: start_offset,
            vertex_count: count,
        });
        sources.push(crate::math_engine::GeomDrawSource::MotionVectors);''')
open(p, 'w', newline='').write(c)

print('helpers threaded')
