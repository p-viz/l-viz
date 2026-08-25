import sys
p = r'D:\code\github\l-viz\crates\milkdrop-engine\src\math_engine.rs'
c = open(p, newline='').read()
nl = '\r\n' if '\r\n' in c else '\n'

def blk(s):
    return s.replace('\n', nl)

# Thread sources through helper invocations
pairs = [
("""            out_vertices,
            out_draw_calls,
        );

        // 2. Evaluate custom waves""".replace('\n', nl),
"""            out_vertices,
            out_draw_calls,
            sources,
        );

        // 2. Evaluate custom waves""".replace('\n', nl)),
("""        custom_waves::evaluate_waves(
            &self.context,
            features,
            &mut self.interpreter,""",
 """        custom_waves::evaluate_waves(
            &self.context,
            features,
            &mut self.interpreter,"""),
]
# shapes call: add sources arg
c = c.replace(blk("""            &mut self.custom_shape_states,
            out_vertices,
            out_draw_calls,
        );"""), blk("""            &mut self.custom_shape_states,
            out_vertices,
            out_draw_calls,
            sources,
        );"""))
# waves call
c = c.replace(blk("""            &mut self.custom_wave_t_vars,
            out_vertices,
            out_draw_calls,
        );"""), blk("""            &mut self.custom_wave_t_vars,
            out_vertices,
            out_draw_calls,
            sources,
        );"""))
# builtin call
c = c.replace(blk("""            aspectx,
            aspecty,
            out_vertices,
            out_draw_calls,
        );

        // 4. Evaluate motion vectors"""), blk("""            aspectx,
            aspecty,
            out_vertices,
            out_draw_calls,
            sources,
        );

        // 4. Evaluate motion vectors"""))
# mv call + wrapper
old_mv = blk("""            &self.context,
            aspectx,
            aspecty,
            out_vertices,
            out_draw_calls,
        );
    }""")
new_mv = blk("""            &self.context,
            aspectx,
            aspecty,
            out_vertices,
            out_draw_calls,
            sources,
        );
    }

    /// Back-compat wrapper without source tracking.
    pub fn evaluate_custom_geometry(
        &mut self,
        features: &crate::EngineAudio,
        out_vertices: &mut Vec<GeometryVertex>,
        out_draw_calls: &mut Vec<DynamicDrawCall>,
    ) {
        let mut sources = Vec::new();
        self.evaluate_custom_geometry_with_sources(
            features,
            out_vertices,
            out_draw_calls,
            &mut sources,
        );
    }""")
if old_mv in c:
    c = c.replace(old_mv, new_mv, 1)
else:
    print('MV MISS')
    sys.exit(1)
open(p, 'w', newline='').write(c)
print('engine threaded')
