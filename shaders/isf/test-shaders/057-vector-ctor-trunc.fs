/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "constructors", "coercion" ],
	"DESCRIPTION": "057: vector constructors with over-long/under-filled component lists",
	"ISFVSN": "2.0"
}*/

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	vec4 q = vec4(uv, 2.0, 3.0);
	// Over-construction: GLSL keeps the leading components.
	vec3 a = vec3(uv.x, uv.y, uv + 2.0);      // s, s, vec2 -> 3 of 4 comps
	vec3 b = vec3(q);                          // vec4 -> .rgb
	// Under-filled: pad with zeros.
	vec3 c = vec3(uv.x, uv.y);                 // 2 comps -> pad z = 0.0
	// float(...) cast stays f32 (must not become vec4).
	float f = float(int(uv.x * 10.0) + 1);
	gl_FragColor = vec4(a + b * 0.0 + c * 0.0, f);
	// keep `q` used
	gl_FragColor += q * 0.0;
}
