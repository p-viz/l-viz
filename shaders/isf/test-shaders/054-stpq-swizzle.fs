/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "swizzle", "builtins" ],
	"DESCRIPTION": "054: GLSL stpq texture swizzles + vec4 iMouse access",
	"ISFVSN": "2.0"
}*/

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	vec2 a = uv.st;                 // -> .xy
	float y = uv.t;                 // -> .y
	float q = uv.s;                 // -> .x
	float mz = iMouse.z;            // vec4 access (out-of-bounds if truncated)
	vec2 mxy = iMouse.xy;
	gl_FragColor = vec4(a, y - q + mz * 0.001, 1.0) + vec4(0.0, 0.0, 0.0, mxy.x * 0.001);
}
