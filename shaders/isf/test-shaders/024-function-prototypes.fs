/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "functions", "forward-declaration" ],
	"DESCRIPTION": "024: GLSL function prototypes (forward declarations) at top level",
	"ISFVSN": "2.0"
}*/

float wave(float x, float t);
float wave(float x, float t) { return sin(x * 3.0 + t) * 0.5; }

vec2 swing(vec2 p, float s);
vec2 swing(vec2 p, float s);
vec2 swing(vec2 p, float s) {
	p.x = wave(p.x, s);
	return p;
}

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	vec2 q = swing(uv, TIME);
	float r = wave(uv.x, TIME);
	gl_FragColor = vec4(r, q.x, q.y, 1.0);
}
