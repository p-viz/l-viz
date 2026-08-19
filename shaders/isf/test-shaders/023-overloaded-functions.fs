/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "functions", "overload" ],
	"DESCRIPTION": "023: GLSL function overloading resolved by argument shape",
	"ISFVSN": "2.0"
}*/

float mod196(float x) { return x - floor(x / 196.0) * 196.0; }
vec3 mod196(vec3 x) { return x - floor(x / 196.0) * 196.0; }
vec4 mod196(vec4 x) { return x - floor(x / 196.0) * 196.0; }

float noise(float p) { return fract(sin(p) * 43758.5453); }
float noise(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
float noise(vec3 p) { return fract(sin(dot(p, vec3(12.9898, 78.233, 37.719))) * 43758.5453); }

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	float a = mod196(TIME * 5.0);
	vec3 b = mod196(uv.xyx * 2.0);
	vec4 c = mod196(vec4(uv, 1.0, 2.0));
	float n = noise(uv.x) + noise(uv) + noise(vec3(uv, TIME));
	gl_FragColor = vec4(a + b.x + c.x, n, uv.y, 1.0);
}