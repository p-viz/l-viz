/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "globals", "const" ],
	"DESCRIPTION": "021: top-level const matrix + derived globals",
	"ISFVSN": "2.0"
}*/

const mat3 m = mat3(0.00, 0.80, 0.60, -0.80, 0.36, -0.48, -0.60, -0.48, 0.64);

vec3 glob = vec3(1.0, 2.0, 3.0);

float noise( vec3 x ) {
	vec3 p = floor(x);
	vec3 f = fract(x);
	f = f * f * (3.0 - 2.0 * f);
	float n = p.x + p.y * 57.0 + 113.0 * p.z;
	return fract(sin(n) * 43758.5453);
}

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	vec3 q = m * vec3(uv, TIME);
	float n = noise(vec3(uv * glob.xy, 0.0));
	gl_FragColor = vec4(n, q.y, q.z, 1.0);
}