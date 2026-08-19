/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "audio", "preprocessor" ],
	"DESCRIPTION": "300: audio + uniform + preprocessor combined, corpus-mined regression",
	"INPUTS": [
		{
			"NAME": "zoom",
			"TYPE": "float",
			"DEFAULT": 0.07
		},
		{
			"NAME": "contrast",
			"TYPE": "float",
			"DEFAULT": 0.13
		}
	],
	"ISFVSN": "2.0"
}*/

#define orbs 20.0
#define PI 3.141592

vec4 orb(vec2 uv, float s, vec2 p, vec3 color, float c) {
	return pow(vec4(s / length(uv + p) * color, 1.0), vec4(c));
}

mat2 rotate(float a) {
	return mat2(cos(a), -sin(a), sin(a), cos(a));
}

void main() {
	vec2 uv = (2.0 * gl_FragCoord.xy - RENDERSIZE) / RENDERSIZE.y;
	uv *= zoom;
	uv /= dot(uv, uv);
	uv *= rotate(u_bass * PI);
	vec4 acc = vec4(0.0);
	for (float i = 0.0; i < orbs; i++) {
		float t = i * PI / orbs * 2.0;
		vec2 position = vec2(0.9 * tan(t), 0.9 * cos(t + iTime));
		vec3 color = 0.5 + 0.5 * cos(vec3(uv, t * 0.1) + t);
		acc += orb(uv, contrast, position, 1.0 - color, 2.0);
	}
	gl_FragColor = vec4(acc.rgb, 1.0);
}