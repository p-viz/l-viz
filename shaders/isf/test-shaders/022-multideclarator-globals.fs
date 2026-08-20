/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "globals" ],
	"DESCRIPTION": "022: multiple declarators on a global declaration line",
	"ISFVSN": "2.0"
}*/

float gain = 0.5, offset = 0.25;
mat2 rot;
vec3 base = vec3(0.1, 0.2, 0.3), tint = vec3(0.0);

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	rot = mat2(cos(TIME), -sin(TIME), sin(TIME), cos(TIME));
	vec2 p = rot * (uv - 0.5);
	float c = gain * p.x + offset;
	gl_FragColor = vec4(base + tint + vec3(c), 1.0);
}