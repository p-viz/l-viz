/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "entry", "scope" ],
	"DESCRIPTION": "032: fragment builtins in helper functions + local fragColor declaration",
	"ISFVSN": "2.0"
}*/

vec4 localColor(float v) {
	vec4 fragColor;
	fragColor.r = fract(v);
	fragColor.g = fract(v * 2.0);
	fragColor.b = 1.0 - fragColor.r;
	fragColor.a = 1.0;
	return fragColor;
}

float sweep() {
	return 0.5 + 0.5 * sin(gl_FragCoord.x / RENDERSIZE.x * 6.28318 + TIME);
}

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	vec4 c = localColor(uv.y);
	gl_FragColor = c * sweep() + vec4(0.0, 0.0, 0.0, 1.0);
}