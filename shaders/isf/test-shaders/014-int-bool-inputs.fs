/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "inputs", "control-flow" ],
	"DESCRIPTION": "014: integer and bool inputs in control flow",
	"INPUTS": [
		{
			"NAME": "mode",
			"TYPE": "integer",
			"DEFAULT": 1,
			"MIN": 0,
			"MAX": 3
		},
		{
			"NAME": "invert",
			"TYPE": "bool",
			"DEFAULT": false
		}
	],
	"ISFVSN": "2.0"
}*/

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	float c = uv.x;
	if (mode == 1) {
		c = uv.y;
	} else if (mode == 2) {
		c = distance(uv, vec2(0.5));
	} else {
		c = fract(uv.x * 8.0);
	}
	if (invert) {
		c = 1.0 - c;
	}
	gl_FragColor = vec4(c, c, c, 1.0);
}