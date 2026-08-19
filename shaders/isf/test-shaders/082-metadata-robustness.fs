// leading line comment before the metadata header
// attribution / adapted-from notes
/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "metadata" ],
	"DESCRIPTION": "082: numeric ISFVSN, leading comments, body uniform, PASSINDEX",
	"INPUTS": [
		{
			"NAME": "spin",
			"TYPE": "float",
			"MIN": 0.0,
			"MAX": 1.0,
			"DEFAULT": 0.25
		}
	],
	"ISFVSN": 2.0
}*/

uniform vec2 mouse;

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	float p = (PASSINDEX == 0) ? spin : 0.5;
	vec2 m = mouse.xy * 0.01;
	gl_FragColor = vec4(p, m.x, uv.y, 1.0);
}