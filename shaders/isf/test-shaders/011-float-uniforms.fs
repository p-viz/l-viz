/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "inputs" ],
	"DESCRIPTION": "011: float input uniform swept over TIME",
	"INPUTS": [
		{
			"NAME": "speed",
			"TYPE": "float",
			"DEFAULT": 2.0,
			"MIN": 0.1,
			"MAX": 10.0
		},
		{
			"NAME": "intensity",
			"TYPE": "float",
			"DEFAULT": 1.0
		}
	],
	"ISFVSN": "2.0"
}*/

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	float c = 0.5 + 0.5 * sin(TIME * speed + uv.x * 40.0);
	gl_FragColor = vec4(c * intensity, c, 1.0 - c, 1.0);
}