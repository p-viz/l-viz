/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "inputs" ],
	"DESCRIPTION": "012: color (vec4) input uniform",
	"INPUTS": [
		{
			"NAME": "tint",
			"TYPE": "color",
			"DEFAULT": [1.0, 0.4, 0.1, 1.0]
		}
	],
	"ISFVSN": "2.0"
}*/

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	gl_FragColor = vec4(tint.rgb * (0.5 + 0.5 * sin(uv.x * 60.0 + TIME)), 1.0);
}