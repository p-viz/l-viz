/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "inputs" ],
	"DESCRIPTION": "013: point2D input uniform driven as a cursor",
	"INPUTS": [
		{
			"NAME": "cursor",
			"TYPE": "point2D",
			"DEFAULT": [0.5, 0.5]
		}
	],
	"ISFVSN": "2.0"
}*/

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	float d = distance(uv, cursor);
	gl_FragColor = vec4(d, d * d, 1.0 - d, 1.0);
}