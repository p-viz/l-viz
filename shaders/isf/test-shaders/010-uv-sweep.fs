/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "coordinates" ],
	"DESCRIPTION": "010: fragcoord normalized sweep across the frame",
	"INPUTS": [],
	"ISFVSN": "2.0"
}*/

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	gl_FragColor = vec4(uv, 0.0, 1.0);
}