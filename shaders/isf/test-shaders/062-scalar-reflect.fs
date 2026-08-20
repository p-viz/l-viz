/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "intrinsics", "scalar" ],
	"DESCRIPTION": "062: scalar 1D reflect(float, float)",
	"ISFVSN": "2.0"
}*/

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	float i = uv.x - 0.5;
	float n = 1.0;
	float r = reflect(i, n);
	gl_FragColor = vec4(r + 0.5, uv.y, 0.0, 1.0);
}