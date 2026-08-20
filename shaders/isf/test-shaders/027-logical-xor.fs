/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "operators", "logical" ],
	"DESCRIPTION": "027: GLSL logical XOR operator (^^)",
	"ISFVSN": "2.0"
}*/

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	float a = (uv.x > 0.5) ^^ (uv.y > 0.5) ? 1.0 : 0.0;
	float b = (sin(uv.x * 10.0) > 0.0) ^^ (cos(uv.y * 10.0) > 0.0) ? 0.8 : 0.2;
	gl_FragColor = vec4(a, b, (a != 0.0) ^^ (b > 0.5) ? 1.0 : 0.0, 1.0);
}