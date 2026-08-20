/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "control-flow", "comma" ],
	"DESCRIPTION": "058: comma-operator statement sequences + any/all vector reduction",
	"ISFVSN": "2.0"
}*/

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	float a = 1.0, b = 2.0, c = 3.0;
	// Comma-sequence statement: three assignments on one line.
	a += uv.x, b = a * 2.0, c = b + 1.0;

	// any/all over a broad st:v9 comparison vector.
	vec2 v = vec2(uv.y, 0.7);
	float ho = any(v > 0.5) ? 1.0 : 0.0;
	float al = all(v < 1.0) ? 2.0 : 0.0;

	gl_FragColor = vec4(a, b, c, ho + al + v.x);
}