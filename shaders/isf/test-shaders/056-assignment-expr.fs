/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "assignment", "expressions" ],
	"DESCRIPTION": "056: side-effecting assignment-expressions (chains, call args, conditions)",
	"ISFVSN": "2.0"
}*/

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;

	float d, e, c;
	float a = (d = 2.0);              // declarator init is an assignment expr
	float b = (e = a * 1.5);
	d = 0.0;
	if ((d = a * uv.x) < 1.5) {       // assignment in a condition
		d += 0.25;
	}
	vec2 v = mat2(c = cos(d), 0.1, -0.1, c) * vec2(uv.x, uv.y);  // assign in ctor arg
	float f = d = b + c;              // chained assignment

	gl_FragColor = vec4(a, b, c, v.x + f);
}
