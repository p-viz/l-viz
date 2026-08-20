/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "control-flow", "comma" ],
	"DESCRIPTION": "059: comma expression side-effects in helper return + comma statement block before else",
	"ISFVSN": "2.0"
}*/

float compute(float x, inout float acc) {
	return acc += 0.5, x * 2.0;
}

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	float a = 0.0;
	float b = compute(uv.x, a);
	float c = 0.0;
	if (uv.x > 0.5)
		b += 1.0, c = 2.0;
	else
		c = 1.0;
	gl_FragColor = vec4(a, b, c, 1.0);
}