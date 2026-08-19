/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "matrices", "arithmetic" ],
	"DESCRIPTION": "053: matrix/scalar ops and mat-vector multiply shape",
	"ISFVSN": "2.0"
}*/

mat2 rot(float a) { float c = cos(a), s = sin(a); return mat2(c, s, -s, c); }

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	mat2 m = rot(TIME);
	vec2 v = m * uv;            // mat * vec -> vec2
	vec2 w = uv * m;            // vec * mat -> vec2
	mat2 d = m / 2.0;           // mat / scalar
	mat2 s = 2.0 * m;           // scalar * mat
	v = (d * vec2(1.0, 0.0)) + w;
	gl_FragColor = vec4(v, s[0][0] - d[1][0] * 0.5, 1.0);
}
