/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "matrix" ],
	"DESCRIPTION": "050: mat2 rotation, index + swizzle access on matrices",
	"ISFVSN": "2.0"
}*/

mat2 rotate(float a) {
	return mat2(cos(a), -sin(a), sin(a), cos(a));
}

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE - 0.5;
	uv *= rotate(TIME * 0.5);
	float r = length(uv);
	mat3 rotm = mat3(uv.x, 0.0, uv.y);
	float c = rotm[0].x + rotm[2].z;
	gl_FragColor = vec4(r, c, 1.0 - r, 1.0);
}