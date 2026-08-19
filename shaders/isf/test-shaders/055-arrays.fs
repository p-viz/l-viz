/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "arrays" ],
	"DESCRIPTION": "055: fixed-size local + global arrays, const-ident sizes, element access",
	"ISFVSN": "2.0"
}*/

vec3 palette[4];

void main() {
	const int n = 4;
	vec3 tmp[n];
	tmp[0] = vec3(0.05, 0.05, 1.0);
	tmp[1] = vec3(0.05, 1.0, 1.0);
	tmp[2] = vec3(0.5, 1.0, 0.25);
	tmp[3] = vec3(1.0, 0.75, 0.25);

	palette[0] = tmp[0];
	palette[1] = tmp[1];
	palette[2] = tmp[2];
	palette[3] = tmp[3];

	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	float i = floor(uv.x * 4.0);
	vec3 c = palette[i - 3.0 * floor(i / 4.0)];
	gl_FragColor = vec4(c + tmp[3], 1.0);
}
