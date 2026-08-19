/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "intrinsics", "constructors" ],
	"DESCRIPTION": "052: scalar dot, vec3(vec4) constructor, refract scalar eta, vector equal",
	"ISFVSN": "2.0"
}*/

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	vec4 v4 = vec4(uv, 0.5, 1.0);
	vec3 v3 = vec3(v4);
	float d = dot(uv.x, uv.x);
	vec3 ref = refract(vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0), 0.8);
	vec3 eq = vec3(equal(v3, vec3(0.5)));
	float c = 0.5 + 0.5 * sin(d + v3.x + uv.y);
	gl_FragColor = vec4(c, v3.y + eq.x, ref.x, 1.0);
}