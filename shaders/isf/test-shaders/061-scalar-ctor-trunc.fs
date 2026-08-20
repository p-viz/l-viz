/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "types", "constructors" ],
	"DESCRIPTION": "061: scalar truncation constructor float(vec3)",
	"ISFVSN": "2.0"
}*/

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	vec3 v = vec3(uv.x, uv.y, 0.75);
	float x = float(v);
	float y = float(v.yz);
	gl_FragColor = vec4(x, y, v.z, 1.0);
}