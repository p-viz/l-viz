/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "control-flow", "calls" ],
	"DESCRIPTION": "033: void-returning functions called as bare statements",
	"ISFVSN": "2.0"
}*/

void bias(inout vec3 c, float k) {
	c = c * k + 0.1;
}

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	vec3 col = vec3(uv, 0.0);
	bias(col, 1.2 - uv.x);          // statement-level call to a void fn
	gl_FragColor = vec4(col, 1.0);
}
