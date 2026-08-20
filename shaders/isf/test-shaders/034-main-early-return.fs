/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "control-flow", "entry-point" ],
	"DESCRIPTION": "034: bare return; inside void main() entry point",
	"ISFVSN": "2.0"
}*/

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	gl_FragColor = vec4(uv.x, uv.y, 0.5, 1.0);
	if (uv.x < 0.2) {
		return;
	}
	gl_FragColor.rgb += vec3(0.2);
	if (uv.y > 0.8) {
		gl_FragColor = vec4(1.0, 0.0, 0.0, 1.0);
		return;
	}
	gl_FragColor.b += 0.3;
}