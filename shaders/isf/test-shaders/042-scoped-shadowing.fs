/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "control-flow", "scope" ],
	"DESCRIPTION": "042: same-named locals in sibling blocks redeclare (block-scoped)",
	"ISFVSN": "2.0"
}*/

void main() {
	float acc = 0.0;
	for (float i = 0.0; i < 3.0; i++) {
		float y = sin(TIME + i);
		acc += y;
	}
	if (acc > 0.0) {
		float y = cos(TIME);
		acc += y;
	} else {
		float y = 0.5;
		acc += y;
	}
	while (acc > 2.0) {
		float y = 0.25;
		acc -= y;
	}
	gl_FragColor = vec4(acc, acc, 0.0, 1.0);
}