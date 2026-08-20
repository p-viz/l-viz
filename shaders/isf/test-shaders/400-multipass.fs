/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "multipass" ],
	"DESCRIPTION": "400: multi-pass metadata (PASSES) with a persistent target buffer",
	"INPUTS": [
		{
			"NAME": "inputImage",
			"TYPE": "image"
		}
	],
	"PASSES": [
		{
			"TARGET": "bufferA",
			"PERSISTENT": true
		}
	],
	"ISFVSN": "2.0"
}*/

void main() {
	vec4 prev = IMG_NORM_PIXEL(inputImage, vec2(0.5));
	float spin = fract(TIME * 0.1);
	gl_FragColor = prev * 0.9 + vec4(spin, spin * 0.5, 0.0, 1.0);
}