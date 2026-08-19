/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "image" ],
	"DESCRIPTION": "070: input image sampling via IMG_THIS_PIXEL and IMG_NORM_PIXEL",
	"INPUTS": [
		{
			"NAME": "inputImage",
			"TYPE": "image"
		}
	],
	"ISFVSN": "2.0"
}*/

void main() {
	vec4 here = IMG_THIS_PIXEL(inputImage);
	vec4 norm = IMG_NORM_PIXEL(inputImage, vec2(0.5, 0.25));
	gl_FragColor = mix(here, norm, 0.5);
}