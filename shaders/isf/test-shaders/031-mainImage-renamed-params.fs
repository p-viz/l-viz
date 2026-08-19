/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "entry" ],
	"DESCRIPTION": "031: mainImage entry with renamed (non-ShaderToy) parameter names",
	"ISFVSN": "2.0"
}*/

void mainImage( out vec4 outCol, in vec2 uv0 ) {
	vec2 uv = uv0;
	float c = 0.5 + 0.5 * sin(uv.x * 8.0 + TIME);
	outCol = vec4(c, 0.5, uv.y, 1.0);
}