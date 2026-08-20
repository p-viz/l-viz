/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "shadertoy" ],
	"DESCRIPTION": "030: classic ShaderToy mainImage entry pattern",
	"ISFVSN": "2.0"
}*/

vec3 iResolution = vec3(RENDERSIZE, 1.0);
float iTime = TIME;

void mainImage( out vec4 fragColor, in vec2 fragCoord ) {
	vec2 uv = (2.0 * fragCoord - iResolution.xy) / iResolution.y;
	uv *= 0.5 + 0.5 * sin(iTime * 0.3);
	fragColor = vec4(0.5 + 0.5 * cos(uv.x * 3.0), 0.5 + 0.5 * cos(uv.y * 3.0), 0.0, 1.0);
}

void main(void) {
	mainImage(gl_FragColor, gl_FragCoord.xy);
}