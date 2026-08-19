/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "image" ],
	"DESCRIPTION": "071: raw texture() sampling of an input image",
	"INPUTS": [
		{
			"NAME": "inputImage",
			"TYPE": "image"
		}
	],
	"ISFVSN": "2.0"
}*/

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	vec4 col = texture(inputImage, uv);
	gl_FragColor = vec4(col.rgb * (1.0 - 0.3 * length(uv - 0.5)), 1.0);
}