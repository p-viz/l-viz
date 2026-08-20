/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "lexer", "operators" ],
	"DESCRIPTION": "026: whitespace-separated subtraction followed by unary negation (- -cos(x))",
	"ISFVSN": "2.0"
}*/

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	float a = 1.0 - -cos(uv.x * 6.28);
	float b = 2.0 -  -sin(uv.y * 6.28);
	gl_FragColor = vec4(a * 0.25, b * 0.25, 0.5, 1.0);
}