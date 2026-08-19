/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "preprocessor" ],
	"DESCRIPTION": "081: function-like + complex object-like #define macros",
	"ISFVSN": "2.0"
}*/

#define TAU 6.283185307179586
#define T  ((TIME + 100.0) * 0.1)
#define AMP (TIME * 0.25)
#define COLOR1 vec4(0.10, 0.20, 0.90, 1.0)
#define ROT(a) mat2(cos(a), -sin(a), sin(a), cos(a))
#define REP(p, s) (fract(p / s + 0.5) - 0.5) * s
#define SMOOTH(a, b, t) smoothstep(a, b, t)
#define OSC(t) sin(TAU * (t) + TIME) * AMP

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	vec2 p = REP(uv * ROT(T) / 2.0, 0.25);
	float c = SMOOTH(0.2, 0.5, p.x) + OSC(uv.x) + fract(p.y + T) * 0.5;
	gl_FragColor = vec4(c, COLOR1.g + SMOOTH(0.0, 0.4, uv.y), c * 0.5, 1.0);
}