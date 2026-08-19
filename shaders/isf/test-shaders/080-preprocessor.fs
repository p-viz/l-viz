/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "preprocessor" ],
	"DESCRIPTION": "080: #version, #define, #if/#else/#endif resolution",
	"ISFVSN": "2.0"
}*/

#version 440 core

#define PI 3.141592653589793
#define TAU 6.283185307179586
#define FBM 3

#if FBM >= 3
#define LAYERS 3.0
#else
#define LAYERS 1.0
#endif

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	float c = 0.5 + 0.5 * sin(TAU * uv.x * LAYERS + TIME);
	gl_FragColor = vec4(c, c * uv.y, fract(TIME), 1.0);
}