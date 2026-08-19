/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "functions" ],
	"DESCRIPTION": "020: multiple helper functions, forward references",
	"ISFVSN": "2.0"
}*/

float hash( float n ) {
	return fract(sin(n) * 43758.5453);
}

float lerp2(float a, float b, float t) {
	return mix(a, b, t);
}

float snd(float x) {
	return hash(lerp2(x, x * 2.0, 0.3));
}

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	float c = mix(hash(uv.x + TIME), snd(uv.y), 0.5);
	gl_FragColor = vec4(c, 0.2, 1.0 - c, 1.0);
}