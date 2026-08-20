/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "noise" ],
	"DESCRIPTION": "090: value-noise fbm pattern in the style of the 70tiesMaelstrom preset",
	"ISFVSN": "2.0"
}*/

float hash( float n ) {
	return fract(sin(n) * 43758.5453);
}

float noise( in vec3 x ) {
	vec3 p = floor(x);
	vec3 f = fract(x);
	f = f * f * (3.0 - 2.0 * f);
	float n = p.x + p.y * 57.0 + 113.0 * p.z;
	float res = mix(mix(mix(hash(n + 0.0), hash(n + 1.0), f.x),
	                    mix(hash(n + 57.0), hash(n + 58.0), f.x), f.y),
	                mix(mix(hash(n + 113.0), hash(n + 114.0), f.x),
	                    mix(hash(n + 170.0), hash(n + 171.0), f.x), f.y), f.z);
	return res;
}

float fbm( vec3 p ) {
	float f = 0.0;
	f += 0.5000 * noise(p);
	p *= 2.02;
	f += 0.2500 * noise(p);
	p *= 2.03;
	f += 0.1250 * noise(p);
	return f;
}

vec2 sfbm2( vec3 p ) {
	return 2.0 * vec2(fbm(p), fbm(p - 327.67)) - 1.0;
}

void main() {
	float t = TIME * 0.25;
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	vec2 duv = vec2(0.8, 0.5) * sfbm2(vec3(1.2 * uv, 3.0 * t + TIME));
	float d = length(uv + duv) - 1.2;
	float a = smoothstep(0.1, 0.09, abs(d));
	gl_FragColor = vec4(d, a, fract(TIME), 1.0);
}