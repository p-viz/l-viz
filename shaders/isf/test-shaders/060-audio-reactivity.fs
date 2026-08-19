/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "audio" ],
	"DESCRIPTION": "060: bass/mid/treble spectral reaction",
	"INPUTS": [],
	"ISFVSN": "2.0"
}*/

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	float ring = smoothstep(0.02, 0.0, abs(length(uv - 0.5) - u_bass));
	float y = uv.y * u_mid + uv.x * u_treble;
	gl_FragColor = vec4(ring + y, ring, y, 1.0);
}