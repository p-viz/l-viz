/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "loops" ],
	"DESCRIPTION": "040: for/while loop accumulation over orbit",
	"ISFVSN": "2.0"
}*/

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE - 0.5;
	float acc = 0.0;
	for (int i = 0; i < 8; i++) {
		float fi = float(i);
		acc += sin(uv.x * fi * 10.0 + TIME * fi) * 0.125;
	}
	int j = 0;
	while (j < 3) {
		acc *= 1.01;
		j++;
	}
	gl_FragColor = vec4(acc, acc * uv.y, 0.5, 1.0);
}