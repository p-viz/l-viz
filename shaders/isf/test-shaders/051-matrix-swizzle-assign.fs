/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "swizzle", "matrix" ],
	"DESCRIPTION": "051: multi-component swizzle assignment with matrix / vec RHS",
	"ISFVSN": "2.0"
}*/

mat2 rot(float a) {
	return mat2(cos(a), -sin(a), sin(a), cos(a));
}

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	vec3 p = vec3(uv, 1.0);
	p.zy *= rot(TIME * 0.5);
	p.xy += vec2(0.1);
	vec4 col = vec4(0.0);
	col.rgb = mix(col.rgb, p.zyy * 0.5 + vec3(0.1), vec3(0.5));
	gl_FragColor = vec4(col.rgb + vec3(p.x), 1.0);
}