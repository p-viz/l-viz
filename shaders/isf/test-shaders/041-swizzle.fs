/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "swizzle" ],
	"DESCRIPTION": "041: swizzle member access and compound swizzle assignment",
	"ISFVSN": "2.0"
}*/

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	vec4 col = vec4(uv, 0.0, 1.0);
	vec2 xy = col.rg;
	col.zy = xy;
	vec3 v3 = uv.yxx + col.bbb;
	gl_FragColor = vec4(col.x, v3.y, v3.z, col.w);
}