/*{
	"CREDIT": "l-viz ISF regression suite",
	"CATEGORIES": [ "structs", "types" ],
	"DESCRIPTION": "025: user-defined structs, constructors, member access, and helper returns",
	"ISFVSN": "2.0"
}*/

struct Vertex {
	vec3 pos;
	vec2 uv;
	float occ;
};

struct Triangle {
	Vertex a;
	Vertex b;
	vec3 normal;
};

Triangle makeTri(vec2 p) {
	Vertex v1 = Vertex(vec3(p, 0.0), p, 1.0);
	Vertex v2 = Vertex(vec3(p + 0.1, 0.5), p + 0.1, 0.8);
	return Triangle(v1, v2, vec3(0.0, 0.0, 1.0));
}

void main() {
	vec2 uv = gl_FragCoord.xy / RENDERSIZE;
	Triangle tri = makeTri(uv);
	tri.a.pos.x += 0.05;
	vec3 col = tri.a.pos + tri.b.pos * tri.a.occ + tri.normal * 0.1;
	gl_FragColor = vec4(col, 1.0);
}