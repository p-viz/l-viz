/*{
  "DESCRIPTION": "black hole sun",
  "CREDIT": "Andrea Bovo <https://linktr.ee/spleenooname>",
  "CATEGORIES": ["Distortion Effect", "Warp", "Black White"],
  "INPUTS": [
    {"NAME": "brightness",     "TYPE": "float", "DEFAULT": 4.0,  "MIN": 0.0, "MAX": 5.0},
    {"NAME": "ray_brightness", "TYPE": "float", "DEFAULT": 2.5,  "MIN": 0.0, "MAX": 10.0},
    {"NAME": "spot_brightness","TYPE": "float", "DEFAULT": 15.0, "MIN": -15.0, "MAX": 15.0},
    {"NAME": "ray_density",    "TYPE": "float", "DEFAULT": 12.0, "MIN": 0.0, "MAX": 100.0},
    {"NAME": "curvature",      "TYPE": "float", "DEFAULT": 300.0,"MIN": 1.0, "MAX": 1080.0},
    {"NAME": "angle",          "TYPE": "float", "DEFAULT": 0.5,  "MIN": 0.0, "MAX": 2.0},
    {"NAME": "freq",           "TYPE": "float", "DEFAULT": 5.0,  "MIN": 1.0, "MAX": 10.0},
    {"NAME": "warp",           "TYPE": "bool",  "DEFAULT": true}
  ]
}*/

#define time TIME
#define R   RENDERSIZE

// Gradient noise by iq
vec2 hash(vec2 x) {
    const vec2 k = vec2(0.3183099, 0.3678794);
    x = x * k + k.yx;
    return -1.0 + 2.0 * fract(64.0 * k * fract(x.x * x.y * (x.x + x.y)));
}

float noise(in vec2 p) {
    vec2 i = floor(p);
    vec2 f = fract(p);
    vec2 u = f * f * (3.0 - 2.0 * f);

    return mix(mix(dot(hash(i + vec2(0.0, 0.0)), f),
                   dot(hash(i + vec2(1.0, 0.0)), f - vec2(1.0, 0.0)), u.x),
               mix(dot(hash(i + vec2(0.0, 1.0)), f - vec2(0.0, 1.0)),
                   dot(hash(i + vec2(1.0, 1.0)), f - vec2(1.0, 1.0)), u.x), u.y);
}

mat2 rot2d(float a) {
    float s = sin(a);
    float c = cos(a);
    return mat2(c, -s, s, c);
}

#define OCTAVES 6

float fbm(vec2 p, float freq) {
    float rz = 0.0;
    float z  = 1.0;
    p *= 0.25;
    
    mat2 mrot = rot2d(angle);

    for (int i = 1; i < OCTAVES; i++) {
        rz += (sin(noise(p) * freq) * 0.5 + 0.5) / z;
        z  *= 1.75;
        p  *= 2.0;
        p  *= mrot;
    }
    return rz;
}

void main() {
    float t = time * 0.025;

    // Normalized centered coordinates
    vec2 uv = (2.0 * gl_FragCoord.xy - R) / min(R.x, R.y);
    uv *= curvature * 0.05;

    float r = length(uv);

    vec2 dir = normalize(uv);
    float x = dot(dir, vec2(0.5, 0.0)) + t;
    float y = dot(dir, vec2(0.0, 0.5)) + t;

    if (warp) {
        float d = ray_density * 0.5;
        x = fbm(vec2(y * d, r + x * d), freq);
        y = fbm(vec2(r + y * d, x * d), freq);
    }

    float val = fbm(vec2(r + y * ray_density, r + x * ray_density - y), freq);

    val = smoothstep(0.0, ray_brightness, val);

    vec3 col = 1.0 - vec3(val);                    // inverted
    col = clamp(col, 0.0, 1.0);

    // Central spot
    float spot = spot_brightness - 2000.0 * r / (curvature * brightness);
    col = mix(col, vec3(1.0), spot);

    // Gamma-like correction
    gl_FragColor = vec4(sqrt(col), 1.0);
}