/*
{
  "CATEGORIES" : [
    "3D",
    "Raymarching",
    "Fractal",
    "MadMapper"
  ],
  "DESCRIPTION" : "Inside Broken Space style raymarching shader with MadMapper controllable inputs.",
  "INPUTS" : [
    {
      "NAME" : "speed",
      "TYPE" : "float",
      "DEFAULT" : 0.6,
      "MIN" : 0.0,
      "MAX" : 3.0
    },
    {
      "NAME" : "timeOffset",
      "TYPE" : "float",
      "DEFAULT" : 16.4,
      "MIN" : 0.0,
      "MAX" : 500.0
    },
    {
      "NAME" : "zoom",
      "TYPE" : "float",
      "DEFAULT" : 1.0,
      "MIN" : 0.3,
      "MAX" : 3.0
    },
    {
      "NAME" : "fov",
      "TYPE" : "float",
      "DEFAULT" : 0.8,
      "MIN" : 0.2,
      "MAX" : 2.0
    },
    {
      "NAME" : "repeatSize",
      "TYPE" : "float",
      "DEFAULT" : 80.0,
      "MIN" : 20.0,
      "MAX" : 200.0
    },
    {
      "NAME" : "fractalScale",
      "TYPE" : "float",
      "DEFAULT" : 1.0,
      "MIN" : 0.2,
      "MAX" : 3.0
    },
    {
      "NAME" : "foldAmount",
      "TYPE" : "float",
      "DEFAULT" : 1.0,
      "MIN" : 0.0,
      "MAX" : 2.5
    },
    {
      "NAME" : "rotationSpeed",
      "TYPE" : "float",
      "DEFAULT" : 1.0,
      "MIN" : 0.0,
      "MAX" : 3.0
    },
    {
      "NAME" : "cameraMotion",
      "TYPE" : "float",
      "DEFAULT" : 1.0,
      "MIN" : 0.0,
      "MAX" : 3.0
    },
    {
      "NAME" : "cameraZ",
      "TYPE" : "float",
      "DEFAULT" : -30.0,
      "MIN" : -100.0,
      "MAX" : -5.0
    },
    {
      "NAME" : "raySteps",
      "TYPE" : "float",
      "DEFAULT" : 150.0,
      "MIN" : 20.0,
      "MAX" : 220.0
    },
    {
      "NAME" : "rayStepScale",
      "TYPE" : "float",
      "DEFAULT" : 1.0,
      "MIN" : 0.3,
      "MAX" : 2.0
    },
    {
      "NAME" : "glowIntensity",
      "TYPE" : "float",
      "DEFAULT" : 1.0,
      "MIN" : 0.0,
      "MAX" : 5.0
    },
    {
      "NAME" : "density",
      "TYPE" : "float",
      "DEFAULT" : 1.0,
      "MIN" : 0.1,
      "MAX" : 4.0
    },
    {
      "NAME" : "brightness",
      "TYPE" : "float",
      "DEFAULT" : 1.0,
      "MIN" : 0.0,
      "MAX" : 4.0
    },
    {
      "NAME" : "contrast",
      "TYPE" : "float",
      "DEFAULT" : 1.2,
      "MIN" : 0.2,
      "MAX" : 4.0
    },
    {
      "NAME" : "saturation",
      "TYPE" : "float",
      "DEFAULT" : 1.2,
      "MIN" : 0.0,
      "MAX" : 3.0
    },
    {
      "NAME" : "gammaValue",
      "TYPE" : "float",
      "DEFAULT" : 1.0,
      "MIN" : 0.3,
      "MAX" : 3.0
    },
    {
      "NAME" : "vignetteAmount",
      "TYPE" : "float",
      "DEFAULT" : 1.0,
      "MIN" : 0.0,
      "MAX" : 2.0
    },
    {
      "NAME" : "colorShift",
      "TYPE" : "float",
      "DEFAULT" : 1.0,
      "MIN" : 0.0,
      "MAX" : 3.0
    },
    {
      "NAME" : "baseColorA",
      "TYPE" : "color",
      "DEFAULT" : [1.0, 0.7, 0.3, 1.0]
    },
    {
      "NAME" : "baseColorB",
      "TYPE" : "color",
      "DEFAULT" : [0.2, 1.0, 0.6, 1.0]
    },
    {
      "NAME" : "baseColorC",
      "TYPE" : "color",
      "DEFAULT" : [0.5, 0.7, 1.4, 1.0]
    }
  ]
}
*/

float gTime = 0.0;

float box(vec3 p, vec3 s) {
    p = abs(p) - s;
    return max(p.x, max(p.y, p.z));
}

mat2 rot(float a) {
    float ca = cos(a);
    float sa = sin(a);
    return mat2(ca, sa, -sa, ca);
}

vec3 rep3(vec3 p, float s) {
    s = max(s, 0.001);
    return (fract(p / s + 0.5) - 0.5) * s;
}

float rnd(float t) {
    return fract(sin(t * 784.685) * 827.542);
}

float curve(float t, float d, float p) {
    float g = t / max(d, 0.001);
    float f = fract(g);
    float sm = smoothstep(0.0, 1.0, f);
    return mix(rnd(floor(g)), rnd(floor(g) + 1.0), pow(sm, p));
}

vec3 kifs(vec3 p, float t, float t2) {
    float s = 3.0 * fractalScale;

    for (float i = 0.0; i < 5.0; ++i) {
        float localT = t + i * 3.0 + curve(t2, 0.8, 2.0) * 1.5;

        p.xy *= rot(localT * rotationSpeed);
        p.yz *= rot(localT * 1.2 * rotationSpeed);

        p = abs(p);
        p -= s * foldAmount;

        s *= 0.6;
    }

    return p;
}

float smin(float a, float b, float h) {
    float k = clamp((a - b) / h * 0.5 + 0.5, 0.0, 1.0);
    return mix(a, b, k) - k * (1.0 - k) * h;
}

float map(vec3 p) {
    p = rep3(p, repeatSize);

    float t = gTime * 0.3 + 95.0;

    vec3 p1 = kifs(p, t * 0.1, t);
    vec3 p2 = kifs(p + vec3(2.0, 0.0, 0.0), t * 0.13 + 37.241, t);
    vec3 p3 = kifs(p + vec3(0.0, 2.0, 0.0), t * 0.17 + 27.74, t);

    float d1 = box(p1, vec3(5.0, 3.0, 7.0) * fractalScale);
    float d2 = min(
        box(p2, vec3(5.0, 10.0, 2.0) * fractalScale),
        length(p2.xy) - 1.0 * fractalScale
    );
    float d3 = box(p3, vec3(5.0, 2.0, 3.0) * fractalScale);

    d1 = abs(d1 - 9.0 * fractalScale) - 12.0 * fractalScale;
    d1 = abs(d1) - 1.5 * fractalScale;

    d2 = abs(d2 - 8.0 * fractalScale) - 12.0 * fractalScale;
    d2 = abs(d2) - 2.0 * fractalScale;

    float d4 = max(abs(d1) - 0.2, abs(d2) - 0.7);
    float d5 = max(abs(d2) - 0.2, abs(d3) - 0.6);

    vec3 p4 = rep3(p2, 1.0 * fractalScale);
    float d6 = box(p4, vec3(0.4 * fractalScale));

    float h = sin(p.x * 0.1) * 0.5
            + sin(p.y * 0.3) * 0.7
            + sin(p.z * 0.7);

    float d7 = max(d4, d5) - 0.1;

    d4 = smin(d4, d6 * h * 2.0, -0.5);
    d5 = smin(d5, -d6 * h * 1.0 - 0.5, -1.5);
    d5 = min(d5, d7);

    float d = min(d4, d5);
    return d;
}

void cam(inout vec3 p) {
    float t = gTime * 0.1 * rotationSpeed
            + curve(gTime, 3.7, 10.0) * 5.0 * cameraMotion;

    float t2 = gTime * 0.17 * rotationSpeed
             + curve(gTime, 2.7, 10.0) * 3.0 * cameraMotion;

    p.xz *= rot(t);
    p.xy *= rot(t2);
}

vec3 applySaturation(vec3 c, float sat) {
    float luma = dot(c, vec3(0.299, 0.587, 0.114));
    return mix(vec3(luma), c, sat);
}

void main() {
    vec2 uv = gl_FragCoord.xy / RENDERSIZE.xy;
    uv -= 0.5;

    uv /= vec2(RENDERSIZE.y / RENDERSIZE.x, 1.0);
    uv /= zoom;

    gTime = mod(TIME * speed, 500.0) + timeOffset;

    vec3 s = vec3(
        (curve(gTime, 4.7, 10.0) - 0.5) * 20.0 * cameraMotion,
        (curve(gTime, 7.2, 10.0) - 0.5) * 10.0 * cameraMotion,
        cameraZ
    );

    vec3 r = normalize(vec3(
        -uv,
        fov + 0.7 * curve(gTime, 1.2, 10.0)
    ));

    cam(s);
    cam(r);

    vec3 p = s;

    float at = 0.0;
    float dd = 0.0;
    float alpha = 1.0;

    for (int i = 0; i < 220; ++i) {
        if (float(i) >= raySteps) break;

        float sd = map(p);
        float d = abs(sd);

        if (sd < 0.001) {
            alpha *= 0.92;
        }

        if (d < 0.001) {
            d = 0.01;
        }

        if (dd > 150.0) break;

        d *= rayStepScale;

        p += r * d;
        dd += d;

        at += (1.5 / (1.8 + d)) * 30.0 / (50.0 + dd) * density;
    }

    vec3 col = vec3(0.0);

    vec3 colorA = baseColorA.rgb;
    vec3 colorB = baseColorB.rgb;
    vec3 colorC = baseColorC.rgb;

    vec3 atmo = mix(colorA, colorB, pow(abs(r.x), 3.0));
    atmo = mix(atmo, colorC * 3.0, pow(abs(r.y), 7.0));

    col += pow(at * 0.03 * glowIntensity, 1.3) * atmo;
    col += alpha * atmo * 0.2;

    float vig = 1.2 - length(uv) * vignetteAmount;
    col *= vig;

    float t3 = gTime * 0.3 * colorShift - length(uv) * 0.2;

    col.xy *= rot(t3);
    col.xz *= rot(t3 * 0.7);
    col = abs(col);

    col += max(vec3(0.0), col.yzx - 1.0);
    col += max(vec3(0.0), col.zxy - 1.0);

    col *= brightness;

    col = (col - 0.5) * contrast + 0.5;
    col = applySaturation(col, saturation);

    col = max(col, vec3(0.0));
    col = pow(col, vec3(1.0 / max(gammaValue, 0.001)));

    gl_FragColor = vec4(col, 1.0);
}