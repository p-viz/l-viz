/*
{
  "DESCRIPTION": "Particles drifting through a zero gravity field with pulsating trails.",
  "CATEGORIES": ["Psychedelic", "Particles", "ZeroGravity"],
  "ISFVSN": "2",
  "INPUTS": [
    { "NAME": "zoom", "TYPE": "float", "DEFAULT": 1.0, "MIN": 0.2, "MAX": 4.0 },
    { "NAME": "particleCount", "TYPE": "float", "DEFAULT": 40.0, "MIN": 10.0, "MAX": 100.0 },
    { "NAME": "trailLength", "TYPE": "float", "DEFAULT": 0.5, "MIN": 0.0, "MAX": 1.0 },
    { "NAME": "speed", "TYPE": "float", "DEFAULT": 1.0, "MIN": 0.1, "MAX": 5.0 },
    { "NAME": "colorCycle", "TYPE": "float", "DEFAULT": 0.6, "MIN": 0.0, "MAX": 2.0 }
  ]
}
*/

vec3 palette(float t) {
  return 0.5 + 0.5 * cos(6.28318 * (t + vec3(0.0, 0.33, 0.67)));
}

void main() {
  vec2 uv = (gl_FragCoord.xy - 0.5 * RENDERSIZE.xy) / RENDERSIZE.y;
  uv *= zoom;

  vec3 col = vec3(0.0);
  float time = TIME * speed;
  float count = floor(particleCount);

  for (int i = 0; i < 100; i++) {
    if (float(i) >= count) break;

    float fi = float(i);
    float id = fi / count;

    vec2 offset = vec2(
      sin(time * 0.3 + id * 30.0) + cos(id * 20.0 + time),
      cos(time * 0.5 + id * 40.0) + sin(id * 10.0 + time * 0.7)
    ) * 0.5;

    offset *= (0.5 + 0.5 * sin(time * 0.1 + id * 5.0));

    vec2 pos = offset;

    float d = length(uv - pos);
    float trail = exp(-d * 30.0 * (1.0 - trailLength));

    vec3 pcol = palette(id + time * colorCycle);
    col += pcol * trail;
  }

  col = pow(col, vec3(0.8)); // mild gamma correction
  gl_FragColor = vec4(col, 1.0);
}
