// Final composite: warp lensing, bloom, ghosts, exposure, AgX, dither.
#define SUN_UV fr.d[13].xy
#define FLARE fr.d[13].z
#define BLOOM fr.d[13].w
#define FLARE_C fr.d[14].xyz
#define FADE fr.d[14].w
#define WARP_UV fr.d[15].xy
#define SHAKE_UV fr.d[15].zw

vec3 agx(vec3 v) {                 // AgX base transform, polynomial sigmoid fit
  const mat3 inM = mat3(0.842479062253094, 0.0423282422610123, 0.0423756549057051, 0.0784335999999992, 0.878468636469772, 0.0784336, 0.0792237451477643, 0.0791661274605434, 0.879142973793104);
  const mat3 outM = mat3(1.19687900512017, -0.0528968517574562, -0.0529716355144438, -0.0980208811401368, 1.15190312990417, -0.0980434501171241, -0.0990297440797205, -0.0989611768448433, 1.15107367264116);
  v = inM * max(v, vec3(0.0)); v = clamp(log2(max(v, vec3(1e-10))), -12.47393, 4.026069); v = (v + 12.47393) / 16.5;
  vec3 x2 = v * v, x4 = x2 * x2;
  v = 15.5 * x4 * x2 - 40.14 * x4 * v + 31.96 * x4 - 6.868 * x2 * v + 0.4298 * x2 + 0.1191 * v - 0.00232;
  // Look: slightly deeper contrast and saturation than base AgX, for true deep-space blacks.
 v = pw(max(v, vec3(0.0)), vec3(1.36)); v = mix(vec3(dot(v, vec3(0.2126, 0.7152, 0.0722))), v, 1.24);
  return clamp(outM * v, 0.0, 1.0);
}
vec3 scene(vec2 uv) { return textureLod(sceneTex, uv, 0.0).rgb; }
void main() {
  vec2 uv = gl_FragCoord.xy / RES; vec2 suv = uv + SHAKE_UV; float asp = RES.x / RES.y;
  vec3 c;
  if (WARP_FIELD > 0.002) {        // bubble wall: a lensing shell centred on the direction of travel
    vec2 v = (suv - WARP_UV) * vec2(asp, 1.0); float r = length(v) + 1e-5; vec2 e = v / r / vec2(asp, 1.0);
    float shell = 0.62 + 0.03 * sin(TIME * 0.9); float x = (r - shell) / 0.16; float bend = WARP_FIELD * 0.030 * exp(-x * x) * -x * 1.6 + WARP_FIELD * 0.016 * r;
    float ca = WARP_FIELD * 0.0032 * (r * r + 0.7 * exp(-x * x));
    c = vec3(scene(suv - e * (bend - ca)).r, scene(suv - e * bend).g, scene(suv - e * (bend + ca)).b);
    c += vec3(0.10, 0.17, 0.26) * WARP_FIELD * WARP_FIELD * 0.030 * exp(-x * x * 0.8) * (0.7 + 0.5 * noise3(vec3(e * 3.0, TIME * 0.7)));
  } else c = scene(suv);
  vec4 m = textureLod(meshTex, suv, 0.0);      // ship layer is not bent: it rides inside the bubble
  c = c * (1.0 - m.a) + m.rgb;
  vec3 bl = textureLod(bloomTex, uv, 0.0).rgb; c = mix(c, bl, BLOOM);
  if (FLARE > 0.001) {
    vec2 ax = vec2(0.5) - SUN_UV; vec3 g = vec3(0.0);
    for (int i = 0; i < 5; i++) { float k = 0.55 + 0.42 * float(i); vec2 p = SUN_UV + ax * k * 1.25; float R = 0.012 + 0.017 * float((i * 3) % 4); float d = length((uv - p) * vec2(asp, 1.0));
      g += smoothstep(R, R * 0.72, d) * (0.45 + 0.55 * smoothstep(R * 0.6, R, d)) * mix(vec3(0.5, 0.7, 1.0), vec3(1.0, 0.72, 0.45), hash21(vec2(float(i), 2.0))) * 0.010; }
    vec2 q = (uv - SUN_UV) * vec2(asp, 1.0); g += vec3(0.5, 0.65, 1.0) * exp(-abs(q.y) * 340.0) * exp(-abs(q.x) * 3.4) * 0.05;
    c += g * FLARE * FLARE_C;
  }
  vec2 vg = uv - 0.5; c *= 1.0 - 0.22 * dot(vg, vg) * 2.0;
  c = c * EXPOSURE + vec3(0.70, 0.84, 1.0) * WARP_FLASH * WARP_FLASH * 0.9;
  c = agx(c) * FADE; float n = hash21(gl_FragCoord.xy + fract(TIME) * 61.0) - 0.5; c += n / 255.0;
#ifdef LINEAR_OUT
  c = pw(max(c, vec3(0.0)), vec3(2.2));
#endif
  fragColor = vec4(c, 1.0);
}
