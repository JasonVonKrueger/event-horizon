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
// Warp: light torn into long radial streaks around a dark, ragged throat. The pattern lives on a cylinder around the
// direction of travel, so it keeps its place when the pilot looks around and from the outside cameras.
vec3 warpTunnel(vec2 frag, inout vec3 c) {
  vec3 d = viewRay(frag), a = WARP_DIR; float ct = dot(d, a); vec3 s = d - a * ct; float st = length(s); s /= max(st, 1e-5);
  vec3 u = normalize(cross(a, abs(a.z) < 0.9 ? vec3(0.0, 0.0, 1.0) : vec3(1.0, 0.0, 0.0))), v = cross(a, u); vec2 e = vec2(dot(s, u), dot(s, v));
  float th = atan(st, ct), z = log(max(th, 0.01)); float f = smoothstep(0.30, 0.95, WARP_FIELD), t = TIME;
  // Streaks: very fine around the axis, long along it, in three depths that rush past at different speeds.
  float n = 0.0; vec3 tint = vec3(0.0);
  for (int i = 0; i < 3; i++) {
    float k = float(i), fr_ = 5.0 * pw(2.3, k), sp = 1.5 + 0.9 * k;
    float w = noise3(vec3(e * fr_, z * (1.5 + 0.5 * k) - t * sp + 11.0 * k)) + 0.55 * noise3(vec3(e * fr_ * 3.7, z * 2.1 - t * sp * 1.3 + 5.0 * k)) + 0.35 * noise3(vec3(e * fr_ * 11.0, z * 2.6 - t * sp * 1.6));
    n += pw(sat(0.40 + 0.95 * w), 3.2) * (1.25 - 0.28 * k);
  }
  // Muted colour in broad patches: lavender grey, teal, moss green, plum and a little amber.
  float h1 = noise3(vec3(e * 1.9, z * 0.8 - t * 0.55)), h2 = noise3(vec3(e * 2.6 + 7.0, z * 0.9 - t * 0.7)), h3 = noise3(vec3(e * 9.0 + 3.0, z * 1.1 - t * 0.9));
  tint = vec3(0.62, 0.64, 0.80); tint = mix(tint, vec3(0.16, 0.50, 0.62), smoothstep(0.02, 0.42, h1 + 0.3 * h3)); tint = mix(tint, vec3(0.24, 0.50, 0.26), smoothstep(0.10, 0.48, h2 + 0.4 * h3));
  tint = mix(tint, vec3(0.52, 0.24, 0.58), smoothstep(0.04, 0.45, -h1 + 0.3 * h3)); tint = mix(tint, vec3(0.78, 0.52, 0.26), smoothstep(0.16, 0.50, -h2 - 0.4 * h3) * 0.8);
  // The throat: a dark hole with torn edges, brightest just outside.
  float jag = 0.070 * noise3(vec3(e * 3.0, t * 0.6)) + 0.085 * noise3(vec3(e * 14.0, t * 1.3)) + 0.060 * noise3(vec3(e * 40.0, t * 2.2));
  float r = th + jag; float open = smoothstep(0.135, 0.29, r); float body = mix(1.0, 0.34, smoothstep(0.30, 1.35, th)) * (1.0 - 0.75 * smoothstep(1.6, 2.8, th));
  float cloud = 0.30 + 1.15 * sat(0.45 + 1.5 * noise3(vec3(e * 1.4 + 2.0, z * 1.2 - t * 0.8)));
  vec3 glow = mix(tint, vec3(0.80, 0.84, 0.95), 0.55 * smoothstep(0.55, 0.20, r)) * (0.09 + 0.80 * n) * cloud * body * open;
  c *= 1.0 - f * 0.55 * smoothstep(0.06, 0.20, r);          // stars give way to the streaks, but the destination stays in the throat
  return glow * f;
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
    vec3 g = warpTunnel(suv * RES, c); c += g / max(EXPOSURE, 0.2) * 0.62;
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
