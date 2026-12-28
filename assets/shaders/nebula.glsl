// Volumetric nebulae. Unit sphere volume, front-to-back march through tileable 3-D noise.
#define CENTER bd.d[0].xyz
#define TYPE int(bd.d[1].w)
#define SEEDV bd.d[2].xyz
#define DENS bd.d[2].w
#define NC1 bd.d[4].xyz
#define DUST bd.d[4].w
#define NC2 bd.d[5].xyz
#define NC3 bd.d[6].xyz
#define LAMP(i) bd.d[8 + i]

vec4 nz(vec3 p) { return textureLod(noiseTex, p, 0.0); }     // four independent zero-mean fields
float fil(float n) { return 1.0 - abs(n); }
vec3 warpP(vec3 p) { return p + 0.50 * nz(p * 0.21 + SEEDV).xyz + 0.14 * nz(p.zxy * 0.63 + SEEDV.zxy).xyz; }

// Cloud density of the emission, reflection and dark types: billows with sharp outer edges and torn, wispy insides.
// w1 = fine detail weight. Also used a few times per step for the shadows that give clouds their lit rims.
float cloud(vec3 p, float detail) {
  float r = length(p); if (r > 1.0) return 0.0;
  vec3 q = warpP(p); vec4 a = nz(q * 0.52 + SEEDV.yzx), b = nz(q.zxy * 1.37 + SEEDV);
  float n = 0.60 * a.x + 0.42 * (0.42 - abs(b.x) * 1.5);
  if (detail > 0.0) { vec4 c = nz(q.yzx * 3.71 + SEEDV.zxy); n += 0.26 * (0.34 - abs(c.x) * 1.5); if (detail > 1.0) n += 0.15 * (0.30 - abs(nz(q * 9.3).x) * 1.5) + 0.09 * (0.30 - abs(nz(q.zxy * 23.0).y) * 1.5); }
  // Hollowed around the cluster by its radiation; ragged outside.
  float hole = TYPE == 0 ? smoothstep(0.42, 0.10, r + 0.55 * a.w + 0.12 * b.w) : 0.0;
  float env = smoothstep(0.34, 0.98, r + 0.70 * a.w + 0.22 * b.w);
  return max(n * 2.5 + 0.22 - 0.85 * hole - 1.35 * env, 0.0) * (1.0 - smoothstep(0.86, 1.0, r));
}
// Light from the embedded stars: 1 / r^2 dimmed by the cloud on the way.
float lampLight(vec3 p, float soft) {
  float I = 0.0;
  for (int i = 0; i < 2; i++) { vec4 l = LAMP(i); if (l.w <= 0.0) continue; vec3 v = l.xyz - p; float d2 = dot(v, v), d = sqrt(d2); v /= d;
    float s = min(d * 0.5, 0.05), t = cloud(p + v * s, 0.0) * s * 1.6 + cloud(p + v * s * 2.6, 0.0) * s * 3.0;
    I += l.w * exp(-t * soft) / (0.035 + d2); }
  return min(I * 0.030, 3.0);
}
vec3 march(vec3 p, float detail, out float dust) {
  dust = 0.0;
  if (TYPE <= 2) {
    float d = cloud(p, detail); float r2 = dot(p, p);
    if (TYPE == 0) {
      // Thin ionised gas fills the cavity; the dense cloud glows only where starlight reaches its skin.
      vec3 q = warpP(p); vec4 h = nz(q * 0.8 + SEEDV.zxy), k = nz(q.yzx * 2.6 + SEEDV);
      float web = pw(sat(fil(h.x * 1.9) * 0.55 + fil(k.x * 2.1) * 0.45), 6.0);
      float haze = (1.0 - smoothstep(0.20, 0.80, length(p) + 0.7 * h.y)) * (0.10 + 1.7 * web);
      if (d <= 0.0 && haze <= 0.0) return vec3(0.0);
      float I = lampLight(p, 11.0); float skin = d * exp(-d * 2.6);
      dust = max(d - 0.20, 0.0) * 5.5;
      vec3 e = mix(NC1, NC2 * 1.5, sat(I * 0.9)) * skin * 19.0 * I + NC1 * skin * 1.5 + vec3(1.0, 0.62, 0.30) * skin * skin * 22.0 * I * I;
      e += NC3 * haze * 0.60 * I * exp(-d * 9.0) + NC1 * haze * 0.16;
      return e;
    }
    if (d <= 0.0) return vec3(0.0);
    if (TYPE == 1) {     // dust scattering starlight; fine striations comb the cloud
      float I = lampLight(p, 9.0); float st = 0.55 + 0.9 * pw(sat(fil(nz(warpP(p) * vec3(2.6, 0.8, 1.6)).z * 2.0)), 4.0);
      dust = d * 2.6; return (NC1 * d * st * 3.6 + NC2 * d * d * 4.0 + NC3 * d * 1.6 * I) * (I * 1.7 + 0.05);
    }
    float I = lampLight(p, 12.0);
    vec3 g = vec3(0.23, -0.55, 0.80); float side = exp(-(cloud(p + g * 0.05, 0.0) * 0.30 + cloud(p + g * 0.16, 0.0) * 0.8) * 5.0);
    dust = d * 7.0; return vec3(1.0, 0.62, 0.38) * d * exp(-d * 1.5) * 9.0 * I + NC1 * d * exp(-d * 5.0) * (1.0 + 30.0 * side);   // the galaxy's light, from one side
  }
  float r = length(p); if (r > 1.0) return vec3(0.0);
  vec3 q = warpP(p); vec4 a = nz(q * 0.52 + SEEDV.yzx), b = nz(q.zxy * 1.37 + SEEDV), c = nz(q.yzx * 3.71 + SEEDV.zxy);
  if (TYPE == 3) {         // planetary: nested bipolar shells, comet-shaped knots, radial streaks
    vec3 dn = p / max(r, 1e-3); vec4 rn = nz(dn * 0.42 + SEEDV), rf = nz(dn * 1.7 + SEEDV.zxy), rg = nz(dn * 4.3 + SEEDV.yzx); float th = abs(dn.z);
    float s1 = r * (1.0 + 0.34 * (1.0 - th * th) + 0.26 * rn.x + 0.13 * rf.x + 0.05 * rg.w) + 0.11 * a.x + 0.05 * b.x + 0.02 * c.x;
    float striae = 0.18 + 1.9 * pw(sat(0.5 + rf.x + 0.5 * rn.y + 0.5 * rg.x), 2.6);
    float inner = exp(-sq((s1 - 0.43) * (s1 < 0.43 ? 11.0 : 26.0))), mid = exp(-sq((s1 - 0.53) * (s1 < 0.53 ? 24.0 : 12.0)));
    float shell2 = exp(-sq((s1 - 0.74) * 30.0)), halo = exp(-sq((s1 - 0.93) * 16.0));
    float knots = pw(sat(fil(rg.y * 2.2) * 0.62 + fil(rf.y * 2.2) * 0.38), 9.0) * smoothstep(0.40, 0.50, s1) * smoothstep(0.70, 0.52, s1);
    float web = pw(sat(fil(b.y * 2.0) * 0.55 + fil(c.y * 2.2) * 0.45), 7.0);
    dust = knots * 3.0;
    return (NC1 * (mid * (0.45 * striae + 1.1 * web) + knots * 1.9 + (0.10 * shell2 * smoothstep(-0.2, 0.3, rn.z) + 0.16 * halo * smoothstep(0.25, -0.25, rn.w)) * (0.12 + 2.2 * web + 0.5 * striae))
          + NC2 * inner * (0.12 + 0.55 * striae + 1.5 * web) * 1.25 + NC3 * exp(-s1 * s1 * 11.0) * 0.45 * (0.7 + b.w)) * (1.0 - smoothstep(0.90, 1.0, r)) * 1.25;
  }
  // Supernova remnant: a torn shell of sheets seen edge-on as filaments, brightest at the rim, synchrotron glow inside.
  float sh = r + 0.20 * a.x + 0.08 * b.x + 0.03 * c.x; float shell = exp(-sq((sh - 0.76) * 15.0)) + 0.30 * exp(-sq((sh - 0.58) * 11.0));
  vec4 e = nz(q * 7.9 + SEEDV);
  float f1 = pw(sat(fil(a.y * 2.1) * 0.34 + fil(b.y * 2.4) * 0.36 + fil(c.y * 2.5) * 0.30 + 0.05 * e.x), 13.0);
  float f2 = pw(sat(fil(b.w * 2.4) * 0.46 + fil(c.w * 2.4) * 0.36 + fil(e.w * 2.2) * 0.18), 14.0);
  float patchy = smoothstep(-0.30, 0.35, a.z);
  dust = shell * 0.06;
  return NC1 * shell * f1 * 14.0 * (1.15 - 0.8 * patchy) + NC2 * shell * f2 * 15.0 * (0.25 + patchy) + NC3 * (1.0 - smoothstep(0.15, 0.80, r)) * 0.09 * (1.0 + a.x + b.x);
}
void main() {
  vec3 rd = viewRay(gl_FragCoord.xy); float t0, t1;
  if (!hitSphere(CENTER, rd, 1.0, t0, t1)) { fragColor = vec4(0.0); return; }
  t0 = max(t0, 0.0); float span = t1 - t0; int n = NEB_STEPS; float ds = span / float(n);
  float jit = hash21(gl_FragCoord.xy); vec3 L = vec3(0.0), T = vec3(1.0); float lod = NEB_STEPS > 40 ? 2.0 : 1.0;
  for (int i = 0; i < n; i++) {
    // Steps grow with distance when inside, so nearby wisps stay resolved.
    float u = (float(i) + jit) / float(n), t = span * u, w = ds; if (t0 <= 0.0) { t = span * u * (0.25 + 0.75 * u); w = ds * (0.25 + 1.5 * u); }
    vec3 p = rd * (t0 + t) - CENTER; float dust; vec3 em = march(p, lod, dust) * DENS; float near = smoothstep(0.0, 0.55, t0 + t);   // real nebulae are thin: keep the space around the ship clear
    vec3 a = exp(-dust * DENS * DUST * vec3(2.6, 3.5, 4.7) * w);
    L += T * em * w * near; T *= mix(vec3(1.0), a, near); if (T.r < 0.01) break;
  }
  // Seen from other systems a nebula stays a quiet backdrop.
  L *= 0.115 * NEB_GAIN * mix(1.0, 0.42, smoothstep(2.4, 5.0, length(CENTER))); fragColor = vec4(L, 1.0 - dot(T, vec3(0.3333)));
}
