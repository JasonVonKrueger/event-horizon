// EVENT HORIZON - shared shader library: noise, view rays, scattering, shadows.
#define PI 3.14159265359
float sq(float x) { return x * x; }
// pow() of a negative base is undefined and really does return NaN on some drivers, so it is never called directly.
float pw(float x, float e) { return pow(max(x, 0.0), e); }
vec3 pw(vec3 x, vec3 e) { return pow(max(x, vec3(0.0)), e); }
#define sat(x) clamp(x, 0.0, 1.0)

// Frame uniform accessors (see renderer.py: frame_block)
#define CAM_R fr.d[0].xyz
#define TAN_X fr.d[0].w
#define CAM_U fr.d[1].xyz
#define TAN_Y fr.d[1].w
#define CAM_F fr.d[2].xyz
#define TIME fr.d[2].w
#define RES fr.d[3].xy
#define PXANG fr.d[3].z
#define EXPOSURE fr.d[3].w
#define WARP_FIELD fr.d[4].x
#define WARP_STREAK fr.d[4].y
#define WARP_BETA fr.d[4].z
#define WARP_FLASH fr.d[4].w
#define WARP_DIR fr.d[5].xyz
#define HOLE_DIR fr.d[6].xyz
#define HOLE_THETA2 fr.d[6].w
#define OCT_BIAS fr.d[7].x
#define SKY_GAIN fr.d[7].y
#define STAR_GAIN fr.d[7].z
#define NEB_GAIN fr.d[7].w
#define PROJ_MODE fr.d[8].x
#define ATMO_STEPS int(fr.d[8].y)
#define BH_STEPS int(fr.d[8].z)
#define NEB_STEPS int(fr.d[8].w)
#define CAM_LY fr.d[9].xyz

vec3 dirFromEquirect(vec2 uv) {
  float lon = (uv.x - 0.5) * 2.0 * PI, lat = (uv.y - 0.5) * PI;
  return vec3(cos(lat) * sin(lon), cos(lat) * cos(lon), sin(lat));
}
vec2 equirectFromDir(vec3 d) {
  return vec2(atan(d.x, d.y) / (2.0 * PI) + 0.5, asin(clamp(d.z, -1.0, 1.0)) / PI + 0.5);
}
vec3 viewRay(vec2 frag) {
  vec2 uv = frag / RES;
  if (PROJ_MODE > 0.5) return dirFromEquirect(uv);
  vec2 n = uv * 2.0 - 1.0;
  return normalize(CAM_F + CAM_R * n.x * TAN_X + CAM_U * n.y * TAN_Y);
}

// --- hashing and gradient noise ----------------------------------------------------
uvec3 pcg3(uvec3 v) {
  v = v * 1664525u + 1013904223u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  v ^= v >> 16u;
  v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
  return v;
}
vec3 hash33(ivec3 c) { return vec3(pcg3(uvec3(c + 32768))) * (1.0 / 4294967295.0); }
vec3 hgrad(ivec3 c) { return hash33(c) * 2.0 - 1.0; }
float hash21(vec2 p) { vec3 q = fract(vec3(p.xyx) * 0.1031); q += dot(q, q.yzx + 33.33); return fract((q.x + q.y) * q.z); }

// Gradient noise with analytic derivative: xyz = gradient, w = value (about -0.8..0.8)
vec4 noised(vec3 x) {
  vec3 fl = floor(x), f = x - fl;
  ivec3 i = ivec3(fl);
  vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  vec3 du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
  vec3 ga = hgrad(i), gb = hgrad(i + ivec3(1,0,0)), gc = hgrad(i + ivec3(0,1,0)), gd = hgrad(i + ivec3(1,1,0));
  vec3 ge = hgrad(i + ivec3(0,0,1)), gf = hgrad(i + ivec3(1,0,1)), gg = hgrad(i + ivec3(0,1,1)), gh = hgrad(i + ivec3(1,1,1));
  float va = dot(ga, f), vb = dot(gb, f - vec3(1,0,0)), vc = dot(gc, f - vec3(0,1,0)), vd = dot(gd, f - vec3(1,1,0));
  float ve = dot(ge, f - vec3(0,0,1)), vf = dot(gf, f - vec3(1,0,1)), vg = dot(gg, f - vec3(0,1,1)), vh = dot(gh, f - vec3(1,1,1));
  float k0 = va, k1 = vb - va, k2 = vc - va, k3 = ve - va, k4 = va - vb - vc + vd, k5 = va - vc - ve + vg, k6 = va - vb - ve + vf;
  float k7 = -va + vb + vc - vd + ve - vf - vg + vh;
  float v = k0 + k1*u.x + k2*u.y + k3*u.z + k4*u.x*u.y + k5*u.y*u.z + k6*u.z*u.x + k7*u.x*u.y*u.z;
  vec3 d = ga + u.x*(gb-ga) + u.y*(gc-ga) + u.z*(ge-ga) + u.x*u.y*(ga-gb-gc+gd) + u.y*u.z*(ga-gc-ge+gg) + u.z*u.x*(ga-gb-ge+gf)
         + u.x*u.y*u.z*(-ga+gb+gc-gd+ge-gf-gg+gh)
         + du * (vec3(k1,k2,k3) + u.yzx*vec3(k4,k5,k6) + u.zxy*vec3(k6,k4,k5) + k7*u.yzx*u.zxy);
  return vec4(d, v);
}
float noise3(vec3 x) {
  vec3 fl = floor(x), f = x - fl; ivec3 i = ivec3(fl);
  vec3 u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  return mix(mix(mix(dot(hgrad(i), f), dot(hgrad(i+ivec3(1,0,0)), f-vec3(1,0,0)), u.x),
                 mix(dot(hgrad(i+ivec3(0,1,0)), f-vec3(0,1,0)), dot(hgrad(i+ivec3(1,1,0)), f-vec3(1,1,0)), u.x), u.y),
             mix(mix(dot(hgrad(i+ivec3(0,0,1)), f-vec3(0,0,1)), dot(hgrad(i+ivec3(1,0,1)), f-vec3(1,0,1)), u.x),
                 mix(dot(hgrad(i+ivec3(0,1,1)), f-vec3(0,1,1)), dot(hgrad(i+ivec3(1,1,1)), f-vec3(1,1,1)), u.x), u.y), u.z);
}
const mat3 ROT3 = mat3(0.00, 0.80, 0.60, -0.80, 0.36, -0.48, -0.60, -0.48, 0.64);

// Band-limited fBm. *foot* is the pixel footprint in the units of p: octaves that would alias are faded out.
float fbm(vec3 p, float freq, int oct, float gain, float foot) {
  float a = 1.0, s = 0.0; p *= freq; foot *= freq;
  for (int i = 0; i < oct; i++) {
    float w = sat(1.6 - foot * 3.2); if (w <= 0.0) break;
    s += a * w * noise3(p); a *= gain; p = ROT3 * p * 2.03 + 7.13; foot *= 2.03;
  }
  return s;
}
// As fbm, also returning the gradient with respect to p in xyz.
vec4 fbmd(vec3 p, float freq, int oct, float gain, float foot) {
  float a = 1.0; vec4 s = vec4(0.0); mat3 m = mat3(freq); p *= freq; foot *= freq;
  for (int i = 0; i < oct; i++) {
    float w = sat(1.6 - foot * 3.2); if (w <= 0.0) break;
    vec4 n = noised(p);
    s += a * w * vec4(transpose(m) * n.xyz, n.w);
    a *= gain; m = 2.03 * ROT3 * m; p = ROT3 * p * 2.03 + 7.13; foot *= 2.03;
  }
  return s;
}
// Ridged multifractal with gradient, for mountains, cracks and filaments. Value 0..~1.
vec4 ridged(vec3 p, float freq, int oct, float gain, float foot) {
  float a = 0.5, prev = 1.0; vec4 s = vec4(0.0); mat3 m = mat3(freq); p *= freq; foot *= freq;
  for (int i = 0; i < oct; i++) {
    float w = sat(1.6 - foot * 3.2); if (w <= 0.0) break;
    vec4 n = noised(p);
    float r = 1.0 - abs(n.w) * 1.7; float sg = -sign(n.w) * 1.7;
    float v = r * r;
    s += a * prev * w * vec4(transpose(m) * (2.0 * r * sg * n.xyz), v);
    prev = mix(1.0, sat(v), 0.7); a *= gain; m = 2.03 * ROT3 * m; p = ROT3 * p * 2.03 + 3.71; foot *= 2.03;
  }
  return s;
}

// --- geometry ---------------------------------------------------------------------------
// Intersection with a sphere of radius r centred at c (camera at origin), stable for distant spheres.
bool hitSphere(vec3 c, vec3 d, float r, out float t0, out float t1) {
  float b = dot(c, d); vec3 l = c - d * b;
  float h = r * r - dot(l, l);
  if (h < 0.0) { t0 = t1 = -1.0; return false; }
  h = sqrt(h); t0 = b - h; t1 = b + h; return t1 > 0.0;
}
// Fraction of the solar disk left visible at p by a sphere (centre o, radius r). ang = solar angular radius.
float sphereShadow(vec3 p, vec3 sun, vec3 o, float r, float ang) {
  if (r <= 0.0) return 1.0;
  vec3 v = o - p; float along = dot(v, sun);
  if (along <= 0.0) return 1.0;
  float miss = length(v - sun * along), pen = max(along * ang, 1e-6);
  float x = smoothstep(r - pen, r + pen, miss);
  return max(x, 1.0 - sat(r * r / (pen * pen)));      // annular when the occluder is smaller than the Sun
}
float ggxSpec(vec3 n, vec3 v, vec3 l, float rough) {
  vec3 h = normalize(v + l); float a = rough * rough, a2 = a * a;
  float nh = sat(dot(n, h)), nl = sat(dot(n, l)), nv = max(dot(n, v), 1e-3);
  float d = nh * nh * (a2 - 1.0) + 1.0;
  float k = a * 0.5 + 1e-4;
  return a2 / (PI * d * d) * 0.25 / ((nl * (1.0 - k) + k) * (nv * (1.0 - k) + k));
}
vec3 blackbody(float t) {   // linear RGB chromaticity, max channel about 1
  t = clamp(t, 1200.0, 30000.0) / 100.0; vec3 c;
  c.r = t <= 66.0 ? 1.0 : sat(1.2929 * pw(t - 60.0, -0.1332));
  c.g = t <= 66.0 ? sat(0.39008 * log(t) - 0.63184) : sat(1.1299 * pw(t - 60.0, -0.0755));
  c.b = t >= 66.0 ? 1.0 : (t <= 19.0 ? 0.0 : sat(0.54321 * log(t - 10.0) - 1.19625));
  return pw(c, vec3(2.2));
}

// Multi-scale impact craters: xyz = gradient, w = height. Spherical cells cut by the surface give
// circular craters with a natural spread of radii.
vec4 craterLayer(vec3 p, float freq, float density, float seed, out float fresh) {
  vec3 q = p * freq + seed; ivec3 b = ivec3(floor(q - 0.5)); vec4 s = vec4(0.0); fresh = 0.0;
  for (int i = 0; i < 8; i++) {
    ivec3 c = b + ivec3(i & 1, (i >> 1) & 1, (i >> 2) & 1);
    vec3 h = hash33(c), h2 = hash33(c + 911);
    if (h2.x > density) continue;
    vec3 v = q - (vec3(c) + 0.5 + (h - 0.5) * 0.55);
    float r = mix(0.16, 0.42, h2.y * h2.y), l = length(v), x = l / r;
    if (x > 1.9) continue;
    float age = h2.z, dep = mix(1.0, 0.25, age) * r;
    float y, dy;
    if (x < 1.0) { float x3 = x * x; y = -0.55 + 0.85 * x3 * x3 * 0.7 + 0.255 * x3; dy = 2.38 * x * x3 + 0.51 * x;
      if (r > 0.33) { float pk = exp(-x * x * 40.0); y += 0.28 * pk; dy -= 0.28 * 80.0 * x * pk; } }
    else { float e = exp(-(x - 1.0) * 3.6); y = 0.30 * e; dy = -1.08 * e; }
    float edge = 1.0 - smoothstep(1.5, 1.9, x);
    s += dep * edge * vec4(v / max(l, 1e-4) * dy / r, y);
    fresh = max(fresh, (1.0 - age) * (1.0 - age) * edge * smoothstep(1.9, 0.9, x));
  }
  s.w /= freq;
  return s;
}

