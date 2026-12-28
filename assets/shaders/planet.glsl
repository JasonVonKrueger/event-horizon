// Planet surfaces, clouds, rings and atmosphere. Compiled per class: TERRA, ROCKY or GAS.
#define CENTER bd.d[0].xyz
#define RADIUS_KM bd.d[0].w
#define SEED bd.d[1].w
#define SUN bd.d[4].xyz
#define SUN_I bd.d[4].w
#define SUN_C bd.d[5].xyz
#define SUN_ANG bd.d[5].w
#define SUN2 bd.d[6].xyz
#define SUN2_I bd.d[6].w
#define SUN2_C bd.d[7].xyz
#define COL1 bd.d[11].xyz
#define P_SEA bd.d[11].w
#define COL2 bd.d[12].xyz
#define P_RELIEF bd.d[12].w
#define COL3 bd.d[13].xyz
#define P_MARIA bd.d[13].w
#define COL4 bd.d[14].xyz
#define P_CRATER bd.d[14].w
#define P_ICE bd.d[15].x
#define P_CLOUD bd.d[15].y
#define P_LAVA bd.d[15].z
#define P_CAPS bd.d[15].w
#define P_DUNES bd.d[16].x
#define P_CANYON bd.d[16].y
#define P_RAYS bd.d[16].z
#define P_CRYO bd.d[16].w
#define P_CITY bd.d[17].x
#define P_EYE bd.d[17].y
#define P_HUMID bd.d[17].z
#define P_LIGHTNING bd.d[17].w
#define P_BANDS bd.d[18].x
#define P_TURB bd.d[18].y
#define P_STORMLAT bd.d[18].z
#define P_STORMSIZE bd.d[18].w
#define P_STORM bd.d[19].x
#define P_VOLC bd.d[18].x      // rocky worlds use the gas giants' slots: shield volcanoes,
#define P_SULF bd.d[18].y      // sulphur vents,
#define P_SCARP bd.d[18].z     // compression scarps,
#define P_HAZE bd.d[18].w      // and an opaque organic haze deck
#define P_AURORA bd.d[19].y
#define DAYS bd.d[19].z
#define RING_IN bd.d[20].x
#define RING_OUT bd.d[20].y
#define RING_OP bd.d[20].z
#define RING_ON bd.d[20].w
#define RING_C bd.d[21].xyz
#define OCC1 bd.d[22]
#define OCC2 bd.d[23]

#ifdef GROUND
#define EAST bd.d[24].xyz
#define CAM_KM bd.d[24].w         // camera above the mean radius
#define NORTH bd.d[25].xyz
#define AGL bd.d[25].w            // craft above the ground, m
#define UPV bd.d[26].xyz
#define G_FADE bd.d[26].w
float craftShadow(vec3 w, vec3 n) {
  if (bd.d[31].z < 0.5) return 1.0;
  vec3 q = w + n * bd.d[31].x * 1.5, s = vec3(dot(bd.d[28].xyz, q) + bd.d[28].w, dot(bd.d[29].xyz, q) + bd.d[29].w, dot(bd.d[30].xyz, q) + bd.d[30].w) * 0.5 + 0.5;
  if (any(lessThan(s, vec3(0.0))) || any(greaterThan(s, vec3(1.0)))) return 1.0;
  float r = 0.0, a = hash21(gl_FragCoord.xy) * 6.2832;
  for (int i = 0; i < 10; i++) { float k = sqrt((float(i) + 0.5) / 10.0) * 1.9, t = a + float(i) * 2.39996; r += step(s.z - 0.0006, textureLod(gsTex, s.xy + k * vec2(cos(t), sin(t)) * bd.d[31].y, 0.0).r); }
  return r / 10.0;
}
#endif
vec3 toBody(vec3 v) { return vec3(dot(bd.d[1].xyz, v), dot(bd.d[2].xyz, v), dot(bd.d[3].xyz, v)); }
vec3 toWorld(vec3 v) { return bd.d[1].xyz * v.x + bd.d[2].xyz * v.y + bd.d[3].xyz * v.z; }
vec3 spinAxis() { return bd.d[3].xyz; }

int octs(int n) { return max(3, n + int(OCT_BIAS)); }

float ringProfile(float r) {
  float x = (r - RING_IN) / (RING_OUT - RING_IN);
  if (x < 0.0 || x > 1.0) return 0.0;
  float d = 0.0;
  d += 0.16 * smoothstep(0.0, 0.03, x) * (1.0 - smoothstep(0.20, 0.23, x));              // C ring
  d += (0.72 + 0.28 * noise3(vec3(x * 21.0, SEED, 2.0))) * smoothstep(0.215, 0.24, x) * (1.0 - smoothstep(0.655, 0.665, x)); // B ring
  d += 0.55 * smoothstep(0.725, 0.735, x) * (1.0 - smoothstep(0.972, 0.980, x));           // A ring after the main gap
  d *= 1.0 - 0.95 * smoothstep(0.006, 0.0, abs(x - 0.915));                                 // narrow gap
  d *= 1.0 - 0.75 * smoothstep(0.004, 0.0, abs(x - 0.44));
  d += 0.30 * smoothstep(0.004, 0.0, abs(x - 0.995));                                       // F ringlet
  float foot = abs(dFdx(x)) + abs(dFdy(x));
  float fine = 0.0, a = 0.55, f = 70.0;
  for (int i = 0; i < 7; i++) { float w = sat(1.5 - foot * f * 2.0); if (w <= 0.0) break; fine += a * w * noise3(vec3(x * f, SEED + 9.0, 0.5)); a *= 0.80; f *= 2.3; }
  return sat(d * (1.0 + 1.5 * fine)) * RING_OP;
}
float ringShadow(vec3 p, vec3 sun) {       // p relative to planet centre
  if (RING_ON < 0.5) return 1.0;
  vec3 n = spinAxis(); float dn = dot(sun, n);
  float t = -dot(p, n) / (abs(dn) < 1e-3 ? 1e-3 * (dn < 0.0 ? -1.0 : 1.0) : dn);
  if (t <= 0.0) return 1.0;
  return exp(-2.1 * ringProfile(length(p + sun * t)) / max(abs(dn), 0.12));
}
float eclipse(vec3 p, vec3 sun) { return sphereShadow(p, sun, OCC1.xyz, OCC1.w, SUN_ANG) * sphereShadow(p, sun, OCC2.xyz, OCC2.w, SUN_ANG); }

vec3 perturb(vec3 n, vec3 grad, float k) { return normalize(n - k * (grad - n * dot(grad, n))); }

#ifdef TERRA
vec3 stormSwirl(vec3 p) {
  for (int i = 0; i < 7; i++) {
    vec3 h = hash33(ivec3(i, int(SEED), 5)); float lon = h.x * 2.0 * PI + DAYS * 0.05 * (h.z - 0.3), la = (h.y > 0.5 ? 1.0 : -1.0) * mix(0.25, 0.95, h.z);
    vec3 c = vec3(cos(la) * cos(lon), cos(la) * sin(lon), sin(la));
    float d = length(p - c), rad = mix(0.10, 0.24, h.x);
    float a = (la > 0.0 ? -1.0 : 1.0) * 3.8 * exp(-d * d / (rad * rad)) ;
    float cs = cos(a), sn = sin(a);
    p = mix(p, p * cs + cross(c, p) * sn + c * dot(c, p) * (1.0 - cs), step(d, rad * 3.0));
  }
  return p;
}
float cloudDensity(vec3 p, float foot, int oct) {
  float lat = abs(p.z);
  vec3 q = stormSwirl(p); q.z *= 1.35;
  vec3 w = vec3(noise3(q * 2.1 + SEED), noise3(q * 2.1 + SEED + 31.0), noise3(q * 2.1 + SEED + 57.0));
  vec3 w2 = q + 0.30 * w;
  w2 += 0.075 * vec3(noise3(w2 * 7.0 + 3.0), noise3(w2 * 7.0 + 17.0), noise3(w2 * 7.0 + 43.0));
  float n = fbm(w2 + vec3(0.0, 0.0, DAYS * 0.01), 2.6, oct, 0.63, foot) * 0.92;
  float belt = 0.20 * exp(-lat * lat * 60.0) - 0.20 * exp(-sq((lat - 0.42) * 6.0)) + 0.20 * exp(-sq((lat - 0.80) * 4.5));
  float cover = mix(-0.42, 0.42, P_CLOUD) + belt + 0.24 * w.x;
  if (P_EYE > 0.5) cover += 0.5 * exp(-sq(length(p - vec3(1, 0, 0)) * 1.6));
  float bx = max((n * 1.15 + cover) * 1.45, 0.0), big = bx < 0.65 ? bx : 0.65 + 0.35 * (1.0 - exp((0.65 - bx) / 0.35));   // soft shoulder keeps relief in thick cloud
  // Fair-weather cumulus fields fill in as the camera descends.
  float cm = 0.0;
  if (foot < 0.012) cm = smoothstep(0.10, 0.62, fbm(w2, 38.0, oct - 3, 0.66, foot) + 0.55 * noise3(q * 5.5 + 77.0) + 0.45 * cover) * 0.72 * sat(1.5 - foot * 125.0);
  return max(big, cm);
}
struct Surf { vec3 alb; vec3 nrm; float rough; float spec; vec3 emit; float h; };
Surf surface(vec3 p, float foot, float nightW) {
  Surf s; s.emit = vec3(0.0);
  vec3 sp = p + SEED * 3.17;
  vec3 w = vec3(noise3(sp * 1.4), noise3(sp * 1.4 + 19.0), noise3(sp * 1.4 + 47.0));
  float cont = fbm(sp + 0.42 * w, 1.15, 6, 0.55, foot) * 0.9;
  vec4 det = fbmd(sp + 0.06 * w.yzx, 9.0, octs(11), 0.52, foot);
  float mask = smoothstep(0.02, 0.36, cont - P_SEA + 0.10 * w.y) * smoothstep(-0.25, 0.25, noise3(sp * 2.3 + 71.0) + 0.05);
  vec4 mt = ridged(sp + 0.03 * det.w, 6.5, octs(11), 0.54, foot);
  float h = cont - P_SEA + det.w * 0.075;
  h += mask * (mt.w - 0.25) * 0.42 * step(0.0, h);
  s.h = h;
  float lat = abs(p.z);
  float eye = P_EYE > 0.5 ? 0.5 + 0.5 * p.x : 0.0;
  float temp = P_EYE > 0.5 ? smoothstep(0.30, 1.0, eye) * 1.25 : 1.0 - pw(lat, 1.7) * 1.05;
  temp += 0.10 * w.z + 0.05 * det.w - max(h, 0.0) * 0.65;
  float moist = P_HUMID + 0.42 * noise3(sp * 2.0 + 11.0) + 0.20 * det.w
              - 0.46 * exp(-sq((lat - 0.40) * 5.2)) + 0.22 * exp(-lat * lat * 40.0);
  float iceT = (P_EYE > 0.5 ? 0.42 : 1.0 - pw(P_ICE, 1.7) * 1.05);
  float ice = smoothstep(iceT + 0.05, iceT - 0.035, temp + 0.10 * det.w);
  if (h > 0.0) {
    vec3 desert = COL3 * (0.82 + 0.42 * det.w + 0.32 * noise3(sp * 31.0));
    vec3 steppe = mix(COL3, COL2, 0.62) * vec3(0.80, 0.84, 0.72);
    vec3 forest = COL2 * (0.75 + 0.55 * det.w);
    vec3 alb = mix(desert, steppe, smoothstep(0.18, 0.42, moist));
    alb = mix(alb, forest, smoothstep(0.38, 0.66, moist));
    vec3 tundra = vec3(0.155, 0.135, 0.095);
    alb = mix(tundra, alb, smoothstep(iceT + 0.06, iceT + 0.30, temp));
    alb = mix(alb, COL4 * (0.75 + 0.8 * mt.w), sat(mask * smoothstep(0.30, 0.75, mt.w) * 1.1));
    alb *= 0.52 + 1.0 * sat(0.5 + det.w) + 0.20 * noise3(sp * 97.0) * sat(1.0 - foot * 200.0);
    float snow = smoothstep(iceT + 0.24, iceT + 0.02, temp - mask * mt.w * 0.38);
    alb = mix(alb, vec3(0.80, 0.84, 0.88), max(snow * 0.95, ice));
    s.alb = alb; s.rough = 0.9; s.spec = 0.02;
    s.nrm = perturb(p, det.xyz * 0.075 + mask * mt.xyz * 0.50, 0.058 * P_RELIEF);
    // Settlements: clustered on temperate lowlands and coasts.
    float dens = sat(0.55 - h * 2.2) * smoothstep(0.30, 0.5, moist) * smoothstep(iceT + 0.10, iceT + 0.3, temp);
    float cl = smoothstep(0.10, 0.52, noise3(sp * 13.0) + 0.45 * noise3(sp * 37.0)) * dens;
    float pts = pw(sat(0.55 + 0.75 * noise3(sp * 210.0)), 3.0) + 0.7 * pw(sat(0.5 + 0.8 * noise3(sp * 620.0)), 5.0);
    s.emit = vec3(1.0, 0.62, 0.30) * cl * pts * P_CITY * 1.5 * nightW * (1.0 - ice);
  } else {
    float depth = sat(-h * 6.0);
    vec3 shallow = COL1 * 2.2 + vec3(0.004, 0.045, 0.045);
    vec3 alb = mix(shallow, COL1, smoothstep(0.0, 0.42, depth));
    alb *= 0.86 + 0.35 * noise3(sp * 5.0) + 0.16 * fbm(sp + 0.05 * w, 24.0, 6, 0.6, foot); alb += vec3(0.0, 0.012, 0.009) * sat(noise3(sp * 9.0) + 0.6 * det.w) * smoothstep(0.7, 0.0, depth);
    float pack = ice * smoothstep(-0.35, 0.10, 0.5 - ridged(sp, 22.0, octs(5), 0.5, foot).w + ice * 0.5);
    s.alb = mix(alb, vec3(0.70, 0.77, 0.82), pack);
    s.rough = mix(0.31, 0.6, pack); s.spec = 0.02 * (1.0 - pack * .5) ;
    s.nrm = perturb(p, det.xyz * 0.02 * pack, 0.03);
  }
  return s;
}
#endif

#ifdef ROCKY
struct Surf { vec3 alb; vec3 nrm; float rough; float spec; vec3 emit; float h; };
// Rift valley: three warped troughs along a great-circle arc. xyz = gradient, w = floor mask.
vec4 riftValley(vec3 p, vec3 sp, float foot, out float strata) {
  vec3 rc = normalize(vec3(1.0, 0.0, -0.10)), rt = normalize(vec3(0.012, 1.0, 0.12)), rn = cross(rc, rt);
  float ax = atan(dot(p, rt), dot(p, rc)), ay = dot(p, rn); vec4 s = vec4(0.0); strata = 0.0;
  if (abs(ax) > 0.80 || abs(ay) > 0.20) return s;
  vec4 gl = ridged(sp, 11.0, octs(10), 0.56, foot); float gul = gl.w - 0.4;               // spurs and gullies cut the walls
  for (int j = 0; j < 3; j++) {
    float fj = float(j), off = j == 0 ? 0.0 : (j == 1 ? 0.052 : -0.046), mid = j == 0 ? 0.0 : (j == 1 ? -0.22 : 0.27), len = j == 0 ? 0.70 : 0.32;
    float wd = (j == 0 ? 0.034 : 0.015) * sqrt(max(0.0, 1.0 - sq((ax - mid) / len))) * (1.0 + 0.8 * noise3(vec3(ax * 7.0, fj * 5.0, SEED)));
    if (wd < 0.0015) continue;
    float y = ay - off - 0.030 * noise3(vec3(ax * 3.2, fj * 9.0, SEED + 3.0)), e = abs(y) / wd + gul * (j == 0 ? 0.95 : 0.80);
    float t = sat((e - 0.40) / 0.60), wall = t * t * (3.0 - 2.0 * t);
    float side = 4.0 * t * (1.0 - t);
    s.xyz += (rn * sign(y) * 2.6 + gl.xyz * 0.20) * side * (1.0 - s.w); s.w = max(s.w, 1.0 - wall);
    strata = max(strata, 4.0 * t * (1.0 - t));
  }
  return s;
}
// One giant shield volcano and an arc of three. xyz = gradient, w = cone mask.
vec4 shields(vec3 p, float foot, out float tone) {
  vec4 s = vec4(0.0); tone = 1.0;
  for (int i = 0; i < 4; i++) {
    float lo = i == 0 ? -1.25 : -0.92 + 0.05 * sq(float(i) - 2.0), la = i == 0 ? 0.36 : -0.17 + 0.19 * float(i - 1), R = i == 0 ? 0.105 : 0.050 + 0.007 * float(i);
    vec3 c = vec3(cos(la) * cos(lo), cos(la) * sin(lo), sin(la)), v = p - c; float l = length(v); if (l > R * 1.3) continue;
    vec3 dir = v / max(l, 1e-5); float flow = fbm(dir * 1.3 + v * 26.0 + float(i), 4.0, octs(8), 0.62, foot * 26.0);
    float x = l / R + 0.05 * flow, cal = smoothstep(0.045, 0.12, x) * (1.0 - smoothstep(0.125, 0.17, x));
    float g = -(0.55 + 0.45 * (1.0 - x)) * smoothstep(0.17, 0.24, x) * (1.0 - smoothstep(0.90, 1.12, x)) - 0.75 * exp(-sq((x - 0.97) * 11.0)) * (0.5 + 1.2 * sat(0.5 + flow)) + 2.6 * cal;
    s.xyz += dir * g; s.w = max(s.w, smoothstep(1.04, 0.95, x)); tone *= 1.0 + s.w * 0.22 * flow - 0.25 * smoothstep(0.14, 0.10, x);
  }
  return s;
}
// Volcanic pits with coloured fallout rings. xyz = gradient; pit, halo and heat are masks.
vec3 vents(vec3 p, float freq, float k, float foot, out float pit, out vec3 halo, out float heat) {
  vec3 q = p * freq + k, g = vec3(0.0); ivec3 b = ivec3(floor(q - 0.5)); pit = heat = 0.0; halo = vec3(0.0);
  float rough = fbm(p, freq * 2.6, octs(8), 0.6, foot);
  for (int i = 0; i < 8; i++) {
    ivec3 c = b + ivec3(i & 1, (i >> 1) & 1, (i >> 2) & 1); vec3 h = hash33(c), h2 = hash33(c + 417); if (h2.x > 0.82) continue;
    vec3 v = q - (vec3(c) + 0.5 + (h - 0.5) * 0.5); float r = mix(0.16, 0.44, h2.y * h2.y), l = length(v), x = l / r; if (x > 1.35) continue;
    float xd = x + 0.24 * rough, wall = exp(-sq((xd - 0.27) * 17.0)), in_ = smoothstep(0.30, 0.25, xd);
    pit = max(pit, in_); pit = max(pit, 0.75 * smoothstep(0.25, 0.55, rough + 0.45 - x * 0.8));
    g += v / max(l, 1e-4) * wall * 2.0;
    vec3 tint = h2.z > 0.66 ? vec3(0.44, 0.105, 0.035) : (h2.z > 0.30 ? vec3(0.44, 0.23, 0.07) : vec3(0.44, 0.42, 0.36));
    halo += vec3(tint * smoothstep(1.35, 0.7, x)) * (0.75 * exp(-sq((xd - 0.78) * 4.5)) + 0.9 * exp(-x * x * 3.0));
    if (h.z > 0.55) heat = max(heat, exp(-sq((xd - 0.245) * 30.0)) + 0.5 * in_ * smoothstep(0.12, 0.45, noise3(q * 23.0 + TIME * 0.02)));
  }
  return g;
}
Surf surface(vec3 p, float foot, float nightW) {
  Surf s; s.emit = vec3(0.0); s.spec = 0.015; s.rough = 0.95;
  vec3 sp = p + SEED * 1.73;
  vec3 w = vec3(noise3(sp * 1.7), noise3(sp * 1.7 + 19.0), noise3(sp * 1.7 + 47.0));
  float big = fbm(sp + 0.35 * w, 1.25, 5, 0.52, foot);
  vec4 det = fbmd(sp + 0.05 * w, 5.0, octs(13), 0.55, foot); det.xyz *= 0.72;
  float mare = P_MARIA > 0.0 ? smoothstep(0.10, 0.24, big * 1.25 + 0.10 * det.w + (P_MARIA - 0.62) * 0.9 + 0.22 * p.y) : 0.0;
  vec3 grad = det.xyz * 0.050 * (1.0 - 0.72 * mare); float h = big * 0.3 + det.w * 0.10;
  float fsh = 0.0, rift = 0.0, strata = 0.0, tone = 1.0;
  if (P_CRATER > 0.0) {
    float f = 2.1, dens = 0.80 * P_CRATER;
    for (int i = 0; i < octs(11); i++) {
      float wgt = sat(1.7 - foot * f * 7.0); if (wgt <= 0.0) break;
      float fresh; float sup = (1.0 - mare * (i < 2 ? 0.95 : 0.72)) * smoothstep(-0.6, 0.35, noise3(sp * f * 0.31 + 5.0) + P_CRATER - 0.55);
      vec4 c = craterLayer(sp, f, dens, float(i) * 17.3, fresh);
      grad += c.xyz * wgt * sup * 1.45 * (i < 2 ? 0.7 : 1.0); h += c.w * wgt * sup;
      fsh = max(fsh, fresh * wgt * sup * (i > 1 ? 1.0 : 0.35));
      f *= 1.93;
    }
  }
  if (P_CANYON > 0.0) {
    vec4 rv = riftValley(p, sp, foot, strata); rift = rv.w * P_CANYON;
    grad = mix(grad, det.xyz * 0.045, sat(rift * 1.6)) + rv.xyz * P_CANYON; fsh *= 1.0 - rift; h -= rift * 0.2; mare *= 1.0 - rift;
  }
  if (P_VOLC > 0.0) {
    vec4 vc = shields(p, foot, tone);
    grad = mix(grad, det.xyz * 0.018, vc.w * P_VOLC) + vc.xyz * P_VOLC; mare *= 1.0 - 0.8 * vc.w; h += vc.w * 0.2;
  }
  if (P_SCARP > 0.0) {      // lobate cliffs left by a shrinking core
    for (int i = 0; i < 3; i++) {
      float f = 1.15 * pw(1.9, float(i)); vec4 n = noised(sp * f + 0.22 * w + float(i) * 7.7); float x = n.w / (0.030 + foot * f);
      grad += n.xyz * 1.5 * exp(-sq(x * (x > 0.0 ? 0.55 : 1.8))) * smoothstep(-0.05, 0.25, noise3(sp * 1.7 + float(i) * 4.0)) * P_SCARP;
    }
  }
  vec3 alb = mix(COL1, COL2, sat(0.45 + 0.9 * det.w + 0.55 * big));
  alb = mix(alb, COL3, mare * (0.82 + 0.4 * det.w));
  alb *= 0.90 + 0.35 * noise3(sp * 3.1 + 9.0);
  alb = mix(alb, min(COL2 * 1.32, vec3(0.9)), fsh * 0.60);
  alb *= tone;
  if (P_CANYON > 0.0) alb = mix(alb, mix(COL1, COL3, sat(0.62 + 0.9 * det.w + 0.5 * noise3(sp * 9.0))) * (0.9 + 0.35 * noise3(sp * 31.0)), rift * 0.72) * (1.0 + strata * P_CANYON * (0.30 * noise3(vec3(strata * 9.0, SEED, rift * 21.0)) - 0.10));
  if (P_SCARP > 0.0) {      // pale hollows where volatiles have boiled away
    float ho = smoothstep(0.34, 0.52, noise3(sp * 23.0) + 0.45 * noise3(sp * 61.0)) * smoothstep(0.0, 0.3, noise3(sp * 3.3 + 21.0) + 0.3 * mare);
    alb = mix(alb, COL2 * vec3(1.18, 1.26, 1.36), ho * 0.55 * P_SCARP);
  }
  if (P_RAYS > 0.0) {      // bright ejecta rays from a few young craters
    for (int i = 0; i < 4; i++) {
      vec3 c = normalize(hash33(ivec3(i, int(SEED), 77)) * 2.0 - 1.0); vec3 v = p - c; float d = length(v);
      if (d > 0.9) continue;
      vec3 t1 = normalize(cross(c, vec3(0.31, 0.52, 0.79))), t2 = cross(c, t1);
      vec2 dir = vec2(dot(v, t1), dot(v, t2)) / max(d, 1e-4);
      float sz = mix(0.18, 0.42, hash33(ivec3(i, 3, 9)).x);
      float r = smoothstep(0.02, 0.42, noise3(vec3(dir * 6.5, float(i) * 9.0)) + 0.4 * noise3(vec3(dir * 17.0, d * 5.0)) - 0.08) * exp(-d / sz * 2.0) + exp(-sq(d / (sz * 0.12)));
      alb = mix(alb, min(COL2 * 1.45, vec3(0.92)), sat(r * 0.75) * (0.7 + 0.5 * det.w));
    }
  }
  float relief = 0.62 * P_RELIEF;
  if (P_DUNES > 0.0) {
    float dn = smoothstep(0.05, 0.3, noise3(sp * 2.6 + 33.0)) * P_DUNES;
    alb = mix(alb, COL2 * vec3(1.02, 0.95, 0.88), dn * 0.45);
  }
  if (P_ICE > 0.0) {       // fractured ice shell: lineae, reflective plains, deep blue tint
    float cr = 0.0; vec3 lg = vec3(0.0);
    for (int i = 0; i < 12; i++) {      // zero-crossings of stretched noise give long, crossing, double-ridged lineae
      float f = 1.5 * pw(1.62, float(i)); if (foot * f > 0.5) break; vec3 ax = normalize(hash33(ivec3(i, int(SEED), 88)) - 0.5);
      vec3 q = sp + 0.05 * w + 0.012 * det.w; q -= ax * dot(q, ax) * 0.72; vec4 n = noised(q * f + float(i) * 5.1);
      float wd = 0.020 * pw(1.16, float(i)) * (0.55 + 0.9 * sat(0.5 + noise3(sp * 2.7 + float(i)))) + foot * f * 0.7; float gate = smoothstep(-0.12, 0.16, noise3(sp * 1.9 + float(i) * 3.3)); float x = abs(n.w) / wd * (1.0 + 0.55 * det.w);
      cr = max(cr, exp(-x * x * 0.9) * (0.72 + 0.28 * smoothstep(0.0, 0.35, x)) * gate * max(0.95 - 0.07 * float(i), 0.34)); lg += n.xyz * f * sign(n.w) * -(x * exp(-x * x * 0.7)) / wd * gate * (i < 6 ? 0.0016 : 0.0016 * pw(0.55, float(i) - 5.0));
    }
    alb = mix(alb, mix(alb, COL3, 0.85), cr * P_ICE);
    alb = mix(alb, COL2, 0.35 * P_ICE * (1.0 - cr));
    alb *= mix(vec3(1.0), vec3(0.93, 0.98, 1.04), P_ICE * sat(0.5 + big));
    grad = grad * mix(1.0, 0.55, P_ICE) + lg * P_ICE * 1.6; alb *= mix(1.0, 0.80 + 0.45 * sat(0.5 + noise3(sp * 1.6 + 50.0) + 0.4 * det.w), P_ICE);
    s.rough = mix(s.rough, mix(0.36, 0.7, sat(0.5 + det.w * 1.6)), P_ICE); s.spec = mix(0.015, 0.045, P_ICE);
  }
  if (P_CAPS > 0.0) {
    float cap = smoothstep(P_CAPS, P_CAPS + 0.03, abs(p.z) + 0.05 * det.w + 0.03 * w.x);
    alb = mix(alb, vec3(0.80, 0.80, 0.81), cap); grad *= 1.0 - 0.5 * cap;
  }
  if (P_CRYO > 0.0) {
    float st = smoothstep(0.80, 0.97, ridged(sp * vec3(0.6, 1.6, 1.0), 3.0, octs(7), 0.5, foot).w) * smoothstep(-0.55, -0.85, p.z);
    alb = mix(alb, vec3(0.25, 0.55, 0.68), st * 0.75 * P_CRYO);
  }
  if (P_LAVA > 0.0) {
    vec4 f1 = ridged(sp + 0.13 * w + 0.02 * det.w, 3.3, octs(10), 0.58, foot);
    float reg = smoothstep(-0.10, 0.38, fbm(sp + 5.0, 1.7, 4, 0.5, foot) + 0.32 * P_LAVA - 0.12);
    float crack = pw(smoothstep(0.80, 1.06, f1.w), 2.2);
    float lake = smoothstep(0.42, 0.50, noise3(sp * 4.2 + 60.0) + 0.16 * det.w) * smoothstep(0.35, 0.8, reg);
    float crust = smoothstep(0.35, 0.75, ridged(sp, 47.0, octs(7), 0.55, foot).w);
    float pulse = 0.85 + 0.15 * sin(TIME * 0.35 + 9.0 * w.x + 22.0 * noise3(sp * 8.0));
    float heat = sat(crack * reg * 1.25 + lake * (0.10 + 0.9 * crust)) * P_LAVA * pulse;
    s.emit = blackbody(900.0 + 1050.0 * heat) * pw(heat, 1.6) * 2.6 + vec3(0.32, 0.035, 0.004) * smoothstep(0.55, 0.95, f1.w) * reg * 0.09 * P_LAVA;
    alb *= 1.0 - 0.55 * reg * P_LAVA; grad += f1.xyz * 0.05 * reg;
  }
  if (P_SULF > 0.0) {
    float pit, heat, pit2, heat2; vec3 ha, ha2;
    vec3 g1 = vents(sp, 3.4, 0.0, foot, pit, ha, heat), g2 = vents(sp, 8.5, 31.0, foot, pit2, ha2, heat2);
    float frost = smoothstep(0.02, 0.42, noise3(sp * 2.4 + 15.0) + 0.45 * det.w + 0.10 - 0.5 * abs(p.z)), pole = smoothstep(0.45, 0.95, abs(p.z) + 0.12 * det.w);
    vec3 pl = mix(COL1, COL2, frost); pl = mix(pl, vec3(0.30, 0.17, 0.07), pole * 0.72); pl *= 0.84 + 0.5 * det.w + 0.22 * noise3(sp * 6.0 + 2.0);
    ha += ha2 * 0.6; pl = mix(pl, ha / max(ha.r, 1e-3) * 0.44, sat(ha.r * 1.9) * 0.88);
    pit = max(pit, pit2);
    alb = mix(pl, vec3(0.030, 0.024, 0.020), pit * 0.92 * P_SULF);
    grad = grad * 0.22 + (g1 + g2 * 0.8) * P_SULF;
    float ht = max(heat, heat2) * (0.8 + 0.2 * sin(TIME * 0.5 + 30.0 * w.x));
    s.emit += blackbody(950.0 + 700.0 * ht) * pw(ht, 1.7) * 1.5 * P_SULF;
  }
  s.h = h; s.alb = alb; s.nrm = perturb(p, grad, 0.30 * relief);
  return s;
}
#endif

#ifdef GAS
float zonal(float z) { return sin(z * P_BANDS * 2.6 + SEED) * 0.6 + sin(z * P_BANDS * 5.1 + SEED * 2.0) * 0.25; }
vec3 gasLayer(vec3 p, float phase, float foot, out float hgt) {
  // Zonal jets advect longitude; two phases are cross-faded so shear never winds up.
  float a = zonal(p.z) * phase * 0.22; float cs = cos(a), sn = sin(a);
  vec3 q = vec3(cs * p.x - sn * p.y, sn * p.x + cs * p.y, p.z);
  // Great storm: rotate coordinates inside an elliptical vortex.
  float la = P_STORMLAT, storm = 0.0, collar = 0.0;
  vec3 c = vec3(sqrt(1.0 - la * la), 0.0, la);
  vec3 e = q - c; float dx = e.y / (P_STORMSIZE * 1.75), dz = e.z / (P_STORMSIZE * 0.95);
  float d = sqrt(dx * dx + dz * dz) + step(0.5, -q.x) * 9.0;
  if (d < 2.6 && P_STORM > 0.0) {
    float tw = 5.2 * exp(-d * d * 1.6) + phase * 2.6 * exp(-d * d);
    float c2 = cos(tw), s2 = sin(tw); vec2 v = vec2(dx, dz); v = vec2(c2 * v.x - s2 * v.y, s2 * v.x + c2 * v.y);
    q = vec3(q.x, v.x * P_STORMSIZE * 1.75, c.z + v.y * P_STORMSIZE * 0.95);
    storm = smoothstep(1.02, 0.55, d) * P_STORM; collar = exp(-sq((d - 1.18) * 4.5)) * P_STORM;
  }
  float shear = abs(cos(p.z * P_BANDS * 2.6 + SEED));
  vec3 s = q * vec3(1.0, 1.0, 2.6) + SEED;
  vec3 w = vec3(noise3(s * 2.2), noise3(s * 2.2 + 13.0), noise3(s * 2.2 + 29.0));
  vec3 w2 = s + 0.22 * P_TURB * w;
  w2 += 0.11 * P_TURB * vec3(noise3(w2 * 6.5), noise3(w2 * 6.5 + 13.0), noise3(w2 * 6.5 + 29.0));
  w2 += 0.045 * P_TURB * vec3(noise3(w2 * 17.0), noise3(w2 * 17.0 + 13.0), noise3(w2 * 17.0 + 29.0));
  // Chaotic wake downstream of the great storm
  float wake = P_STORM * exp(-sq((q.z - la) / (P_STORMSIZE * 0.55))) * smoothstep(0.0, 0.25, q.y - P_STORMSIZE * 1.4) * smoothstep(-0.2, 0.25, q.x);
  w2 += 0.16 * wake * vec3(noise3(w2 * 11.0), noise3(w2 * 11.0 + 5.0), noise3(w2 * 11.0 + 9.0));
  float n = fbm(w2, 5.5, octs(9), 0.58, foot) * (1.0 + wake);
  float curl = fbm(w2 * vec3(1.0, 1.0, 1.9) + 0.10 * n, 21.0, octs(7), 0.66, foot);
  float eddy = 1.0 - abs(fbm(w2 * vec3(1, 1, 0.6) + 40.0, 9.0, octs(7), 0.6, foot));
  float lat = q.z + (0.020 * w.x + 0.026 * n) * (0.35 + P_TURB) * (0.4 + shear);
  float b1 = 0.5 + 0.5 * sin(lat * P_BANDS * 3.1 + 1.3 * sin(lat * P_BANDS * 1.3 + SEED));
  float b2 = 0.5 + 0.5 * noise3(vec3(lat * P_BANDS * 4.2, SEED, 1.0)) * 1.6;
  float b3 = noise3(vec3(lat * P_BANDS * 15.0, SEED, 7.0));
  vec3 col = mix(COL2, COL1, smoothstep(0.22, 0.72, b1));
  col = mix(col, COL3, smoothstep(0.50, 0.92, b2) * 0.85);
  col = mix(col, COL4, smoothstep(0.62, 1.0, 1.0 - b1) * 0.42 * (0.6 + b2));
  col *= 1.0 + 0.20 * b3 + 0.30 * n * (0.3 + 0.7 * P_TURB);
  col = mix(col, COL3 * 1.04, smoothstep(0.80, 1.0, eddy) * 0.30 * P_TURB * shear);
  col = mix(col, COL4 * (0.95 + 0.55 * n), storm * 0.86); col = mix(col, COL3, collar * 0.42);
  col *= 1.0 + 0.34 * curl * P_TURB * (0.45 + 0.55 * shear); col = mix(col, COL3, wake * smoothstep(0.05, 0.5, n) * 0.5);
  // Blue-grey festoons trail from the equatorial belt edge
  float fy = q.z - 0.105, ca = cos(fy * 9.0), sa = sin(fy * 9.0); vec2 fl = vec2(ca * q.x - sa * q.y, sa * q.x + ca * q.y);
  col = mix(col, vec3(0.27, 0.31, 0.35), smoothstep(0.10, 0.52, noise3(vec3(fl * 6.5, q.z * 9.0)) + 0.35 * n) * exp(-sq(fy * 17.0)) * 0.62 * P_TURB);
  // Small ovals ("string of pearls")
  for (int i = 0; i < 9; i++) {
    vec3 h = hash33(ivec3(i, int(SEED), 41)); float lo = h.x * 2.0 * PI, lb = (h.y - 0.5) * 1.5;
    vec3 k = vec3(cos(lb) * cos(lo), cos(lb) * sin(lo), sin(lb)); float r = mix(0.012, 0.035, h.z);
    float o = length((q - k) * vec3(1, 1, 1.7)) / r;
    col = mix(col, COL3 * 1.03, smoothstep(1.0, 0.5, o) * 0.75 * P_TURB); col *= 1.0 - 0.22 * exp(-sq((o - 1.25) * 3.0)) * P_TURB;
  }
  float pole = smoothstep(0.80, 0.97, abs(p.z)); col = mix(col, col * vec3(0.74, 0.80, 0.86), pole * 0.7);
  hgt = n; return max(col, vec3(0.005));
}
#endif

vec3 lightning(vec3 p, float nightW) {
  vec3 q = p * 9.0; ivec3 c = ivec3(floor(q)); float t = TIME * 1.4; vec3 h = hash33(c + ivec3(0, 0, int(floor(t)) * 7));
  if (h.x > 0.035) return vec3(0.0);
  float fl = exp(-fract(t) * 9.0) * step(0.25, fract(sin(floor(TIME * 24.0)) * 43758.5));
  return vec3(0.55, 0.65, 1.0) * exp(-dot(fract(q) - 0.5, fract(q) - 0.5) * 22.0) * fl * 1.6 * nightW * P_LIGHTNING;
}

void main() {
  vec3 rd = viewRay(gl_FragCoord.xy);
  float dc = length(CENTER);
  float t0, t1; bool hit = hitSphere(CENTER, rd, 1.0, t0, t1) && t0 > 0.0;
  float b = dot(CENTER, rd); vec3 perp = CENTER - rd * b; float imp = length(perp);
  float pix = PXANG * max(b, 1e-3);
  float cover = b > 0.0 ? sat((1.0 - imp) / pix + 0.5) : 0.0;     // analytic limb antialiasing
  if (!hit && cover > 0.0) { t0 = b; hit = true; }
  vec3 col = vec3(0.0); float alpha = 0.0; float tg = 1e9;
  vec3 V = -rd;
#ifdef GROUND
  vec4 ga = texelFetch(gATex, ivec2(gl_FragCoord.xy), 0), gb = texelFetch(gBTex, ivec2(gl_FragCoord.xy), 0), gc = texelFetch(gCTex, ivec2(gl_FragCoord.xy), 0);
  hit = ga.w > 0.0; cover = hit ? 1.0 : 0.0; if (hit) t0 = ga.w / (RADIUS_KM * 1000.0);
  float over = CAM_KM > 0.0 ? smoothstep(4.0, 11.0, CAM_KM) : 0.0;              // above the cloud sheet or below it
#endif
  if (hit && cover > 0.0) {
    vec3 P = normalize(rd * t0 - CENTER); vec3 p = toBody(P);
    float nv = max(dot(P, V), 0.03);
    float foot = PXANG * t0 / sqrt(nv) ; tg = t0;
    float mu = dot(P, SUN); vec3 T = sunTransmit(1.0, mu);
    float ecl = eclipse(P, SUN); float rs = ringShadow(P, SUN);
    vec3 sun = SUN_C * SUN_I * T * ecl * rs;
    vec3 sun2 = SUN2_C * SUN2_I * sunTransmit(1.0, dot(P, SUN2));
    float nightW = smoothstep(0.02, -0.14, mu) * (SUN2_I > 0.0 ? smoothstep(0.02, -0.14, dot(P, SUN2)) : 1.0);
#ifdef GAS
    float ph = TIME * 0.0045, f1 = fract(ph), f2 = fract(ph + 0.5); float h1, h2;
    vec3 alb = mix(gasLayer(p, f1 - 0.5, foot, h1), gasLayer(p, f2 - 0.5, foot, h2), abs(f1 * 2.0 - 1.0));
    float wrap = sat(mu * 0.96 + 0.04); float lim = pw(nv, 0.28);
    col = alb * wrap * (0.55 + 0.45 * lim) * sun + alb * sat(dot(P, SUN2)) * sun2;
    float sp = abs(p.z);
    if (P_AURORA > 0.0) { float oval = exp(-sq((sp - 0.955) * 48.0)) * (0.4 + 0.9 * sat(noise3(p * 14.0 + TIME * 0.12) + 0.4)); col += vec3(0.32, 0.35, 0.95) * oval * nightW * 0.16 * P_AURORA; }
    if (P_LIGHTNING > 0.0) col += lightning(p, nightW) * 0.35;
#else
    Surf s = surface(p, foot, nightW);
    vec3 N = toWorld(s.nrm);
#ifdef GROUND
    float far_ = max(smoothstep(1200.0, 9000.0, ga.w), 1.0 - G_FADE), fm = PXANG * ga.w / sqrt(max(dot(gb.xyz, V), 0.04)); vec3 Ng = normalize(gb.xyz), lampN = Ng; bool sea = false;
#ifdef TERRA
    sea = s.h <= 0.0; if (!sea) N = normalize(mix(P, N, 0.45));                  // the globe's relief is exaggerated for the view from space
#endif
    if (sea) {
      vec4 wv = fbmd(vec3(ga.xy * 0.05, TIME * 0.12), 1.0, 7, 0.55, fm * 0.05); N = normalize(P - (EAST * wv.x + NORTH * wv.y) * 0.05 * (1.0 - far_)); s.rough = mix(0.16, s.rough, far_);
    } else {
      N = normalize(mix(Ng, N, far_));
      if (far_ < 1.0) {                    // grain that is finer than the mesh: hummocks, small pits, grit
        float w0 = 1.0 - far_; vec3 q = vec3(ga.xy, ga.z);
        vec4 m1 = fbmd(q, 0.35, 10, 0.56, fm), m2 = fbmd(q + 91.0, 0.021, 5, 0.55, fm); vec3 g = m1.xyz * 0.050 + m2.xyz * 0.10;
#ifdef ROCKY
        if (ga.w < 160.0 && P_CRATER > 0.05) for (int i = 0; i < 3; i++) { float fr1, f = 0.33 * pw(2.3, float(i)), wg = sat(1.7 - fm * f * 7.0); if (wg > 0.0) g += craterLayer(vec3(ga.xy, 0.0), f, 0.36 * P_CRATER, float(i) * 9.0, fr1).xyz * wg * 0.42; }
        if (P_DUNES > 0.0) { float rp = ga.x * 2.4 + 2.2 * noise3(vec3(ga.xy * 0.09, 1.0)) + 0.5 * m1.w, wr = sat(1.4 - fm * 5.0) * smoothstep(-0.25, 0.25, noise3(vec3(ga.xy * 0.017, 6.0))) * P_DUNES; g.x += cos(rp * 3.1) * 0.20 * wr; }
#endif
        N = normalize(N - (EAST * g.x + NORTH * g.y + UPV * g.z * 0.3) * w0);
        float grit = noise3(q * 9.0) * sat(1.5 - fm * 18.0) + 0.7 * noise3(q * 31.0) * sat(1.5 - fm * 62.0);
        s.alb *= 1.0 + w0 * (0.30 * m1.w + 0.34 * m2.w + 0.22 * grit); s.alb *= 1.0 - 0.45 * w0 * smoothstep(0.42, 0.62, noise3(q * 5.3) + 0.25 * m1.w) * sat(1.5 - fm * 11.0);
        if (gc.w > 0.5) {                  // wheel tracks: pressed, darker, with the cleats' print
          float e = 1.0 - smoothstep(0.80, 1.0, abs(gc.x)), ck = abs(fract(gc.y * 8.3 + abs(gc.x) * 0.45) - 0.5) * 2.0, pr = mix(0.5, smoothstep(0.25, 0.55, ck), sat(1.5 - fm * 14.0));
          s.alb *= 1.0 - e * (0.20 + 0.26 * pr); N = normalize(N + (EAST * 0.6 + NORTH * 0.8) * (pr - 0.5) * 0.22 * e);
        }
      }
    }
    lampN = N; sun *= mix(gb.w * craftShadow(rd * ga.w, Ng), 1.0, 1.0 - G_FADE);
#endif
    float nl = dot(N, SUN);
    // Airless regolith is flat-lit (Lommel-Seeliger); vegetated/ocean surfaces are Lambertian.
    float nlc = sat(nl) * smoothstep(-0.03, 0.05, mu + 0.02 * float(ATM_ON < 0.5));
    float dif = ATM_ON > 0.5 ? nlc : nlc * mix(1.0, 1.55 / (1.0 + max(dot(N, V), 0.0) / max(nlc, 0.05)), 0.55);
    vec3 skyAmb = ATM_ON > 0.5 ? RAY_B * ATM_H * 0.30 * smoothstep(-0.16, 0.35, mu) * SUN_C * SUN_I * ecl : vec3(0.0);
    vec3 cld = vec3(0.0); float cd = 0.0, shad = 1.0;
#ifdef TERRA
    if (P_CLOUD > 0.0) {
      cd = cloudDensity(p, foot, octs(10));
      vec3 sb = toBody(SUN);
      float cs = cloudDensity(normalize(p + sb * 0.010), max(foot, 0.004), 6);
      shad = 1.0 - 0.62 * smoothstep(0.08, 0.7, cs) * smoothstep(0.0, 0.15, mu);
      float thick = smoothstep(0.02, 0.85, cd);
      float relief = sat(1.0 + 1.5 * (cd - cs) - 0.18 * cd);
      cld = vec3(0.86, 0.875, 0.89) * (sat(mu * 0.92 + 0.05) * relief * sun + skyAmb * 1.3 + sat(dot(P, SUN2)) * sun2);
      cd = thick * 0.95;
#ifdef GROUND
      cd *= over; shad = mix(1.0, shad, 0.85);
#endif
    }
#endif
    col = s.alb * (dif * sun * shad + skyAmb + sat(dot(N, SUN2)) * sun2);
    if (nl > 0.0) { vec3 H = normalize(V + SUN); float F = s.spec + (1.0 - s.spec) * pw(1.0 - sat(dot(V, H)), 5.0);
      col += min(ggxSpec(N, V, SUN, s.rough), 60.0) * F * sat(nl) * sun * shad * 0.9; }
#ifdef GROUND
    if (bd.d[32].w > 0.0) {                // lamps of the craft
      vec3 l = bd.d[32].xyz - rd * ga.w; float d2 = dot(l, l); l /= sqrt(d2); float c0 = bd.d[33].w;
      col += s.alb * vec3(1.0, 0.93, 0.82) * 26.0 * bd.d[32].w * smoothstep(c0, c0 + 0.17, dot(-l, bd.d[33].xyz)) * sat(dot(lampN, l) * 0.8 + 0.2) / (6.0 + d2);
    }
#endif
    col += s.emit * (0.25 + 0.75 * (1.0 - cd));
#ifdef TERRA
    col = mix(col, cld, cd);
    if (P_LIGHTNING > 0.0) col += lightning(p, nightW) * cd * 0.6;
#else
    if (P_HAZE > 0.0) {
#ifdef GROUND
      float hk = smoothstep(30.0, 140.0, CAM_KM);
#else
      const float hk = 1.0;
#endif
      float hz = 0.5 + 0.5 * noise3(vec3(p.xy * 0.7, p.z * 6.0) + SEED) + 0.10 * p.z, thin = fbm(p * vec3(1.0, 1.0, 2.5) + SEED + vec3(DAYS * 0.01, 0.0, 0.0), 2.2, 6, 0.55, foot);
      vec3 deck = mix(vec3(0.66, 0.37, 0.115), vec3(0.80, 0.52, 0.21), sat(hz)) * (1.0 + 0.10 * thin);
      deck = mix(deck, vec3(0.42, 0.22, 0.09), 0.6 * smoothstep(0.72, 0.92, p.z));                 // darker polar hood
      col = mix(col, deck * sat(mu * 0.90 + 0.10) * (0.62 + 0.38 * pw(nv, 0.4)) * sun, hk * P_HAZE * (0.90 + 0.06 * smoothstep(0.2, -0.2, thin)));
    }
    if (ATM_ON > 0.5 && P_CLOUD > 0.0) {   // volcanic ash
      float ash = smoothstep(0.02, 0.5, fbm(p * vec3(1, 1, 2.2) + SEED + vec3(DAYS * .02, 0, 0), 2.3, octs(8), 0.6, foot) + 0.25 * P_CLOUD - 0.05) * P_CLOUD;
#ifdef GROUND
      ash *= over;
#endif
      col = mix(col, vec3(0.23, 0.18, 0.13) * (sat(mu) * sun + skyAmb), ash * 0.75);
    }
#endif
#endif
    alpha = cover; col *= cover;
  }
  // Atmosphere integral along the view ray
  if (ATM_ON > 0.5) {
    float a0, a1;
    if (hitSphere(CENTER, rd, 1.0 + ATM_TOP, a0, a1)) {
      a0 = max(a0, 0.0); float end = (cover > 0.5) ? min(a1, tg) : a1;
      int n = ATMO_STEPS; vec3 T = vec3(1.0), L = vec3(0.0);
      float cS = dot(rd, SUN), pr = phaseR(cS) * 4.0 * PI, pm = phaseM(cS, MIE_G) * 4.0 * PI;
      float cS2 = dot(rd, SUN2), pr2 = phaseR(cS2) * 4.0 * PI, pm2 = phaseM(cS2, MIE_G) * 4.0 * PI;
      float mid = clamp(b, a0, end);
      for (int i = 0; i < n; i++) {
        // Samples concentrate around the densest point of the path.
        float u0 = float(i) / float(n), u1 = float(i + 1) / float(n);
        float s0, s1;
        if (cover > 0.5) { s0 = mix(a0, end, 1.0 - pw(max(1.0 - u0, 0.0), 1.7)); s1 = mix(a0, end, 1.0 - pw(max(1.0 - u1, 0.0), 1.7)); }
        else { float k0 = u0 * 2.0 - 1.0, k1 = u1 * 2.0 - 1.0; k0 *= abs(k0); k1 *= abs(k1);
          s0 = mid + (k0 < 0.0 ? k0 * (mid - a0) : k0 * (end - mid)); s1 = mid + (k1 < 0.0 ? k1 * (mid - a0) : k1 * (end - mid)); }
        float ds = s1 - s0; vec3 q = rd * (0.5 * (s0 + s1)) - CENTER; float r = length(q), h = max(r - 1.0, 0.0);
        float dR = exp(-h / ATM_H), dM = exp(-h / (ATM_H * MIE_SCALE));
        vec3 bR = RAY_B * dR, bM = MIE_B * dM; vec3 ext = (bR + bM * 1.1) * ds;
        vec3 Ti = exp(-ext); vec3 w = (1.0 - Ti) / max(bR + bM * 1.1, vec3(1e-9));
        float m1 = dot(q, SUN) / r;
        vec3 S = SUN_C * SUN_I * sunTransmit(r, m1) * eclipse(q, SUN) * ringShadow(q, SUN);
        // A small isotropic term stands in for multiple scattering, which keeps twilight blue.
        L += T * w * (bR * pr + bM * pm + (bR + bM) * 0.16 * smoothstep(-0.25, 0.1, m1)) * S * 0.25;
        if (SUN2_I > 0.0) L += T * w * (bR * pr2 + bM * pm2) * SUN2_C * SUN2_I * sunTransmit(r, dot(q, SUN2) / r) * 0.25;
        T *= Ti;
      }
      float ta = dot(T, vec3(0.3333));
      col = col * T + L; alpha = 1.0 - (1.0 - alpha) * ta;
#ifdef GROUND
      if (!hit && over < 1.0) {              // sky seen from below: cloud sheet overhead, daylight hides the stars
        float day = dot(L, vec3(0.3333)); alpha = max(alpha, sat(day * 9.0));
#ifdef TERRA
        float c0, c1; if (P_CLOUD > 0.0 && dot(rd, UPV) > 0.01 && hitSphere(CENTER, rd, 1.0 + 7.0 / RADIUS_KM, c0, c1)) {
          vec3 Pc = normalize(rd * c1 - CENTER), pc = toBody(Pc); float fc = PXANG * c1 / max(dot(rd, Pc), 0.05), dn = cloudDensity(pc, fc, octs(12)), mc = dot(Pc, SUN), up_ = cloudDensity(normalize(pc + toBody(SUN) * 0.0012), max(fc, 0.0006), 8);
          float a = smoothstep(0.03, 0.70, dn) * 0.94 * (1.0 - over) * smoothstep(0.010, 0.10, dot(rd, UPV)); vec3 lit = SUN_C * SUN_I * sunTransmit(1.0 + 7.0 / RADIUS_KM, mc) * smoothstep(-0.05, 0.12, mc);
          vec3 cc = lit * (0.30 * exp(-1.6 * dn) + 0.20 + 0.55 * exp(-3.0 * up_) * (0.35 + phaseM(dot(rd, SUN), 0.62) * 2.2)) * 0.62 + L * 0.35; vec3 vis = mix(vec3(1.0), T, 0.75);
          col = mix(col, cc * vis + L * (1.0 - vis), a); alpha = max(alpha, a);
        }
#endif
      }
#endif
#ifndef GAS
      if (P_AURORA > 0.0 && cover < 0.5) { vec3 q = toBody(normalize(rd * mid - CENTER)); float ov = exp(-sq((abs(q.z) - 0.93) * 26.0));
        col += vec3(0.10, 0.55, 0.28) * ov * exp(-sq((imp - 1.0) / ATM_TOP - 0.7) * 9.0) * sat(0.3 + noise3(q * 26.0 + TIME * 0.1)) * 0.10 * P_AURORA; }
#endif
    }
  }
#ifdef ROCKY
  if (P_SULF > 0.0 && cover < 0.99) {        // umbrella plumes of sulphur dioxide standing on the limb
    vec3 q = rd * b - CENTER; float hgt = imp - 1.0; vec3 qn = toBody(normalize(q)); float pl = 0.0;
    for (int i = 0; i < 9; i++) {
      vec3 c = normalize(hash33(ivec3(i, int(SEED), 63)) * 2.0 - 1.0); c.z *= 0.6; c = normalize(c);
      float sz = mix(0.055, 0.125, hash33(ivec3(i, 5, 63)).y), a = length(qn - c) / sz, y = max(hgt, 0.0) / sz; if (a > 1.3) continue;
      float rr = sqrt(a * a + y * y); pl += (0.55 * exp(-sq((rr - 0.86) * 6.0)) + 0.28 * smoothstep(1.0, 0.2, rr) + 0.9 * exp(-sq(a * 9.0)) * smoothstep(0.95, 0.1, y)) * smoothstep(1.3, 0.9, a);
    }
    pl *= step(0.0, hgt); col += vec3(0.62, 0.72, 0.95) * pl * (0.055 + 0.30 * phaseM(dot(rd, SUN), 0.6)) * SUN_I * P_SULF; alpha = max(alpha, pl * 0.08);
  }
#endif
  if (P_CRYO > 0.0 && cover < 0.99) {        // south-polar cryovolcanic plumes, forward scattering
    vec3 q = toBody(rd * b - CENTER); float hgt = imp - 1.0; vec3 qn = normalize(q);
    float pl = smoothstep(-0.88, -0.97, qn.z) * exp(-hgt * 11.0) * (0.45 + 0.8 * sat(noise3(vec3(qn.xy * 46.0, 1.0)) + 0.15)) * step(0.0, hgt);
    float g = 0.05 + 0.55 * phaseM(dot(rd, SUN), 0.72);
    col += vec3(0.82, 0.90, 1.0) * pl * g * SUN_I * P_CRYO * 0.5; alpha = max(alpha, pl * 0.1);
  }
  // Rings: composited in front of or behind the globe by depth.
  if (RING_ON > 0.5) {
    vec3 n = spinAxis(); float dn = dot(rd, n);
    float t = dot(CENTER, n) / (abs(dn) < 1e-5 ? 1e-5 : dn);
    if (t > 0.0) {
      vec3 q = rd * t - CENTER; float r = length(q), od = ringProfile(r);
      if (od > 0.0) {
        float mu0 = abs(dot(SUN, n)), muv = max(abs(dn), 0.03);
        float near = smoothstep(2.0, 260.0, t * RADIUS_KM); float gn = noise3(q * 5200.0) * 0.6 + noise3(q * 1700.0) * 0.5;
        od *= mix(1.0, 0.55 + 1.3 * sat(0.5 + gn), smoothstep(2500.0, 200.0, t * RADIUS_KM)); float a = (1.0 - exp(-2.1 * od / muv)) * near;
        bool lit = dot(SUN, n) * dn < 0.0;                        // camera on the sunlit face?
        float c = dot(rd, SUN); float ph = 0.55 + 0.45 * sat(-c) + 1.5 * phaseM(c, 0.80);
        float through = exp(-1.5 * od / max(mu0, 0.10));
        float br = lit ? (1.0 - 0.18 * through) * ph : (0.12 + 0.9 * through) * ph * 0.62;
        float x = (r - RING_IN) / (RING_OUT - RING_IN);
        vec3 rc = RING_C * mix(vec3(0.72, 0.68, 0.64), vec3(1.05, 1.0, 0.95), sat(od * 1.3)) * (0.92 + 0.15 * noise3(vec3(x * 37.0, 3.0, SEED)));
        float shade = sphereShadow(q, SUN, vec3(0.0), 1.0, SUN_ANG);
        vec3 shine = 0.018 * COL1 * SUN_I;
        vec3 R = rc * (br * sqrt(max(mu0, 0.06)) * shade * SUN_C * SUN_I * 1.15 + shine) * a;
        bool behind = cover > 0.5 && t > tg;
        if (!behind) {
          if (t < (tg < 1e8 ? tg : b)) { col = R + col * (1.0 - a); alpha = a + alpha * (1.0 - a); }
          else { col = col + R * (1.0 - alpha); alpha = alpha + a * (1.0 - alpha); }
        }
      }
    }
  }
  fragColor = vec4(max(col, vec3(0.0)), sat(alpha));
}
