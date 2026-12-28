// Stars at any range: resolved photosphere with granulation, spots, corona, loops and glare.
#define CENTER bd.d[0].xyz
#define TEMP bd.d[4].x
#define ACTIVITY bd.d[4].y
#define RADIANCE bd.d[4].z
#define GLARE bd.d[4].w
#define SCOL bd.d[5].xyz
#define SEED bd.d[1].w
vec3 toBody(vec3 v) { return vec3(dot(bd.d[1].xyz, v), dot(bd.d[2].xyz, v), dot(bd.d[3].xyz, v)); }

vec2 cells(vec3 p) {        // F1, F2 of 3-D Worley noise
  ivec3 b = ivec3(floor(p)); vec3 f = fract(p); vec2 r = vec2(9.0);
  for (int i = 0; i < 27; i++) { ivec3 g = ivec3(i % 3, (i / 3) % 3, i / 9) - 1; vec3 v = vec3(g) + hash33(b + g) - f; float d = dot(v, v);
    if (d < r.x) { r.y = r.x; r.x = d; } else if (d < r.y) r.y = d; }
  return sqrt(r);
}
void main() {
  vec3 rd = viewRay(gl_FragCoord.xy); float D = length(CENTER); vec3 cd = CENTER / D;
  float b = dot(CENTER, rd), imp = length(CENTER - rd * b); float pix = PXANG * max(b, 1e-3);
  float angR = 1.0 / D; float th = b > 0.0 ? asin(min(1.0, length(cross(rd, cd)))) : 3.0;
  vec3 col = vec3(0.0); float alpha = 0.0;
  float cover = b > 0.0 ? sat((1.0 - imp) / pix + 0.5) : 0.0;
  float t = TIME * 0.02;
  if (cover > 0.0 && bd.d[6].x < 0.5) {
    float t0, t1; hitSphere(CENTER, rd, 1.0, t0, t1); if (t0 <= 0.0) t0 = b;
    vec3 P = normalize(rd * t0 - CENTER), p = toBody(P); float mu = max(dot(P, -rd), 0.02);
    float foot = PXANG * t0 / sqrt(mu); float I = 1.0;
    if (foot < 0.05) {
      vec3 q = p + 0.012 * vec3(noise3(p * 16.0 + t), noise3(p * 16.0 + t + 9.0), noise3(p * 16.0 - t + 21.0));
      float sg = fbm(q + SEED + t * 0.05, 9.0, 5, 0.55, foot);                 // supergranulation
      float w1 = sat(1.4 - foot * 55.0), w2 = sat(1.4 - foot * 190.0), gr = 0.0;
      if (w1 > 0.0) { vec2 c = cells(q * 42.0 + vec3(0, 0, t * 1.3)); gr += w1 * 0.30 * (smoothstep(0.0, 0.32, c.y - c.x) - 0.6); }
      if (w2 > 0.0) { vec2 c = cells(q * 150.0 + vec3(0, 0, t * 3.0)); gr += w2 * 0.26 * (smoothstep(0.0, 0.30, c.y - c.x) - 0.6); }
      I += 0.38 * sg + gr;
      // Active regions: bipolar spot pairs with umbra, penumbra and surrounding faculae
      for (int i = 0; i < 12; i++) {
        vec3 h = hash33(ivec3(i, int(SEED), 3)); if (h.x > 0.25 + 0.75 * ACTIVITY) continue;
        float la = (h.y > 0.5 ? 1.0 : -1.0) * mix(0.10, 0.52, fract(h.y * 7.0)), lo = h.z * 6.2832;
        for (int k = 0; k < 2; k++) {
          float lo2 = lo + float(k) * 0.10; vec3 c = vec3(cos(la) * cos(lo2), cos(la) * sin(lo2), sin(la + 0.02 * float(k)));
          float r = mix(0.018, 0.055, h.x) * (k == 0 ? 1.0 : 0.65);
          float d = length(q - c) / r * (1.0 + 0.45 * noise3(q * 0.9 / r + 4.0));
          float fib = 0.12 * noise3(vec3(atan(dot(q - c, vec3(0, 0, 1)), dot(q - c, vec3(-sin(lo2), cos(lo2), 0))) * 9.0, d * 1.5, float(i)));
          I *= mix(1.0, 0.60 + fib, smoothstep(1.05, 0.88, d)); I *= mix(1.0, 0.22, smoothstep(0.55, 0.40, d));
          I += 0.16 * exp(-sq(d - 1.6) * 1.2) * sat(noise3(q * 60.0) + 0.4) * (1.2 - mu);
        }
      }
    }
    vec3 ld = pw(vec3(mu), vec3(0.42, 0.56, 0.78));       // wavelength-dependent limb darkening
    vec3 hot = pw(blackbody(TEMP * (0.80 + 0.17 * I)), vec3(1.7));
    col = mix(SCOL, hot, 0.85) * ld * max(I, 0.02) * RADIANCE; alpha = cover; col *= cover;
  }
  if (cover < 1.0 && imp < 7.0 && b > 0.0) {
    float hgt = max(imp - 1.0, 0.0); vec3 qn = normalize(rd * b - CENTER); vec3 q = toBody(qn);
    float res = sat(2.0 - pix * 6.0);
    vec3 tang = normalize(cross(cd, vec3(0.13, 0.31, 0.94))), bt = cross(cd, tang); float ang = atan(dot(qn, bt), dot(qn, tang));
    float stream = 0.5 + 0.9 * noise3(vec3(cos(ang) * 2.2, sin(ang) * 2.2, SEED + t * 0.3)) + 0.55 * noise3(vec3(cos(ang) * 7.0, sin(ang) * 7.0, hgt * 0.5 - t));
    stream *= 0.75 + 0.5 * (1.0 - q.z * q.z);
    float cor = (0.055 * exp(-hgt * 5.5) + 0.013 / pw(imp, 4.5)) * mix(1.0, sat(stream) * 1.5, res * sat(hgt * 4.0 + 0.3));
    vec3 c = mix(SCOL, vec3(1.0), 0.45) * cor * RADIANCE * 0.42;
    // Chromosphere, prominences and coronal loops
    c += vec3(1.0, 0.22, 0.10) * exp(-hgt * 160.0) * 0.12 * RADIANCE * res;
    for (int i = 0; i < 7; i++) {
      vec3 h = hash33(ivec3(i, int(SEED), 19)); if (h.x > 0.3 + 0.7 * ACTIVITY) continue;
      float a0 = h.y * 6.2832; float da = abs(mod(ang - a0 + PI, 2.0 * PI) - PI); float w = mix(0.05, 0.13, h.z), ht = mix(0.05, 0.20, h.x) * (0.8 + 0.2 * sin(t * 3.0 + h.y * 9.0));
      if (da > w * 1.7) continue;
      float x = da / w; float wob = 0.10 * noise3(vec3(da * 60.0, hgt * 60.0, t * 4.0 + float(i))) + 0.05 * noise3(vec3(da * 170.0, hgt * 170.0, t * 6.0));
      c += vec3(1.0, 0.24, 0.09) * smoothstep(1.0, 0.2, x) * exp(-hgt / ht * 2.2) * pw(sat(0.5 + 1.5 * noise3(vec3(da * 42.0 + 0.6 * wob, hgt * 26.0 - t * 3.0, float(i) * 7.0)) + 0.6 * noise3(vec3(da * 130.0, hgt * 90.0 - t * 5.0, float(i)))), 3.0) * 0.10 * RADIANCE * res;
      for (int k = 0; k < 3; k++) { float hk = ht * (1.0 - 0.24 * float(k)); float arch = hk * sqrt(max(0.0, 1.0 - x * x)) * (1.0 + wob);
        float dd = abs(hgt - arch); float th2 = 0.0022 + 0.010 * h.z * (k == 0 ? 1.0 : 0.35);
        c += mix(vec3(1.0, 0.26, 0.10), vec3(1.0, 0.75, 0.5), float(k) * 0.4) * exp(-dd * dd / (th2 * th2)) * 0.055 * RADIANCE * res * smoothstep(1.15, 0.9, x) * sat(0.25 + 3.0 * noise3(vec3(da * 95.0, hgt * 75.0, t * 5.0 + float(k)))) ; }
    }
    col += c * (1.0 - cover) * (bd.d[6].x > 0.5 ? bd.d[6].y : 1.0);
  }
  // Optical glare: eye/lens scatter, falls as 1/theta^2. Strength follows received light.
  float g = GLARE * (0.00042 / (th * th + max(angR * angR, 1.2e-5)) + 0.00045 / (th + 0.03));
  vec2 dl = gl_FragCoord.xy; col += SCOL * g * smoothstep(1.1, 0.35, th) * (1.0 - 0.6 * alpha);
  fragColor = vec4(col, alpha);
}
