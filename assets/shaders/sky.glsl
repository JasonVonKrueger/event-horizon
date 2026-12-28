// Deep sky, baked to an equirectangular HDR map: galactic band, dust lanes, distant galaxies.
#define GX fr.d[10].xyz
#define GY fr.d[11].xyz
#define GZ fr.d[12].xyz
void main() {
  vec3 d = dirFromEquirect(gl_FragCoord.xy / RES); vec3 g = vec3(dot(d, GX), dot(d, GY), dot(d, GZ));
  float lat = asin(clamp(g.z, -1.0, 1.0)), lon = atan(g.y, g.x); float cc = 0.5 + 0.5 * cos(lon);
  float foot = PI / RES.y;
  vec3 w = vec3(noise3(g * 2.6), noise3(g * 2.6 + 11.0), noise3(g * 2.6 + 23.0));
  float la = lat + 0.055 * w.x + 0.02 * noise3(g * 7.0);
  float width = mix(0.115, 0.215, pw(cc, 3.0));
  float band = exp(-pw(abs(la) / width, 1.35)) * mix(0.34, 1.0, pw(cc, 1.6));
  float bulge = exp(-(lon * lon * 3.2 + la * la * 13.0)) * 1.15;
  float clouds = fbm(g + 0.14 * w, 4.2, 9, 0.60, foot);
  float light = (band * (0.60 + 0.95 * clouds) + bulge * (0.85 + 0.45 * clouds)); light = max(light, 0.0);
  // Dust: ridged filaments confined near the plane; extinction reddens what it does not hide.
  float r1 = ridged(g + 0.20 * w, 3.1, 9, 0.60, foot).w, r2 = fbm(g + 0.10 * w.yzx + 9.0, 5.3, 9, 0.62, foot);
  float plane = exp(-pw(abs(la + 0.018 + 0.03 * w.y) / 0.085, 1.5));
  float dust = plane * smoothstep(0.22, 1.0, r1 + 0.75 * r2 + 0.10) * 3.3 + exp(-sq(abs(la) / 0.20)) * smoothstep(0.25, 0.9, r2 + 0.45 * r1) * 1.2;
  vec3 ext = exp(-dust * vec3(0.80, 1.06, 1.42));
  vec3 warm = vec3(1.0, 0.80, 0.60), cool = vec3(0.72, 0.82, 1.0);
  vec3 col = mix(cool, warm, sat(0.36 + bulge * 0.9 + 0.35 * noise3(g * 3.0 + 40.0))) * light * ext * 0.030;
  // Unresolved starlight: fine grain that follows the band
  float gr = hash21(gl_FragCoord.xy * 1.37 + 3.1); col *= 0.84 + 0.38 * gr * gr * 1.4;
  col += vec3(0.62, 0.10, 0.12) * pw(sat(fbm(g + 0.2 * w + 3.0, 6.0, 7, 0.6, foot) - 0.22), 1.6) * band * 0.055 * ext;
  // Distant galaxies in a jittered direction grid
  for (int L = 0; L < 2; L++) {
    float s = L == 0 ? 7.0 : 15.0; vec3 q = d * s; ivec3 b = ivec3(floor(q - 0.5));
    for (int i = 0; i < 8; i++) { ivec3 c = b + ivec3(i & 1, (i >> 1) & 1, (i >> 2) & 1); vec3 h = hash33(c + L * 777), k = hash33(c + 333 + L * 777);
      if (h.x > (L == 0 ? 0.10 : 0.16)) continue;
      vec3 o = normalize(vec3(c) + 0.5 + (k - 0.5) * 0.5); vec3 e = d - o; float R = (L == 0 ? 0.0105 : 0.0042) * mix(0.5, 1.3, k.y);
      if (dot(e, e) > R * R * 16.0) continue;
      vec3 t1 = normalize(cross(o, k - 0.37)), t2 = cross(o, t1); float inc = mix(0.22, 1.0, h.y); vec2 u = vec2(dot(e, t1), dot(e, t2) / inc) / R; float rr = length(u);
      float arms = h.z > 0.45 ? 0.55 + 0.45 * cos(2.0 * atan(u.y, u.x) - 5.5 * log(rr + 0.12)) : 1.0;
      float I = exp(-rr * 6.0) * 1.0 + exp(-rr * 2.1) * 0.24 * arms;
      col += mix(vec3(0.80, 0.86, 1.0), vec3(1.0, 0.82, 0.62), exp(-rr * 2.0) * 0.7 + h.z * 0.3) * I * 0.11 * mix(0.35, 1.0, k.x) * exp(-dust); }
  }
  fragColor = vec4(col, 0.0);        // alpha collects the opacity of nebulae drawn on top
}
