// Engine plume volume and warp-ring field glow, evaluated in ship space (metres).
#define ORG bd.d[0].xyz
#define THR bd.d[0].w
#define CHG bd.d[4].x
vec3 toShip(vec3 v) { return vec3(dot(bd.d[1].xyz, v), dot(bd.d[2].xyz, v), dot(bd.d[3].xyz, v)); }
void main() {
  vec3 d = toShip(viewRay(gl_FragCoord.xy)), o = ORG; vec3 c = vec3(0.0); float dither = hash21(gl_FragCoord.xy);
  if (THR > 0.01) for (int e = 0; e < 3; e++) {
    vec3 n = vec3(bd.d[5 + e].xyz); vec3 a = o - n; float L = 15.0 + 26.0 * THR;      // plume axis is -Y
    float dyy = 1.0 - d.y * d.y; float t = -(a.x * d.x + a.z * d.z) / max(dyy, 1e-4); vec3 p = a + d * max(t, 0.0); float s = -p.y;
    for (int i = 0; i < 9; i++) { float tt = t + (float(i) - 4.0 + dither) * 0.75; if (tt < 0.0) continue; vec3 q = a + d * tt; float y = -q.y; if (y < 0.0 || y > L) continue;
      float w = 0.55 + y * 0.085; float r2 = (q.x * q.x + q.z * q.z) / (w * w); float sh = 1.0 + 0.55 * cos(y * 2.6) * exp(-y * 0.22);
      c += mix(vec3(0.42, 0.60, 1.0), vec3(0.72, 0.82, 1.0), exp(-y * 0.5)) * exp(-r2 * 2.4) * exp(-y * 4.2 / L) * sh * 0.16 * THR / (w * w); }
  }
  if (CHG > 0.01) for (int k = 0; k < 2; k++) {     // glow bound to the two warp rings (planes of constant Y)
    float y0 = bd.d[8 + k].x, R = bd.d[8 + k].y; float t = (y0 - o.y) / (abs(d.y) < 1e-3 ? 1e-3 : d.y);
    for (int i = 0; i < 2; i++) { if (i == 1) { float A = d.x * d.x + d.z * d.z; t = -(o.x * d.x + o.z * d.z) / max(A, 1e-4); } if (t < 0.0) continue; vec3 q = o + d * t; float r = length(q.xz) - R, y = q.y - y0; float dd = r * r + y * y;
      float an = atan(q.z, q.x); c += vec3(0.34, 0.62, 1.0) * CHG * CHG * 0.050 / (0.30 + dd) * (0.7 + 0.5 * noise3(vec3(cos(an) * 5.0, sin(an) * 5.0, TIME * 2.2))) * exp(-dd * 0.10); }
  }
  fragColor = vec4(c, 0.0);
}
