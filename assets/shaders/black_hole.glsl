// Schwarzschild black hole: null geodesics integrated per pixel. Units: r_s = 1.
#define CENTER bd.d[0].xyz
#define DISK_IN bd.d[4].x
#define DISK_OUT bd.d[4].y
#define DISK_T bd.d[4].z
#define JETS bd.d[4].w
#define DISK_GAIN bd.d[5].x
float lod(float freq, float foot) { return sat(1.6 - foot * freq * 2.2); }
vec3 toBody(vec3 v) { return vec3(dot(bd.d[1].xyz, v), dot(bd.d[2].xyz, v), dot(bd.d[3].xyz, v)); }
vec3 toWorld(vec3 v) { return bd.d[1].xyz * v.x + bd.d[2].xyz * v.y + bd.d[3].xyz * v.z; }

// Sky behind the hole in a bent direction, with the companion star's disc in it. Because the star is found by the
// bent ray, its arcs, second image and Einstein ring need no special handling.
vec3 behind(vec3 w) {
  vec3 c = textureLod(skyTex, equirectFromDir(w), 0.0).rgb * SKY_GAIN; float R = bd.d[6].w;
  if (R > 0.0) {
    float s = length(cross(w, bd.d[6].xyz)); float x = s / sin(R);
    if (dot(w, bd.d[6].xyz) > 0.0 && x < 1.3) {
      float edge = max(PXANG / R, 0.01), mu = sqrt(max(1.0 - x * x, 0.0004));
      vec3 hot = pw(blackbody(bd.d[7].w * 0.97), vec3(1.7));
      c += mix(bd.d[7].xyz, hot, 0.85) * pw(vec3(mu), vec3(0.42, 0.56, 0.78)) * 42.0 * smoothstep(1.0 + 0.5 * edge, 1.0 - 0.5 * edge, x);
    }
  }
  return c;
}

vec4 diskSample(vec3 p, vec3 ray, float foot) {      // premultiplied emission, opacity
  float r = length(p.xy); if (r < DISK_IN || r > DISK_OUT) return vec4(0.0);
  float x = DISK_IN / r; float om = sqrt(0.5 / (r * r * r));       // Keplerian rate, c = r_s = 1
  // Shearing noise with two cross-faded phases so spirals never wind to infinity.
  float ph = atan(p.y, p.x), T = TIME * 0.9, per = 26.0; float n = 0.0;
  for (int k = 0; k < 2; k++) {
    float f = fract(T / per + 0.5 * float(k)); float a = ph - om * 55.0 * (f - 0.5) * per * 0.30;
    vec3 q = vec3(cos(a) * r, sin(a) * r, float(k) * 9.0 + floor(T / per + 0.5 * float(k)) * 5.0);
    // Detail finer than a pixel fades out instead of turning into noise.
    float s = 0.62 * lod(0.55, foot) * noise3(q * vec3(0.55, 0.55, 1.0)) + 0.45 * lod(1.6, foot) * noise3(q * vec3(1.6, 1.6, 1.0) + 7.0) + 0.30 * lod(4.3, foot) * noise3(q * vec3(4.3, 4.3, 1.0) + 3.0) + 0.18 * lod(10.0, foot) * noise3(q * vec3(10.0, 10.0, 1.0));
    n += s * (1.0 - abs(f * 2.0 - 1.0));
  }
  float rings = 0.40 * lod(3.1, foot) * noise3(vec3(r * 3.1, 1.0, 5.0)) + 0.26 * lod(9.0, foot) * noise3(vec3(r * 9.0, 2.0, 5.0)) + 0.14 * lod(27.0, foot) * noise3(vec3(r * 27.0, 3.0, 5.0));
  float dens = sat(0.72 + 1.15 * n + 0.8 * rings);
  float edge = smoothstep(DISK_IN, DISK_IN * 1.12, r) * pw(1.0 - smoothstep(DISK_OUT * 0.30, DISK_OUT, r), 1.3);
  // Doppler and gravitational shift; ray points from the camera, so photons travel along -ray.
  float beta = sqrt(0.5 / max(r - 1.0, 0.3)); vec3 v = vec3(-p.y, p.x, 0.0) / r * beta;
  float g = sqrt(max(1.0 - 1.0 / r, 0.0)) * sqrt(1.0 - beta * beta) / (1.0 + dot(v, normalize(ray)));
  float temp = DISK_T * pw(x, 0.75) * pw(max(1.0 - sqrt(x) * 0.985, 0.0), 0.25) * 1.9;
  float emis = pw(x, 1.75) * 8.0 * pw(max(1.0 - sqrt(x) * 0.96, 0.0), 0.5);
  vec3 c = blackbody(temp * g) * emis * g * g * g * (0.18 + 1.25 * dens * dens) * edge * DISK_GAIN;
  float al = sat(edge * (0.30 + 0.85 * dens));
  return vec4(c * al, al);
}
vec4 trace(vec2 frag, float jit) {
  vec3 rd = viewRay(frag); vec3 cam = toBody(-CENTER), d = toBody(rd);
  float D = length(cam); float mu = dot(d, -cam / D); vec3 bv = cam - d * dot(cam, d); float b = length(bv);
  vec3 col = vec3(0.0); float T = 1.0; bool fell = false; vec3 outd = d;
  if (b > 34.0) {
    // Weak field: deflection for a finite-distance observer, plus the second-order term.
    float al = (1.0 + mu) / b * (1.0 + 1.4726 / b) ; outd = normalize(d - bv / b * tan(al));
    if (mu < 0.0 && b > DISK_OUT * 3.0) { if (al < 2e-4) return vec4(behind(rd), 1.0); }
  } else {
    vec3 p = cam, v = d; float h2 = dot(cross(p, v), cross(p, v)); float jet = 0.0;
    float esc = max(D * 1.2, 90.0);
    for (int i = 0; i < BH_STEPS; i++) {
      float r2 = dot(p, p), r = sqrt(r2);
      if (r < 1.0) { fell = true; break; }
      if (r > esc && dot(p, v) > 0.0) break;
      float st = clamp(0.135 * r * (r < 6.0 ? 0.42 + 0.10 * r : 1.0), 0.018, 1e4);
      if (abs(p.z) < 2.0 && r < DISK_OUT * 1.4) st = min(st, max(0.22 * abs(p.z) + 0.06 * r, 0.05));
      if (i == 0) st *= 0.5 + 0.5 * jit;
      // Velocity Verlet on x'' = -1.5 h^2 x / r^5
      vec3 a = -1.5 * h2 * p / (r2 * r2 * r); vec3 pn = p + v * st + 0.5 * a * st * st;
      float rn2 = dot(pn, pn), rn = sqrt(rn2); vec3 an = -1.5 * h2 * pn / (rn2 * rn2 * rn); vec3 vn = v + 0.5 * (a + an) * st;
      if (p.z * pn.z < 0.0) { float f = p.z / (p.z - pn.z); vec3 rv = mix(v, vn, f); vec4 s = diskSample(mix(p, pn, f), rv, PXANG * D / max(sqrt(abs(rv.z) / length(rv)), 0.12)); col += T * s.rgb; T *= 1.0 - s.a; }
      // Thin hot corona hugging the disk, and optional polar outflow
      if (rn < DISK_OUT * 1.3) {
        float rc = length(pn.xy), hh = 0.05 * rc + 0.03; float glow = exp(-pn.z * pn.z / (hh * hh)) * smoothstep(DISK_IN * 0.85, DISK_IN * 1.3, rc) * smoothstep(DISK_OUT, DISK_OUT * 0.3, rc);
        col += T * blackbody(DISK_T) * glow * st * 0.020 * pw(DISK_IN / rc, 1.6) * DISK_GAIN;
      }
      if (JETS > 0.0 && abs(pn.z) > 1.4) { float w = 0.16 * abs(pn.z) + 0.25; float q = length(pn.xy) / w;
        jet += T * st * exp(-q * q * 2.2) * exp(-abs(pn.z) * 0.075) * (0.55 + 0.7 * noise3(vec3(pn.xy * 1.3, abs(pn.z) * 0.55 - TIME * 1.6))); }
      p = pn; v = vn; if (T < 0.01) break;
    }
    col += vec3(0.30, 0.46, 1.0) * jet * 0.010 * JETS * DISK_GAIN;
    outd = normalize(v);
  }
  if (!fell && T > 0.0) { vec3 w = toWorld(outd); col += T * behind(w); }
  return vec4(col, 1.0);
}
void main() {
  // The photon ring is thinner than a pixel: supersample rays near the critical impact parameter.
  vec3 rd = viewRay(gl_FragCoord.xy); float b = length(CENTER - rd * dot(CENTER, rd)); float px = PXANG * length(CENTER);
  if (dot(rd, CENTER) > 0.0 && b > 2.2 - px && b < 3.6 + px) {
    vec4 s = vec4(0.0); const vec2 o[6] = vec2[6](vec2(-0.33, -0.17), vec2(0.0, -0.42), vec2(0.33, -0.08), vec2(-0.25, 0.25), vec2(0.08, 0.08), vec2(0.25, 0.42));
    for (int i = 0; i < 6; i++) { vec4 c = trace(gl_FragCoord.xy + o[i], (float(i) + 0.5) / 6.0); s += min(c, vec4(30.0)); }
    fragColor = s / 6.0;
  } else fragColor = trace(gl_FragCoord.xy, 0.5);
}
