// Comet coma, ion tail and dust tail. Units: coma radius = 1.
#define CENTER bd.d[0].xyz
#define ACT bd.d[0].w
#define ANTISUN bd.d[1].xyz
#define TLEN bd.d[1].w
#define LAG bd.d[2].xyz
#define SUNC bd.d[3].xyz
#define NUCLEUS bd.d[3].w
void main() {
  vec3 rd = viewRay(gl_FragCoord.xy); float R = TLEN * 0.62; vec3 mid = CENTER + ANTISUN * TLEN * 0.46; float t0, t1;
  if (ACT <= 0.0 || !hitSphere(mid, rd, R, t0, t1)) { fragColor = vec4(0.0); return; }
  t0 = max(t0, 0.0); float jit = hash21(gl_FragCoord.xy); vec3 L = vec3(0.0);
  vec3 u = normalize(cross(ANTISUN, vec3(0.2, 0.5, 0.84))), w = cross(ANTISUN, u);
  float c = dot(rd, normalize(ANTISUN)); 
  const int N = 40; float ds = (t1 - t0) / float(N);
  for (int i = 0; i < N; i++) {
    vec3 p = rd * (t0 + ds * (float(i) + jit)) - CENTER; float s = dot(p, ANTISUN);
    float a = s / TLEN; if (a < -0.02 || a > 1.0) continue; a = max(a, 0.0);
    vec2 q = vec2(dot(p, u), dot(p, w)); float wi = 0.8 + 0.035 * s;
    float ray = 0.35 + 1.1 * sat(noise3(vec3(normalize(q + 1e-4) * 3.4, a * 3.0 - TIME * 0.05)) + 0.35);
    float ion = exp(-dot(q, q) / (wi * wi)) / wi * ray * (1.0 - a) * (1.0 - a);
    vec3 dp = p - LAG * a * a * TLEN * 0.85; vec2 qd = vec2(dot(dp, u), dot(dp, w)); float wd = 1.0 + 0.16 * s;
    float dst = exp(-dot(qd, qd) / (wd * wd)) / wd * pw(1.0 - a, 1.6) * (0.75 + 0.75 * sat(0.45 + noise3(vec3(normalize(qd + 1e-4) * 2.6, a * 1.5)) + 0.5 * noise3(vec3(normalize(qd + 1e-4) * 8.0, a * 2.0))));
    L += (vec3(0.20, 0.52, 1.0) * ion * 0.20 + SUNC * vec3(1.0, 0.86, 0.66) * dst * 0.34) * ds;
  }
  // Coma: 1/r column density with faint cometocentric jets
  float b = dot(CENTER, rd); vec3 e = rd * b - CENTER; float im = length(e);
  if (b > 0.0) L += vec3(0.42, 0.80, 0.72) * 0.085 / (im + 0.05) * exp(-im * 1.3) * (0.85 + 0.6 * noise3(normalize(e + 1e-5) * 3.0 + vec3(0, 0, im * 2.0 - TIME * 0.05)));
  L *= bd.d[2].w;
  // Gas and dust jets from active vents on the sunward side of the nucleus
  if (length(CENTER) < NUCLEUS * 400.0) {
    float jets = 0.0;
    for (int j = 0; j < 8; j++) {
      vec3 h = hash33(ivec3(j, 7, 31)) * 2.0 - 1.0, d = normalize(-ANTISUN * 0.75 + h * 1.15), n = cross(rd, d); float cd = dot(rd, d), s2 = max(1.0 - cd * cd, 1e-3);
      float s = (dot(CENTER, rd) * cd - dot(CENTER, d)) / s2, tr = (dot(CENTER, rd) - dot(CENTER, d) * cd) / s2; if (tr <= 0.0) continue;
      float x = abs(dot(CENTER, n)) / sqrt(s2), wj = NUCLEUS * 0.10 + s * mix(0.07, 0.17, fract(h.x * 7.3));
      float on = smoothstep(-0.2, 1.2, s / NUCLEUS); s = max(s, 0.0); wj = NUCLEUS * 0.10 + s * mix(0.07, 0.17, fract(h.x * 7.3));
      jets += on * exp(-x * x / (wj * wj)) * NUCLEUS * 0.9 / (s + NUCLEUS * 0.8) * exp(-s / (NUCLEUS * 9.0)) * (0.75 + 0.6 * noise3(vec3(s / NUCLEUS * 1.6 - TIME * 0.22, x / wj * 1.5, float(j) * 4.0)));
    }
    L += SUNC * vec3(0.86, 0.90, 1.0) * jets * 0.42;
  }
  fragColor = vec4(L * ACT, 0.0);
}
