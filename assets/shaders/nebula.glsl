// Volumetric nebulae. Unit sphere volume, front-to-back march through tileable 3-D noise.
#define CENTER bd.d[0].xyz
#define TYPE int(bd.d[1].w)
#define SEEDV bd.d[2].xyz
#define DENS bd.d[2].w
#define NC1 bd.d[4].xyz
#define DUST bd.d[4].w
#define NC2 bd.d[5].xyz
#define NC3 bd.d[6].xyz

vec4 nz(vec3 p) { return textureLod(noiseTex, p, 0.0); }     // four independent zero-mean fields
float fil(float n) { return 1.0 - abs(n); }
// returns emission weights for three species, and dust density
vec4 field(vec3 p, float lod) {
  float r = length(p); if (r > 1.0) return vec4(0.0);
  vec4 w = nz(p * 0.21 + SEEDV); vec4 w1 = nz(p.zxy * 0.63 + SEEDV.zxy); vec3 q = p + 0.52 * w.xyz + 0.13 * w1.xyz;
  vec4 a = nz(q * 0.52 + SEEDV.yzx), b = nz(q.zxy * 1.37 + SEEDV), c = lod > 0.0 ? nz(q.yzx * 3.71 + SEEDV.zxy) : vec4(0.0);
  vec4 c2 = lod > 1.0 ? nz(q * 9.3) : vec4(0.0);
  float n = a.x * 0.62 + b.x * 0.36 + c.x * 0.20 + c2.x * 0.11;
  float f = pw(sat(fil(a.y * 1.5) * 0.52 + fil(b.y * 1.7) * 0.34 + fil(c.y * 1.8) * 0.17 + 0.10 * c2.y), 7.0);
  float edge = (1.0 - smoothstep(0.28, 0.80, r + 0.95 * w.w + 0.50 * w1.w + 0.22 * a.z)) * (1.0 - smoothstep(0.80, 1.0, r));
  if (TYPE == 0) {         // emission: ionised cavity around the cluster, walls glow, cold pillars absorb
    float cav = smoothstep(0.10, 0.42, r + 0.24 * a.w + 0.10 * b.w);
    float gas = pw(sat(n * 1.9 + 0.30), 1.6) * edge; float wall = exp(-sq((r + 0.24 * a.w - 0.42) * 4.2));
    float d = sat(b.z * 1.5 + a.z * 1.3 + 0.7 * c.z + 0.35 * c2.z - 0.12) * edge * cav;
    return vec4(gas * (0.35 + 1.3 * wall) + f * 1.6 * edge * cav, f * gas * 2.2 + 0.25 * gas * gas, gas * (1.0 - cav * 0.8) * 1.1 + wall * f * 0.8, d * d * 11.0);
  }
  if (TYPE == 1) {         // reflection: dust scattering starlight, brightest near embedded stars
    float d = pw(sat(n * 1.7 + 0.28), 1.4) * edge; float I = 0.34 / (0.05 + r * r);
    return vec4(d * I * 1.1, d * f * I * 2.2, d * d * I * 0.8, d * d * 2.2);
  }
  if (TYPE == 2) { float d = sat(n * 1.7 + 0.18) * edge; return vec4(d * 0.55 + f * d * 1.4, f * d * 0.9, 0.12 * d, d * d * 7.0 + f * d * 2.0); }
  if (TYPE == 3) {         // planetary: nested bipolar shells, radial striations
    vec3 dn = p / max(r, 1e-3); vec4 rn = nz(dn * 0.42 + SEEDV), rf = nz(dn * 1.7 + SEEDV.zxy); float th = abs(dn.z);
    float lobe = 1.0 + 0.30 * (1.0 - th * th) + 0.10 * rn.x + 0.035 * b.x + 0.02 * c.x;        // pinched waist
    float s1 = r * lobe; float striae = 0.30 + 1.5 * pw(sat(0.5 + rf.x + 0.6 * rn.y), 2.2);
    float inner = exp(-sq((s1 - 0.44) * 13.0)), mid = exp(-sq((s1 - 0.58) * 11.0)), halo = exp(-sq((s1 - 0.92) * 8.0));
    float knots = pw(sat(fil(rf.y * 2.0) * 0.6 + fil(c.y * 2.0) * 0.4), 6.0);
    return vec4(mid * (0.35 * striae + 1.3 * knots) + 0.10 * halo * striae, inner * (0.55 + 0.5 * striae) * 1.2, exp(-s1 * s1 * 8.0) * 0.42 * (0.8 + b.w), mid * knots * 0.8) * (1.0 - smoothstep(0.86, 1.0, r));
  }
  // supernova remnant: thin torn shell, dense filaments, faint synchrotron interior
  float sh = r + 0.17 * a.x + 0.07 * b.x; float shell = exp(-sq((sh - 0.74) * 8.5)) + 0.35 * exp(-sq((sh - 0.52) * 9.0));
  float ff = pw(sat(fil(a.y * 2.1) * 0.40 + fil(b.y * 2.3) * 0.38 + fil(c.y * 2.3) * 0.24), 9.0);
  return vec4(shell * ff * 4.2, shell * pw(sat(fil(b.w * 2.2) * 0.62 + fil(c.w * 2.2) * 0.40), 11.0) * 3.6, (1.0 - smoothstep(0.2, 0.8, r)) * 0.09 * (1.0 + a.x), shell * 0.10);
}
void main() {
  vec3 rd = viewRay(gl_FragCoord.xy); float t0, t1;
  if (!hitSphere(CENTER, rd, 1.0, t0, t1)) { fragColor = vec4(0.0); return; }
  t0 = max(t0, 0.0); float span = t1 - t0; int n = NEB_STEPS; float ds = span / float(n);
  float jit = hash21(gl_FragCoord.xy); vec3 L = vec3(0.0), T = vec3(1.0); float lod = NEB_STEPS > 40 ? 2.0 : 1.0;
  for (int i = 0; i < n; i++) {
    // Steps grow with distance when inside, so nearby wisps stay resolved.
    float u = (float(i) + jit) / float(n); vec3 p = rd * (t0 + span * u) - CENTER; vec4 f = field(p, lod) * DENS;
    vec3 em = NC1 * f.x + NC2 * f.y + NC3 * f.z; float near = smoothstep(0.0, 0.12, t0 + span * u);
    float r = length(p); em *= TYPE == 0 ? 0.35 + 0.42 / (0.16 + r * r) : 1.0;
    vec3 ext = (f.w * DUST * vec3(2.6, 3.5, 4.7) + 0.12 * f.x);
    vec3 a = exp(-ext * ds); L += T * em * ds * near; T *= mix(vec3(1.0), a, near);
  }
  L *= 0.115 * NEB_GAIN; fragColor = vec4(L, 1.0 - dot(T, vec3(0.3333)));
}
