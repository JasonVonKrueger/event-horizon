// PBR (GGX) shading for ship, cockpit, stations and asteroids, with procedural surface detail.
#define SUN md.d[0].xyz
#define SUN_I md.d[0].w
#define SUN_C md.d[1].xyz
#define SHIP_THROTTLE md.d[7].x
#define SHIP_CHARGE md.d[7].y
#define CABIN md.d[7].z
#define ROCKS md.d[7].w
#define SH_BIAS md.d[8].z
#define SH_TEXEL md.d[8].w
#define SUN2 md.d[2].xyz
#define SUN2_I md.d[2].w
#define SUN2_C md.d[3].xyz
#define ALARM md.d[9].x
#define ENV_GAIN md.d[9].y

float shadow(vec3 w, vec3 ng) {
  if (SH_TEXEL <= 0.0) return 1.0;
  vec3 q = w + ng * SH_BIAS * 1.6;
  vec3 s = vec3(dot(md.d[4].xyz, q) + md.d[4].w, dot(md.d[5].xyz, q) + md.d[5].w, dot(md.d[6].xyz, q) + md.d[6].w) * 0.5 + 0.5;
  if (any(lessThan(s.xy, vec2(0.0))) || any(greaterThan(s.xy, vec2(1.0)))) return 1.0;
  float r = 0.0, a = hash21(gl_FragCoord.xy) * 6.2832;
  for (int i = 0; i < 8; i++) { float k = sqrt((float(i) + 0.5) / 8.0) * 1.7, t = a + float(i) * 2.39996; r += step(s.z - 0.0009, textureLod(shadowTex, s.xy + k * vec2(cos(t), sin(t)) * SH_TEXEL, 0.0).r); }
  return r / 8.0;
}
// Panel layout: returns seam mask, panel id hash, bump direction
float panels(vec2 p, float size, float foot, out float id, out vec2 bump) {
  vec2 q = p / size; float row = floor(q.y); q.x += hash21(vec2(row, 7.0)) * 3.0; q.x *= mix(0.55, 1.35, hash21(vec2(row, 3.0)));
  vec2 c = floor(q), f = q - c; if (hash21(c + 0.7) > 0.62) { float s = step(0.5, f.y); c.y += 0.31 * s; f.y = fract(f.y * 2.0); q.y *= 2.0; }
  id = hash21(c * 1.31 + 0.17); vec2 e = min(f, 1.0 - f); float wd = 0.020 + foot / size; float d = min(e.x, e.y);
  float m = 1.0 - smoothstep(wd * 0.45, wd, d); m *= sat(0.05 * size / foot);
  bump = e.x < e.y ? vec2(f.x < 0.5 ? 1.0 : -1.0, 0.0) : vec2(0.0, f.y < 0.5 ? 1.0 : -1.0); bump *= m; return m;
}
vec2 envBRDF(float r, float nv) { vec4 c0 = vec4(-1, -0.0275, -0.572, 0.022), c1 = vec4(1, 0.0425, 1.04, -0.04), k = r * c0 + c1; float a = min(k.x * k.x, exp2(-9.28 * nv)) * k.x + k.y; return vec2(-1.04, 1.04) * a + k.zw; }

void main() {
  vec3 N = normalize(vN), ng = N, V = normalize(-vW); if (dot(N, V) < 0.0 && abs(vExt.z - 6.0) > 0.5) N = -N;
  vec3 alb = vCol.rgb; float metal = vCol.w, rough = vPrm.x, emis = vPrm.y, pan = vPrm.z, ao = vPrm.w; vec3 E = vec3(0.0);
  float kind = floor(vExt.z + 0.5), foot = length(fwidth(vP)); float cav = 1.0; vec3 dN = vec3(0.0);
  if (ROCKS > 0.5) {
    float comp = floor(vInst.x + 0.5), sd = vInst.y * 13.0; float fo = foot;
    vec4 d = fbmd(vP + sd, 2.6, 9, 0.62, fo), r = ridged(vP + sd + 4.0, 3.4, 7, 0.55, fo);
    vec3 a0 = comp < 0.5 ? vec3(0.195, 0.168, 0.142) : comp < 1.5 ? vec3(0.33, 0.29, 0.25) : comp < 2.5 ? vec3(0.052, 0.049, 0.047) : comp < 3.5 ? vec3(0.50, 0.55, 0.60) : md.d[11].xyz;
    metal = comp > 0.5 && comp < 1.5 ? 0.55 * sat(0.6 + d.w * 1.8) : 0.0; rough = comp > 2.5 && comp < 3.5 ? 0.42 + 0.35 * sat(0.5 + d.w) : 0.88 - 0.36 * metal;
    alb = a0 * vInst.z * (0.92 + 0.75 * d.w) * mix(1.0, 0.62, smoothstep(0.75, 1.05, r.w)); alb = mix(alb, alb * vec3(1.18, 0.98, 0.82), sat(d.x * 0.25 + 0.3) * step(comp, 0.5));
    if (comp > 2.5 && comp < 3.5) alb = mix(alb, vec3(0.17, 0.14, 0.12), smoothstep(0.05, 0.4, noise3(vP * 1.9 + sd)) * 0.75);
    vec3 g = d.xyz * 0.085 + r.xyz * 0.050; for (int i = 0; i < 4; i++) { float fsh; float f = 1.35 * pw(2.1, float(i)); float w = sat(1.7 - fo * f * 7.0); if (w > 0.0) g += craterLayer(vP, f, 0.62, sd + float(i) * 7.0, fsh).xyz * w * 0.55; }
    vec3 no = normalize(vNo); vec3 pn = normalize(no - (g - no * dot(g, no)) * 0.62);
    // Object-space detail normal to world space through the instance rotation (uniform scale).
    Inst m = inst[vId]; N = normalize(vec3(dot(m.r0.xyz, pn), dot(m.r1.xyz, pn), dot(m.r2.xyz, pn)));
  } else if (pan > 0.0) {
    vec3 an = abs(vNo); vec2 uv; vec3 tu, tv; if (an.x > an.y && an.x > an.z) { uv = vP.yz; tu = vec3(0,1,0); tv = vec3(0,0,1); } else if (an.z > an.y) { uv = vP.yx; tu = vec3(0,1,0); tv = vec3(1,0,0); } else { uv = vP.xz; tu = vec3(1,0,0); tv = vec3(0,0,1); }
    float id, id2; vec2 b, b2; float m = panels(uv, pan, foot, id, b); float m2 = panels(uv + 3.3, pan * 0.31, foot, id2, b2);
    float fine = id > 0.60 ? 1.0 : 0.0; m = max(m, m2 * 0.75 * fine); b += b2 * 0.75 * fine;
    alb *= mix(0.80, 1.10, id) * (1.0 - 0.10 * fine * id2); rough = clamp(rough + (id - 0.5) * 0.18 + 0.08 * (id2 - 0.5), 0.12, 1.0);
    float gr = fbm(vP, 0.55, 6, 0.6, foot), streak = noise3(vP * vec3(2.6, 0.22, 2.6)) ; float dirt = sat(0.30 + gr * 0.8 + 0.5 * streak);
    alb *= mix(vec3(1.0), vec3(0.66, 0.62, 0.57), dirt * 0.42); rough = mix(rough, 0.86, dirt * 0.30);
    if (id > 0.86) { alb *= vec3(0.62, 0.64, 0.67); }                       // replaced or bare panels
    // Fasteners along seams
    vec2 fq = fract(uv / (pan * 0.155)) - 0.5; float bolt = smoothstep(0.17, 0.11, length(fq)) * m * sat(0.02 * pan / foot);
    cav = 1.0 - 0.62 * m + 0.2 * bolt; dN = (tu * b.x + tv * b.y) * 0.30;
    N = normalize(N + dN.x * vec3(inst[0].r0.x, inst[0].r1.x, inst[0].r2.x) + dN.y * vec3(inst[0].r0.y, inst[0].r1.y, inst[0].r2.y) + dN.z * vec3(inst[0].r0.z, inst[0].r1.z, inst[0].r2.z));
    metal *= 1.0 - 0.5 * dirt * 0.5;
  }
  if (kind == 2.0) {                                                      // ceramic tiles
    vec2 uv = abs(vNo.z) > 0.6 ? vP.xy : abs(vNo.x) > 0.6 ? vP.yz : vP.xz; vec2 q = uv / 0.42; q.x += 0.5 * mod(floor(q.y), 2.0); vec2 f = fract(q), e = min(f, 1.0 - f); float vis = sat(0.06 / foot);
    alb *= mix(1.0, 0.72 + 0.5 * hash21(floor(q)), vis); cav *= 1.0 - 0.6 * vis * (1.0 - smoothstep(0.02, 0.07, min(e.x, e.y)));
  }
  if (kind == 3.0) {                                                      // display screens
    vec2 sx = dFdx(vExt.xy) * 0.25, sy = dFdy(vExt.xy) * 0.25;                // four taps: the displays are drawn larger than they appear
    vec3 t = 0.25 * (textureLod(screenTex, vExt.xy + sx + sy, 0.0).rgb + textureLod(screenTex, vExt.xy + sx - sy, 0.0).rgb + textureLod(screenTex, vExt.xy - sx + sy, 0.0).rgb + textureLod(screenTex, vExt.xy - sx - sy, 0.0).rgb); float ln = 0.93 + 0.07 * sin(gl_FragCoord.y * 2.1);
    E = pw(t, vec3(2.0)) * 1.15 * ln * emis + vec3(0.002, 0.004, 0.005); alb = vec3(0.012); rough = 0.16; metal = 0.0;
  } else if (kind == 4.0) {                                               // lamps, keyed by id
    float id = floor(vExt.w + 0.5), k = 1.0;
    if (id == 1.0) k = step(0.90, fract(TIME * 0.62)) * 9.0; else if (id == 2.0) k = ALARM * (0.3 + 0.7 * step(0.5, fract(TIME * 2.2))); else if (id == 3.0) k = 0.05 + 1.6 * SHIP_CHARGE;
    else if (id == 4.0) k = 0.10 + 5.5 * SHIP_THROTTLE; 
    E = vCol.rgb * emis * k; alb *= 0.05;
  } else if (kind == 5.0) {                                               // radiators: emission follows waste heat
    vec2 f = fract(vP.yz * vec2(1.15, 0.0) + vP.xy * vec2(0.0, 0.0)); float fin = smoothstep(0.0, 0.07, min(f.x, 1.0 - f.x)); cav *= mix(1.0, 0.45 + 0.55 * fin, sat(0.10 / foot));
    E = vec3(0.55, 0.055, 0.008) * (0.002 + 0.026 * max(SHIP_THROTTLE, SHIP_CHARGE)) * fin;
  }
  if (CABIN > 0.0 && kind == 0.0) {                                       // handled paint: faint mottling and wear
    float g = fbm(vP, 9.0, 3, 0.62, foot), s = noise3(vP * vec3(210.0, 38.0, 210.0)) * sat(0.004 / foot);
    alb *= 1.0 + 0.26 * g + 0.10 * s; rough = clamp(rough + 0.20 * g + 0.08 * s, 0.10, 1.0);
  }
  if (kind == 7.0) {                                                      // old paint: stains, rubbed edges, chips down to bare metal
    float big = fbm(vP, 3.2, 5, 0.6, foot), fine = fbm(vP + 5.0, 26.0, 4, 0.62, foot);
    float streak = noise3(vP * vec3(34.0, 34.0, 2.6)) + 0.5 * noise3(vP * vec3(90.0, 90.0, 5.0)) * sat(0.008 / foot);
    alb *= mix(vec3(1.0), vec3(0.60, 0.57, 0.50), sat(0.25 + 0.9 * big + 0.55 * streak) * 0.62);
    alb *= mix(vec3(0.62, 0.60, 0.55), vec3(1.0), smoothstep(0.25, 0.75, ao));                       // grime gathers in corners
    // Chips are small, and gather in patches where hands and boots reach.
    float wear = fbm(vP + 2.0, 60.0, 4, 0.62, foot) + 0.40 * smoothstep(0.05, 0.45, big) + 0.35 * fine; float chip = smoothstep(0.60, 0.66, wear), rim = smoothstep(0.50, 0.61, wear) - chip;
    float scr = smoothstep(0.52, 0.60, noise3(vP * vec3(18.0, 260.0, 260.0)) + 0.35 * big) * sat(0.0022 / foot); chip = max(chip, scr * 0.5);
    alb = mix(alb, vec3(0.36, 0.37, 0.36), chip * 0.85); alb = mix(alb, alb * 1.35, sat(rim) * 0.5);
    metal = mix(metal, 0.75, chip); rough = clamp(mix(rough + 0.22 * big + 0.12 * fine, 0.36, chip), 0.15, 1.0);
  }
  float nv = max(dot(N, V), 0.02);
  if (kind == 6.0) {                                                      // canopy glass
    vec3 R = reflect(-V, N); float F = 0.04 + 0.96 * pw(1.0 - abs(dot(N, V)), 5.0); vec3 e = textureLod(envTex, equirectFromDir(R), 0.0).rgb * ENV_GAIN;
    float sm = sat(fbm(vP, 3.0, 5, 0.6, foot) + 0.1); float gl = pw(sat(dot(V, -SUN)), 24.0) * shadow(vW, vec3(0.0));
    vec3 c = min(e, vec3(3.0)) * min(F, 0.35) * 0.55 + SUN_C * SUN_I * (gl * (0.010 + 0.055 * sm * sm) + 0.0012 * sm); fragColor = vec4(c, 0.012 + 0.02 * sm * gl); return;
  }
  vec3 F0 = mix(vec3(0.04), alb, metal), dc = alb * (1.0 - metal); float nl = dot(N, SUN); vec3 c = vec3(0.0);
  if (nl > 0.0 && SUN_I > 0.0) {
    float sh = shadow(vW, ng) * (ROCKS > 0.5 ? smoothstep(-0.05, 0.12, dot(ng, SUN)) : 1.0) * (1.0 - vInst.w); vec3 H = normalize(V + SUN); vec3 F = F0 + (1.0 - F0) * pw(1.0 - sat(dot(V, H)), 5.0);
    c += (dc + F * min(ggxSpec(N, V, SUN, max(rough, 0.07)), 40.0) * PI * 0.32) * nl * sh * SUN_C * SUN_I;
  }
  if (SUN2_I > 0.0) c += dc * sat(dot(N, SUN2)) * SUN2_C * SUN2_I;
  vec3 irr = textureLod(irrTex, equirectFromDir(N), 0.0).rgb, R = reflect(-V, N);
  vec3 spec = mix(textureLod(envTex, equirectFromDir(R), 0.0).rgb, textureLod(irrTex, equirectFromDir(R), 0.0).rgb, smoothstep(0.10, 0.62, rough)); vec2 br = envBRDF(rough, nv);
  c += (dc * irr + min(spec, vec3(8.0)) * (F0 * br.x + br.y) * mix(1.0, ao, 0.7)) * ao * ENV_GAIN;
  if (CABIN > 0.0) {                                                      // instrument glow and dim cabin lamps
    vec3 no = normalize(vNo), q = vP - md.d[10].xyz, lit = vec3(0.0);           // q: metres from the pilot's eye
    vec3 a = vec3(0.0, 0.80, -0.30) - q; float d = dot(a, a); lit += vec3(0.34, 0.58, 0.80) * sat(dot(no, normalize(a)) * 0.75 + 0.25) * 0.150 / (0.10 + d);   // monitors
    a = vec3(0.0, 0.62, 0.36) - q; d = dot(a, a); lit += vec3(0.52, 0.68, 0.92) * sat(dot(no, normalize(a)) * 0.85 + 0.15) * 0.170 / (0.12 + d);                // overhead
    a = vec3(0.0, 0.10, -0.95) - q; d = dot(a, a); lit += vec3(1.0, 0.62, 0.34) * sat(dot(no, normalize(a))) * 0.090 / (0.10 + d);                              // footwell
    lit += vec3(0.80, 0.88, 0.96) * (0.085 + 0.050 * sat(no.z)); lit += vec3(0.80, 0.86, 0.92) * 0.42 * sat(-no.y) * smoothstep(-0.32, 0.25, q.z);     // soft light from behind on the window frame
    // Warp light falls in through the windows and flickers.
    lit += vec3(0.50, 0.52, 0.68) * WARP_FIELD * WARP_FIELD * sat(dot(no, normalize(vec3(0.0, 2.2, 0.5) - q)) * 0.7 + 0.3) * (0.20 + 0.07 * noise3(vec3(TIME * 5.0, 2.0, 7.0)));
    c += dc * CABIN * ao * lit;
    float sp = pw(sat(dot(N, normalize(V - normalize(q) * 0.2 + vec3(0.0, 0.0, 0.5)))), 40.0); c += F0 * sp * CABIN * ao * vec3(0.30, 0.50, 0.75) * 0.10;
  }
  if (kind == 3.0) c *= 0.30;                                             // anti-reflection coating on the displays
  fragColor = vec4(c * cav + E, 1.0);
}
