// Point stars as pixel-sized quads. Positions are light-years, so nearby stars shift with parallax.
// Handles warp aberration and streaking, and two-image gravitational lensing.
vec2 project(vec3 d, out float z) { z = dot(d, CAM_F); return vec2(dot(d, CAM_R) / TAN_X, dot(d, CAM_U) / TAN_Y); }
vec3 aberrate(vec3 d, float beta) {
  float c = dot(d, WARP_DIR); vec3 s = d - WARP_DIR * c; float c2 = (c + beta) / (1.0 + beta * c);
  return normalize(WARP_DIR * c2 + s / max(length(s), 1e-6) * sqrt(max(0.0, 1.0 - c2 * c2)));
}
void main() {
  vec3 rel = pos.xyz - CAM_LY * (pos.w < 0.5 ? 1.0 : 0.0); float d2 = dot(rel, rel); vec3 dir = rel / sqrt(d2);
  float flux = col.w * (pos.w < 0.5 ? min(dot(pos.xyz, pos.xyz) / max(d2, 1e-6), 60.0) : 1.0);
  vCol = vec4(col.rgb, 1.0); float mag = 1.0;
  // Clouds in the baked sky hide and redden the stars beyond them.
  if (pos.w < 0.5) { float a = textureLod(skyTex, equirectFromDir(dir), 0.0).a; float t = clamp(1.0 - a, 0.0, 1.0); vCol.rgb *= vec3(t, t * mix(0.72, 1.0, t), t * mix(0.45, 1.0, t)); }
  if (HOLE_THETA2 > 0.0) {
    float c = dot(dir, HOLE_DIR); vec3 e = dir - HOLE_DIR * c; float beta = acos(clamp(c, -1.0, 1.0)), q = sqrt(beta * beta + 4.0 * HOLE_THETA2);
    float th = 0.5 * (beta + q); e = normalize(e + 1e-6);
    dir = normalize(HOLE_DIR * cos(th) + e * sin(th));
    mag = min(0.5 * ((beta * beta + 2.0 * HOLE_THETA2) / max(beta * q, 1e-5) + 1.0), 12.0);
    if (th < fr.d[5].w) mag = 0.0;                       // inside the shadow
  }
  flux *= mag;
  float zA, zB; vec3 dA = dir, dB = dir;
  if (WARP_FIELD > 0.001) { dA = aberrate(dir, WARP_BETA); dB = aberrate(dir, WARP_BETA - WARP_STREAK); }
  vec2 a = project(dA, zA), b = project(dB, zB);
  if (zA < 0.02 || zB < 0.02 || mag <= 0.0) { gl_Position = vec4(2.0, 2.0, 0.0, 1.0); vUV = vec3(0.0); vLen = 0.0; return; }
  a /= zA; b /= zB; vec2 pa = a * RES * 0.5, pb = b * RES * 0.5; vec2 ax = pa - pb; float len = length(ax); vec2 u = len > 1e-3 ? ax / len : vec2(1.0, 0.0), v = vec2(-u.y, u.x);
  float px = RES.y / 1080.0; float e = flux * STAR_GAIN;
  float R = (2.2 + 2.2 * smoothstep(0.35, 10.0, e)) * max(px, 0.75);
  vec2 p = mix(pb, pa, corner.x * 0.5 + 0.5) + u * corner.x * R + v * corner.y * R;
  gl_Position = vec4(p / (RES * 0.5), 0.0, 1.0);
  vUV = vec3(corner.x * (len * 0.5 + R), corner.y * R, len * 0.5); vLen = max(px, 0.75);
  vCol.w = e / (1.0 + len * 0.16 / max(px, 0.75));       // energy spreads along the streak
}
