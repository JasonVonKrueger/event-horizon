// Copies the terrain's distance into the depth buffer that rocks and parked craft are drawn against.
void main() {
  float t = texelFetch(gATex, ivec2(gl_FragCoord.xy), 0).w; float n = bd.d[0].x, f = bd.d[0].y, z = t * dot(viewRay(gl_FragCoord.xy), CAM_F);
  gl_FragDepth = t <= 0.0 ? 1.0 : clamp(0.5 + 0.5 * (z * (f + n) - 2.0 * f * n) / (f - n) / max(z, 1e-3), 0.0, 1.0); fragColor = vec4(0.0);
}
