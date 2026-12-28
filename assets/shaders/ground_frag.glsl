void main() {
  bool track = gd.d[3].w > 0.5; vec4 q = gd.d[4];
  if (!track && vA.x > q.x && vA.x < q.y && vA.y > q.z && vA.y < q.w) discard;      // the finer level covers this part
  float d = length(vW); vec3 n = normalize(vN);
  gA = vec4(vA.xyz, d); gB = vec4(n, vA.w); gC = vec4(vT, gd.d[3].z, track ? 1.0 : 0.0);
  // Logarithmic depth: even precision from the wheels to the horizon.
  gl_FragDepth = log2(1.0 + max(dot(vW, CAM_F), 0.0) * (track ? 0.9985 : 1.0)) / 24.0;
}
