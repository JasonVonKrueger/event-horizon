void main() {
  Inst m = inst[gpu_InstanceIndex]; vec4 p = vec4(pos, 1.0);
  vec3 w = vec3(dot(m.r0, p), dot(m.r1, p), dot(m.r2, p));
  vN = vec3(dot(m.r0.xyz, nrm), dot(m.r1.xyz, nrm), dot(m.r2.xyz, nrm)); vW = w; vP = pos; vNo = nrm; vCol = col; vPrm = prm; vExt = ext; vInst = m.c; vId = gpu_InstanceIndex;
#ifdef SHADOW_PASS
  gl_Position = vec4(dot(md.d[4].xyz, w) + md.d[4].w, dot(md.d[5].xyz, w) + md.d[5].w, dot(md.d[6].xyz, w) + md.d[6].w, 1.0);
#else
  float z = dot(w, CAM_F), n = md.d[8].x, f = md.d[8].y;
  gl_Position = vec4(dot(w, CAM_R) / TAN_X, dot(w, CAM_U) / TAN_Y, (z * (f + n) - 2.0 * f * n) / (f - n), z);
#endif
}
