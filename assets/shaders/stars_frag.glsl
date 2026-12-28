void main() {
  vec2 q = vec2(max(abs(vUV.x) - vUV.z, 0.0), vUV.y) / vLen; float r2 = dot(q, q);
  float core = exp(-r2 * 1.55), halo = 0.016 / (1.0 + r2 * 1.6) * smoothstep(20.0, 4.0, r2);
  float tail = vUV.z > 1.0 ? smoothstep(-vUV.z, vUV.z, vUV.x) * 0.9 + 0.1 : 1.0;
  vec3 c = mix(vCol.rgb, vec3(1.0), 0.28 * core * sat(vCol.w * 0.1));
  fragColor = vec4(c * (core + halo * min(vCol.w, 9.0)) * vCol.w * tail, 0.0);
}
