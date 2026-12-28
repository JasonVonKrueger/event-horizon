void main() {
  float r = length(vUV.xy); if (r > 1.0) discard;
  float n = 0.5 + 0.5 * sin(vUV.x * 5.0 + vUV.z) * sin(vUV.y * 4.3 + vUV.z * 1.7); float a = vCol.a * (1.0 - r * r) * (1.0 - r * r) * (0.55 + 0.45 * n); fragColor = vec4(vCol.rgb * a, a);
}
