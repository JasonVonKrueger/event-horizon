// Cosine-convolved environment for diffuse light on the ship.
void main() {
  vec3 n = dirFromEquirect(gl_FragCoord.xy / RES), t = normalize(cross(n, abs(n.z) < 0.9 ? vec3(0, 0, 1) : vec3(1, 0, 0))), b = cross(n, t); vec3 s = vec3(0.0);
  const int N = 192;
  for (int i = 0; i < N; i++) { float u = (float(i) + 0.5) / float(N), a = float(i) * 2.399963, r = sqrt(u);
    s += min(textureLod(srcTex, equirectFromDir(t * r * cos(a) + b * r * sin(a) + n * sqrt(1.0 - u)), 0.0).rgb, vec3(6.0)); }
  fragColor = vec4(s / float(N), 1.0);
}
