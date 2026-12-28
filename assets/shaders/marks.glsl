// World-anchored HUD marks, premultiplied, cut away where the solid cockpit covers them. Glass is nearly transparent and does not count.
void main() {
  vec2 uv = gl_FragCoord.xy / RES;
  float solid = textureLod(meshTex, uv + fr.d[15].zw, 0.0).a;      // same shake offset as the final composite
  fragColor = textureLod(srcTex, uv, 0.0) * (1.0 - smoothstep(0.15, 0.85, solid));
}
