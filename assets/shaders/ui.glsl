// 2-D interface primitives: feathered quads. vE.x = signed cross distance (px), vE.y = half width (px).
void main() {
  float a = vE.y > 900.0 ? 1.0 : clamp(vE.y + 0.75 - abs(vE.x), 0.0, 1.0);
  fragColor = vec4(vC.rgb, vC.a * a);
}
