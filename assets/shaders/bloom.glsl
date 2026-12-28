// Dual-filter bloom. d[0].xy = source texel size, d[0].z = mode (0 merge+down, 1 down, 2 up).
void main() {
  vec2 uv = gl_FragCoord.xy / bd.d[1].xy, t = bd.d[0].xy;
  if (bd.d[0].z < 1.5) {
    vec3 s = vec3(0.0); float ws = 0.0;
    for (int i = 0; i < 13; i++) {
      vec2 o = i == 0 ? vec2(0.0) : (i < 5 ? vec2((i & 1) * 2 - 1, (i & 2) - 1) : (i < 9 ? 2.0 * vec2(((i - 5) & 1) * 2 - 1, ((i - 5) & 2) - 1) : 2.0 * vec2(i == 9 ? 1 : i == 10 ? -1 : 0, i == 11 ? 1 : i == 12 ? -1 : 0)));
      float w = i == 0 ? 0.125 : i < 5 ? 0.125 : i < 9 ? 0.03125 : 0.0625;
      vec3 c = textureLod(srcTex, uv + o * t, 0.0).rgb;
      if (bd.d[0].z < 0.5) { vec4 m = textureLod(addTex, uv + o * t, 0.0); c = c * (1.0 - m.a) + m.rgb; c = min(c, vec3(bd.d[0].w)); w /= 1.0 + 0.06 * max(c.r, max(c.g, c.b)); }
      s += c * w; ws += w;
    }
    fragColor = vec4(s / ws, 1.0);
  } else {
    vec3 s = vec3(0.0);
    for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) s += textureLod(srcTex, uv + vec2(x, y) * t, 0.0).rgb * float((2 - abs(x)) * (2 - abs(y))) / 16.0;
    fragColor = vec4(mix(textureLod(addTex, uv, 0.0).rgb, s, bd.d[0].w), 1.0);
  }
}
