// Terrain levels and wheel tracks. gd: 0-2 rows of planet axes -> world with camera-relative offset (m); 3 near, fade, cell, track?;
// 4 inner square to leave out (local metres); 5 world vector from the planet's centre to the level's origin (m).
void main() {
  vec4 p = vec4(pos, 1.0); vec3 w = vec3(dot(gd.d[0], p), dot(gd.d[1], p), dot(gd.d[2], p));
  vec3 up = normalize(vec3(dot(gd.d[0].xyz, pos), dot(gd.d[1].xyz, pos), dot(gd.d[2].xyz, pos)) + gd.d[5].xyz);
  w -= up * aux.z * (1.0 - gd.d[3].y);                       // high up the relief flattens into the smooth globe
  vW = w; vN = vec3(dot(gd.d[0].xyz, nrm), dot(gd.d[1].xyz, nrm), dot(gd.d[2].xyz, nrm)); vA = aux; vT = trk;
  float z = dot(w, CAM_F); gl_Position = vec4(dot(w, CAM_R) / TAN_X, dot(w, CAM_U) / TAN_Y, z - 2.0 * gd.d[3].x, z);
}
