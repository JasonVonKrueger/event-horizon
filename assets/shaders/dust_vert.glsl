void main() {
  vec3 w = pos.xyz + (CAM_R * corner.x + CAM_U * corner.y) * pos.w; float n = md.d[8].x, f = md.d[8].y, z = dot(w, CAM_F);
  gl_Position = vec4(dot(w, CAM_R) / TAN_X, dot(w, CAM_U) / TAN_Y, (z * (f + n) - 2.0 * f * n) / (f - n), z); vCol = col; vUV = vec3(corner, dot(pos.xyz, vec3(1.7, 2.3, 3.1)));
}
