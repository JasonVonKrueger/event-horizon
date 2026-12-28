// Single-scattering atmosphere: Rayleigh + Mie, spherical shells, analytic sun transmittance.
// All lengths are in planet radii. Coefficients are per planet radius.
#define ATM_TOP bd.d[8].x
#define ATM_H bd.d[8].y
#define MIE_G bd.d[8].z
#define ATM_ON bd.d[8].w
#define RAY_B bd.d[9].xyz
#define MIE_B bd.d[10].xyz
#define MIE_SCALE 0.22

// Chapman function approximation (Schueler): airmass along a ray with cosine mu.
float chapman(float x, float mu) {
  float c = sqrt(1.5707963 * x);
  if (mu >= 0.0) return c / ((c - 1.0) * mu + 1.0);
  float s = sqrt(max(0.0, 1.0 - mu * mu));
  float x0 = s * x;
  float c0 = sqrt(1.5707963 * x0);
  return 2.0 * c0 * exp(min(x - x0, 60.0)) - c / ((c - 1.0) * -mu + 1.0);
}
// Transmittance from a point at radius r toward the sun. Grazing rays redden, buried rays go dark.
vec3 sunTransmit(float r, float mu) {
  if (ATM_ON < 0.5) return vec3(1.0);
  float h = max(r - 1.0, 0.0);
  float odR = ATM_H * exp(-h / ATM_H) * min(chapman(r / ATM_H, mu), 1e5);
  float hm = ATM_H * MIE_SCALE;
  float odM = hm * exp(-h / hm) * min(chapman(r / hm, mu), 1e5);
  return exp(-(RAY_B * odR + MIE_B * 1.1 * odM));
}
float phaseR(float c) { return 0.0596831 * (1.0 + c * c); }
float phaseM(float c, float g) {
  float g2 = g * g;
  return 0.1193662 * (1.0 - g2) * (1.0 + c * c) / ((2.0 + g2) * pw(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5));
}
