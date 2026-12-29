// Small fair-weather clouds, ray-marched once: arena_clouds.exe W H out.raw  (float4: light of the cloud, how much sky is covered)
// Picture: u = compass direction (atan2(y, x) / 2 pi + .5), v = height above the horizon, 0..90 degrees, v = 0 at the bottom.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
struct f3 { float x, y, z; };
#define HD __host__ __device__ inline
HD f3 F(float a, float b, float c) { return {a, b, c}; }
HD f3 operator+(f3 a, f3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
HD f3 operator-(f3 a, f3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
HD f3 operator*(f3 a, float k) { return {a.x * k, a.y * k, a.z * k}; }
HD f3 operator*(f3 a, f3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
HD float dot(f3 a, f3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
HD f3 norm(f3 a) { return a * (1.f / sqrtf(dot(a, a))); }
struct Puff { f3 c; float r; };
struct Cloud { f3 c; float r, base; int first, n; };
HD unsigned hsh(int x, int y, int z) { unsigned h = x * 374761393u + y * 668265263u + z * 2147483647u; h = (h ^ (h >> 13)) * 1274126177u; h ^= h >> 16; h *= 2246822519u; return h ^ (h >> 13); }
HD float h1(int x, int y, int z) { return (hsh(x, y, z) & 0xffffff) / 16777215.f; }
HD float vn(f3 p) { float fx = floorf(p.x), fy = floorf(p.y), fz = floorf(p.z); int x = (int)fx, y = (int)fy, z = (int)fz; float a = p.x - fx, b = p.y - fy, c = p.z - fz; a = a * a * a * (a * (a * 6 - 15) + 10); b = b * b * b * (b * (b * 6 - 15) + 10); c = c * c * c * (c * (c * 6 - 15) + 10);
  float r = 0; for (int i = 0; i < 8; i++) { int u = i & 1, v = (i >> 1) & 1, w = i >> 2; r += (u ? a : 1 - a) * (v ? b : 1 - b) * (w ? c : 1 - c) * h1(x + u, y + v, z + w); } return r; }
HD float billow(f3 p) { return 1.f - fabsf(2.f * vn(p) - 1.f); }
HD float worley(f3 p) { int x = (int)floorf(p.x), y = (int)floorf(p.y), z = (int)floorf(p.z); float m = 9; for (int i = -1; i < 2; i++) for (int j = -1; j < 2; j++) for (int k = -1; k < 2; k++) { int a = x + i, b = y + j, c = z + k; f3 q = F(a + h1(a, b, c), b + h1(a + 57, b, c), c + h1(a, b + 91, c)) - p; float d = dot(q, q); if (d < m) m = d; } return sqrtf(m); }
HD float dens(const Cloud &c, const Puff *P, f3 p, bool fine) {
  float v = 0, s = 0; for (int i = 0; i < c.n; i++) { f3 d = p - P[c.first + i].c; float q = 1.f - dot(d, d) / (P[c.first + i].r * P[c.first + i].r); if (q > 0) { s += q * q; if (q > v) v = q; } }
  if (v <= 0) return 0; v = .5f * v + .5f * fminf(1.f, s); float hgt = (p.z - c.base) / (c.r * .9f); if (hgt < -.02f) return 0; v *= fminf(1.f, (hgt + .02f) * 14.f);
  f3 w = p + F(vn(p * .009f) - .5f, vn(p * .009f + F(9, 3, 1)) - .5f, vn(p * .009f + F(4, 7, 5)) - .5f) * 90.f; float n = (1.f - worley(w * (1.f / 150.f)) - .45f) * .85f + (vn(w * (1.f / 260.f)) - .5f) * .8f; if (fine) n += (1.f - worley(w * (1.f / 52.f)) - .5f) * .46f + (1.f - worley(w * (1.f / 21.f)) - .5f) * .22f + (vn(p * (1.f / 11.f)) - .5f) * .16f + (vn(p * (1.f / 5.f)) - .5f) * .08f;
  float e = v * 1.45f + n - .60f; return e <= 0 ? 0 : fminf(1.f, e * e * 1.6f + e * .35f); }
__global__ void march(float4 *out, int W, int H, const Cloud *C, int nc, const Puff *P, f3 sun) {
  int X = blockIdx.x * blockDim.x + threadIdx.x, Y = blockIdx.y * blockDim.y + threadIdx.y; if (X >= W || Y >= H) return; float az = ((X + .5f) / W - .5f) * 6.2831853f, el = (Y + .5f) / H * 1.5707963f; f3 d = F(cosf(el) * cosf(az), cosf(el) * sinf(az), sinf(el)); float R = 6371000.f;
  float ts[24], te[24]; int id[24], m = 0; for (int i = 0; i < nc && m < 24; i++) { f3 c = C[i].c; c.z -= (c.x * c.x + c.y * c.y) / (2 * R); float b = dot(d, c), q = b * b - dot(c, c) + C[i].r * C[i].r * 2.2f; if (q > 0 && b > 0) { q = sqrtf(q); int k = m++; while (k > 0 && ts[k - 1] > b - q) { ts[k] = ts[k - 1]; te[k] = te[k - 1]; id[k] = id[k - 1]; k--; } ts[k] = b - q; te[k] = b + q; id[k] = i; } }
  f3 L = F(0, 0, 0); float T = 1, cs = dot(d, sun); const float sig = .034f;
  for (int k = 0; k < m && T > .004f; k++) { Cloud c = C[id[k]]; float drop = (c.c.x * c.c.x + c.c.y * c.c.y) / (2 * R); int N = 150; float dt = (te[k] - ts[k]) / N, j = h1(X, Y, id[k]); float far = expf(-ts[k] / 26000.f), T0 = T; f3 L0 = L; L = F(0, 0, 0); T = 1;
    for (int i = 0; i < N && T > .004f; i++) { f3 p = d * (ts[k] + (i + j) * dt); p.z += drop; float r = dens(c, P, p, true); if (r <= 0) continue; float tau = 0, s = 18.f; for (int q = 0; q < 7; q++) { tau += dens(c, P, p + sun * (s * .5f + (q ? s * .5f : 0)), q < 3) * s * sig; s *= 1.75f; }
      float sc = 0, a = 1, b = 1, g = .75f; for (int o = 0; o < 4; o++) { float ph = .7f * (1 - g * g) / powf(1 + g * g - 2 * g * cs, 1.5f) + .3f * (1 - .09f) / powf(1.09f + .6f * cs, 1.5f); sc += a * expf(-tau * b) * ph; a *= .62f; b *= .32f; g *= .5f; }
      float hg = fminf(1.f, fmaxf(0.f, (p.z - c.base) / (c.r * 1.1f))); f3 l = F(1.00f, .93f, .84f) * (sc * .68f) + F(.30f, .40f, .56f) * (.42f + .75f * hg) + F(.10f, .09f, .06f) * (1 - hg); float st = expf(-r * sig * dt * (1.6f)); L = L + l * (T * (1 - st)); T *= st; }
    L = L0 + L * (T0 * far); T = T0 * (1 - (1 - T) * far);          // far clouds let the haze in front of them through
  }
  float alpha = 1 - T; out[Y * W + X] = make_float4(L.x, L.y, L.z, alpha); }
static float U() { static unsigned s = 20261u; s = s * 1664525u + 1013904223u; s ^= s >> 15; return (s & 0xffffff) / 16777216.f; }
int main(int argc, char **argv) {
  int W = atoi(argv[1]), H = atoi(argv[2]); std::vector<Cloud> C; std::vector<Puff> P; int want = argc > 4 ? atoi(argv[4]) : 120;
  for (int i = 0; i < want; i++) { float a = U() * 6.2831853f, D = 3000.f + 15000.f * sqrtf(U()), big = .4f + 1.1f * U() * U(), r = 620.f * big * (D < 5500 ? .7f : 1.f); Cloud c; c.base = 980.f + 90.f * U(); c.c = F(D * cosf(a), D * sinf(a), c.base + r * .28f); c.r = r * 1.55f; c.first = (int)P.size(); int n = 10 + (int)(U() * 12); float dir = U() * 3.1416f;
    for (int k = 0; k < n; k++) { float q = (U() + U() - 1.f) * 1.25f, w = (U() - .5f) * .75f, rr = r * (.22f + .30f * U()) * (1.f - .45f * fabsf(q)); P.push_back({F(c.c.x + r * (q * cosf(dir) - w * sinf(dir)), c.c.y + r * (q * sinf(dir) + w * cosf(dir)), c.base + rr * .30f + r * .46f * U() * U() * (1.f - fabsf(q) * .8f)), rr}); } c.n = n; C.push_back(c); }
  Cloud *dc; Puff *dp; float4 *o; cudaMalloc(&dc, C.size() * sizeof(Cloud)); cudaMalloc(&dp, P.size() * sizeof(Puff)); cudaMalloc(&o, (size_t)W * H * 16); cudaMemcpy(dc, C.data(), C.size() * sizeof(Cloud), cudaMemcpyHostToDevice); cudaMemcpy(dp, P.data(), P.size() * sizeof(Puff), cudaMemcpyHostToDevice);
  march<<<dim3((W + 7) / 8, (H + 7) / 8), dim3(8, 8)>>>(o, W, H, dc, (int)C.size(), dp, norm(F(-.45f, -.55f, .75f))); std::vector<float4> h((size_t)W * H); cudaError_t e = cudaMemcpy(h.data(), o, h.size() * 16, cudaMemcpyDeviceToHost); if (e) { printf("CUDA %s\n", cudaGetErrorString(e)); return 1; }
  FILE *f = fopen(argv[3], "wb"); fwrite(h.data(), 16, h.size(), f); fclose(f); printf("clouds %d ok\n", (int)C.size()); }
