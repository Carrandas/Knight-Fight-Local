// Clothes of the near people on the stands: a fine cloth that hangs on the moving, smooth garment (its "anchor"), a little too wide for it, so that it falls into folds. One person per call, one thread. Called by crowd_cloth.py.
#include <cmath>
#include <vector>
#include <algorithm>
struct V { float x, y, z; };
static inline V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline V operator*(V a, float k) { return {a.x * k, a.y * k, a.z * k}; }
static inline float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline float len(V a) { return std::sqrt(dot(a, a)); }
// e: M pairs that keep their length L (stiffness ke 0..1); b: B pairs across a fold that are pushed apart to bL (kb); back, out, side: how far below, above and beside its anchor a point may go
extern "C" __declspec(dllexport) int hang(int N, int F, int sub, int iters, int M, int B, const V* A, const V* An, const int* e, const float* L, const float* ke, const int* b, const float* bL, const float* kb,
    const float* w, const float* back, const float* out, const float* side, float dt, float g, float damp, float fric, V* X) {
    std::vector<V> x(A, A + N), v(N, V{0, 0, 0}), o(N), a(N), n(N); float h = dt / sub; 
    for (int i = 0; i < N; i++) { x[i] = X[i]; }
    for (int f = 1; f < F; f++) {
        const V *A0 = A + (size_t)(f - 1) * N, *A1 = A + (size_t)f * N, *n0 = An + (size_t)(f - 1) * N, *n1 = An + (size_t)f * N; float kd = 1 - std::exp(-damp * h);
        for (int s = 0; s < sub; s++) {
            float k = (s + 1.f) / sub;
            for (int i = 0; i < N; i++) { a[i] = A0[i] + (A1[i] - A0[i]) * k; n[i] = n0[i] + (n1[i] - n0[i]) * k; o[i] = x[i]; if (w[i] == 0) { x[i] = a[i]; continue; } V va = (A1[i] - A0[i]) * (1 / dt); v[i] = v[i] + (va - v[i]) * kd; v[i].z -= g * h; x[i] = x[i] + v[i] * h; }
            for (int it = 0; it < iters; it++) {
                for (int c = 0; c < M; c++) { int i = e[2 * c], j = e[2 * c + 1]; float ws = w[i] + w[j]; if (ws == 0) continue; V d = x[j] - x[i]; float l = len(d); if (l < 1e-7f) continue; float q = ke[c] * (l - L[c]) / (l * ws); if (l < L[c]) q *= .6f; x[i] = x[i] + d * (q * w[i]); x[j] = x[j] - d * (q * w[j]); }
                for (int c = 0; c < B; c++) { int i = b[2 * c], j = b[2 * c + 1]; float ws = w[i] + w[j]; if (ws == 0) continue; V d = x[j] - x[i]; float l = len(d); if (l >= bL[c] || l < 1e-7f) continue; float q = kb[c] * (l - bL[c]) / (l * ws); x[i] = x[i] + d * (q * w[i]); x[j] = x[j] - d * (q * w[j]); }
                for (int i = 0; i < N; i++) { if (w[i] == 0) continue; V d = x[i] - a[i]; float t = dot(d, n[i]); V r = d - n[i] * t; float rl = len(r); bool touch = t < -back[i]; t = std::min(std::max(t, -back[i]), out[i]); if (rl > side[i]) r = r * (side[i] / rl); x[i] = a[i] + n[i] * t + r;
                    if (touch) { V m = x[i] - o[i] - (A1[i] - A0[i]) * (1.f / sub); m = m - n[i] * dot(m, n[i]); x[i] = x[i] - m * fric; } }
            }
            for (int i = 0; i < N; i++) v[i] = (x[i] - o[i]) * (1 / h);
        }
        std::copy(x.begin(), x.end(), X + (size_t)f * N);
    }
    return 0;
}
