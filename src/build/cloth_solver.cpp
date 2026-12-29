// Soft things (cloth and hair strands): position based dynamics with small steps. Build: src/build/cloth_solver.cmd -> assets/cloth/solver.dll. Called from src/build/cloth_sim.py.
#include <omp.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>
using std::vector;
struct V { float x, y, z; };
static inline V operator+(V a, V b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
static inline V operator-(V a, V b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
static inline V operator*(V a, float k) { return {a.x * k, a.y * k, a.z * k}; }
static inline float dot(V a, V b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline V cross(V a, V b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
static inline float len(V a) { return std::sqrt(dot(a, a)); }
static inline V lerp(V a, V b, float k) { return a + (b - a) * k; }
struct Args {
    int N, F, sub, M, T, K, C, iters, ncol, threads;
    float dt, gravity, drag, skin, bodydamp, airdamp, friction, thick, gust, ground, carry, soft; // carry: share of the body's own up and down that the cloth goes along with; soft: how much of a push out of a body does not become speed; drag: kg/m3-like for faces; airdamp: strands, 1/s; bodydamp: toward the body's own movement, 1/s
    const V* x0; const float* w; const int* side;              // start, inverse mass (0: follows the anchor), -1/0/1 left or right
    const int* ij; const float* rest; const float* comp; const int* col; // M distance constraints in ncol groups without shared particles: col[ncol + 1] starts
    const V* A; const V* An;                                   // F*N skinned anchor and outward direction
    const float* maxd; const float* back;                      // farthest from the anchor (<0 free); not deeper than this below it (<0: off)
    const int* tie; const float* tielen;                       // tether to another particle (-1 none)
    const int* tri;                                            // T*3 faces for air
    const float* sph; const int* sside;                        // F*K*4 spheres of the body, side
    const float* cap;                                          // F*C*8 rider's legs etc: a, ra, b, rb; cloth stays on the inner side
    const V* lat;                                              // F: the horse's left direction
    const V* wind;                                             // F: speed of the air near the body
    const float* air;                                          // N: share of airdamp per particle (strands of different weight), 0: all 1
    const float* dts;                                          // F: own length of every row in seconds (slow motion: shorter than on the film), 0: all dt
    float* out;                                                // F*N*3
};
extern "C" __declspec(dllexport) int solve(const Args* q) {
    const Args& p = *q; const int N = p.N; vector<V> x(p.x0, p.x0 + N), v(N, V{0, 0, 0}), o(N), acc(N, V{0, 0, 0}), a(N), an(N); vector<float> S(p.K * 4), S0(p.K * 4); float DT = p.dts ? p.dts[1] : p.dt, h = DT / p.sub, ih = 1 / h;
    memcpy(p.out, x.data(), N * 12); const V* A = p.A; const float cell = .09f; vector<int> cnt, idx; vector<float> mass(N); for (int i = 0; i < N; i++) mass[i] = p.w[i] > 0 ? 1 / p.w[i] : 1e9f;
    { for (int i = 0; i < N; i++) v[i] = (A[N + i] - A[i]) * (1 / DT); }
    double tm[6] = {}, t9 = 0; const bool talk = std::getenv("CLOTH_TALK") != nullptr; auto tick = [&](int k) { double n = omp_get_wtime(); tm[k] += n - t9; t9 = n; }; t9 = omp_get_wtime(); float time = 0; omp_set_num_threads(p.threads); vector<V> nrm(p.T), fc(p.T); vector<float> gs(N);
    for (int f = 1; f < p.F; f++) {
        if (p.dts) DT = p.dts[f], h = DT / p.sub, ih = 1 / h;
        const V *A0 = A + (size_t)(f - 1) * N, *A1 = A + (size_t)f * N, *n0 = p.An + (size_t)(f - 1) * N, *n1 = p.An + (size_t)f * N; const float *s0 = p.sph + (size_t)(f - 1) * p.K * 4, *s1 = p.sph + (size_t)f * p.K * 4;
        for (int s = 0; s < p.sub; s++) {
            float k = (s + 1.f) / p.sub; time += h; V wind = lerp(p.wind[f - 1], p.wind[f], k), lat = lerp(p.lat[f - 1], p.lat[f], k);
            for (int i = 0; i < N; i++) a[i] = lerp(A0[i], A1[i], k), an[i] = lerp(n0[i], n1[i], k);
            S0 = S; for (int i = 0; i < p.K * 4; i++) S[i] = s0[i] + (s1[i] - s0[i]) * k; if (f == 1 && s == 0) S0 = S;
            if (p.T && s % 2 == 0) {                            // air on the faces
                std::fill(acc.begin(), acc.end(), V{0, 0, 0});
#pragma omp parallel for schedule(static)
                for (int i = 0; i < N; i++) { V c = x[i]; gs[i] = 1 + p.gust * (std::sin(c.x * 3.1f + time * 17.f) * .5f + std::sin(c.x * 7.3f - time * 29.f + c.z * 4.f) * .35f + std::sin(c.z * 9.f + time * 41.f + c.x * 2.f) * .25f); }
#pragma omp parallel for schedule(static)
                for (int t = 0; t < p.T; t++) {
                    int i = p.tri[3 * t], j = p.tri[3 * t + 1], l = p.tri[3 * t + 2]; V n = cross(x[j] - x[i], x[l] - x[i]); float ar2 = len(n); if (ar2 < 1e-10f) { fc[t] = {0, 0, 0}; continue; } n = n * (1 / ar2);
                    V r = wind * gs[i] - (v[i] + v[j] + v[l]) * (1 / 3.f); float vn = dot(r, n), sp = len(r); fc[t] = (n * (.5f * p.drag * ar2 * .5f * vn * std::min(sp, 14.f)) + r * (p.skin * ar2 * .5f)) * (1 / 3.f);
                }
                for (int t = 0; t < p.T; t++) { int i = p.tri[3 * t], j = p.tri[3 * t + 1], l = p.tri[3 * t + 2]; V F = fc[t]; acc[i] = acc[i] + F * p.w[i]; acc[j] = acc[j] + F * p.w[j]; acc[l] = acc[l] + F * p.w[l]; }
                for (int i = 0; i < N; i++) { float m = len(acc[i]); if (m > 400) acc[i] = acc[i] * (400 / m); }
            }
            tick(1); float kb = 1 - std::exp(-p.bodydamp * h), ka = 1 - std::exp(-p.airdamp * h);
            for (int i = 0; i < N; i++) {
                o[i] = x[i]; if (p.w[i] == 0) { x[i] = a[i]; continue; }
                V va = (A1[i] - A0[i]) * (1 / DT); v[i] = v[i] + (va - v[i]) * kb; 
                if (ka > 0) { V c = x[i]; float pa = p.air ? p.air[i] : 1.f, own = p.air ? pa * 7.f : 0.f; float rel = std::min(12.f, len(wind - va)); float g = 1 + p.gust * (std::sin(c.x * 4.1f + time * 13.f + c.y * 9.f + own) * .5f + std::sin(c.x * 6.3f - time * 23.f + c.z * 5.f) * .5f); V w2 = wind * g; float am = p.gust * (1.f + .55f * rel); w2.z += am * (.75f * std::sin(c.x * 3.4f + time * 15.f + own) + .45f * std::sin(c.x * 7.1f + time * 31.f + own * 2.3f)); w2.y += am * (.60f * std::sin(c.x * 2.7f - time * 12.f + c.z * 3.f + own * 1.7f) + .35f * std::sin(c.x * 6.f + time * 27.f + own * 3.1f)); v[i] = v[i] + (w2 - v[i]) * (1 - std::exp(-p.airdamp * pa * (p.air ? std::min(1.5f, .28f + rel / 9.f) : 1.f) * h)); }
                v[i] = v[i] + acc[i] * h; v[i].z -= p.gravity * h; x[i] = x[i] + v[i] * h; if (p.carry > 0) { float cz = p.carry * va.z * h; x[i].z += cz; o[i].z += cz; }
            }
            tick(2); for (int it = 0; it < p.iters; it++) {
                for (int g0 = 0; g0 < p.ncol; g0++)
#pragma omp parallel for schedule(static)
                for (int c = p.col[g0]; c < p.col[g0 + 1]; c++) { int i = p.ij[2 * c], j = p.ij[2 * c + 1]; float wi = p.w[i], wj = p.w[j], ws = wi + wj; if (ws == 0) continue; V d = x[j] - x[i]; float l = len(d); if (l < 1e-7f) continue; float cc = p.comp[c]; if (cc < 0) { if (l < p.rest[c]) continue; cc = -cc; } float g = (l - p.rest[c]) / (l * (ws + cc * ih * ih));    // compliance < 0: only holds together, never pushes
                x[i] = x[i] + d * (g * wi); x[j] = x[j] - d * (g * wj); }
            }
            for (int i = 0; i < N; i++) {
                if (p.w[i] == 0) continue;
                if (p.tie[i] >= 0) { V d = x[i] - x[p.tie[i]]; float l = len(d); if (l > p.tielen[i]) x[i] = x[p.tie[i]] + d * (p.tielen[i] / l); }
                if (p.maxd[i] >= 0) { V d = x[i] - a[i]; float l = len(d); if (l > p.maxd[i]) x[i] = a[i] + d * (p.maxd[i] / l); }
                if (p.back[i] >= 0) { float d = dot(x[i] - a[i], an[i]); if (d < -p.back[i]) { V st = an[i] * (-p.back[i] - d); x[i] = x[i] + st; o[i] = o[i] + st * p.soft; } }
            }
            tick(3); if (p.C) for (int c = 0; c < p.C; c++) {            // legs of the rider, scabbard: stay between them and the horse
                float q8[8]; for (int m = 0; m < 8; m++) q8[m] = p.cap[((size_t)(f - 1) * p.C + c) * 8 + m] * (1 - k) + p.cap[((size_t)f * p.C + c) * 8 + m] * k; V ca = {q8[0], q8[1], q8[2]}, cb = {q8[4], q8[5], q8[6]}; V ab = cb - ca; V abp = ab - lat * dot(ab, lat); float L2 = std::max(1e-6f, dot(abp, abp)); float R = std::max(q8[3], q8[7]) + p.thick;
                V mid = (ca + cb) * .5f; float reach = std::sqrt(dot(ab, ab)) * .5f + R; 
                for (int i = 0; i < N; i++) { if (p.w[i] == 0) continue; V d = x[i] - mid; if (std::fabs(d.x) > reach || std::fabs(d.z) > reach) continue; float sg = dot(ca - a[i], lat); (void)sg; V e = x[i] - ca; float t = std::min(1.f, std::max(0.f, dot(e, abp) / L2)); V r = e - ab * t; float dl = dot(r, lat); V rp = r - lat * dl; float r2 = dot(rp, rp), rr = q8[3] + (q8[7] - q8[3]) * t + p.thick; if (r2 >= rr * rr) continue; float s2 = (float)p.side[i]; if (s2 == 0) continue; float lim = -std::sqrt(rr * rr - r2); float now = dl * s2; if (now > lim && now < .30f) { V st = lat * (-s2 * std::min(now - lim, .012f)); x[i] = x[i] + st; o[i] = o[i] + st * p.soft; } }
            }
            tick(4); if (p.K) {                                          // spheres that fill the horse's body
                V lo = {1e9f, 1e9f, 1e9f}, hi = {-1e9f, -1e9f, -1e9f}; for (int i = 0; i < p.K; i++) { float r = S[4 * i + 3] + p.thick; lo.x = std::min(lo.x, S[4 * i] - r); lo.y = std::min(lo.y, S[4 * i + 1] - r); lo.z = std::min(lo.z, S[4 * i + 2] - r); hi.x = std::max(hi.x, S[4 * i] + r); hi.y = std::max(hi.y, S[4 * i + 1] + r); hi.z = std::max(hi.z, S[4 * i + 2] + r); }
                int nx = (int)((hi.x - lo.x) / cell) + 1, ny = (int)((hi.y - lo.y) / cell) + 1, nz = (int)((hi.z - lo.z) / cell) + 1; if ((long long)nx * ny * nz > 4000000) return 2; cnt.assign((size_t)nx * ny * nz + 1, 0);
                auto each = [&](int i, auto fn) { float r = S[4 * i + 3] + p.thick; int a0 = (int)((S[4 * i] - r - lo.x) / cell), a1 = std::min(nx - 1, (int)((S[4 * i] + r - lo.x) / cell)), b0 = (int)((S[4 * i + 1] - r - lo.y) / cell), b1 = std::min(ny - 1, (int)((S[4 * i + 1] + r - lo.y) / cell)), c0 = (int)((S[4 * i + 2] - r - lo.z) / cell), c1 = std::min(nz - 1, (int)((S[4 * i + 2] + r - lo.z) / cell)); for (int c = c0; c <= c1; c++) for (int b = b0; b <= b1; b++) for (int u = a0; u <= a1; u++) fn((c * ny + b) * nx + u); };
                for (int i = 0; i < p.K; i++) each(i, [&](int c) { cnt[c + 1]++; });
                for (size_t i = 1; i < cnt.size(); i++) cnt[i] += cnt[i - 1];
                idx.resize(cnt.back()); static thread_local vector<int> at; at.assign(cnt.begin(), cnt.end() - 1); for (int i = 0; i < p.K; i++) each(i, [&](int c) { idx[at[c]++] = i; });
#pragma omp parallel for schedule(static, 256)
                for (int i = 0; i < N; i++) {
                    if (p.w[i] == 0 || (p.maxd[i] >= 0 && p.maxd[i] < .0121f)) continue; V z = x[i]; if (z.x < lo.x || z.y < lo.y || z.z < lo.z || z.x >= hi.x || z.y >= hi.y || z.z >= hi.z) continue; int c = ((int)((z.z - lo.z) / cell) * ny + (int)((z.y - lo.y) / cell)) * nx + (int)((z.x - lo.x) / cell); if (c < 0 || c + 1 >= (int)cnt.size()) continue;
                    bool hit = false; V move = {0, 0, 0};
                    for (int m = cnt[c]; m < cnt[c + 1]; m++) {
                        int b = idx[m]; if (p.side[i] * p.sside[b] < 0) continue; V ct = {S[4 * b], S[4 * b + 1], S[4 * b + 2]}; V d = x[i] - ct; float R = S[4 * b + 3] + p.thick, l2 = dot(d, d); if (l2 >= R * R) continue;
                        if (p.side[i]) { float dn = dot(d, an[i]); if (dn < 0) d = d - an[i] * (dn * 1.02f); } float l = len(d); if (l < 1e-5f) { d = an[i]; l = 1; } V to = ct + d * (R / l); V step = to - x[i]; float sl = len(step), mx = .03f; if (sl > mx) step = step * (mx / sl); x[i] = x[i] + step; o[i] = o[i] + step * p.soft; hit = true; move = V{S[4 * b] - S0[4 * b], S[4 * b + 1] - S0[4 * b + 1], S[4 * b + 2] - S0[4 * b + 2]};
                    }
                    if (hit) { V r = x[i] - o[i] - move; x[i] = x[i] - r * p.friction; }
                }
            }
            tick(5); for (int i = 0; i < N; i++) if (p.w[i] > 0 && x[i].z < p.ground) { x[i].z = p.ground; x[i].x = o[i].x + (x[i].x - o[i].x) * .4f; x[i].y = o[i].y + (x[i].y - o[i].y) * .4f; }
            for (int i = 0; i < N; i++) { V d = x[i] - o[i]; v[i] = d * ih; }
        }
        memcpy(p.out + (size_t)f * N * 3, x.data(), N * 12);
    }
    if (talk) std::printf("  solver: air %.1f move %.1f links %.1f legs %.1f body %.1f s\n", tm[1], tm[2], tm[3], tm[4], tm[5]), std::fflush(stdout);
    return 0;
}
