/*
 * 1x4 Strict-IEEE clang -O3 -mcpu=native C baseline for kss-silicon:
 *   - Phase 1: Union-Find largest bipartite connected component
 *   - Phase 2: Iterative Tarjan articulation-point mover pruning (LOO connected set)
 *   - Phase 3: Sparse CSR Schur-complement firm Laplacian + Jacobi-PCG AKM solver
 *   - Phase 4: Exact KSS (2020) via 2-pass Reverse-BFS ordering, envelope-tracked
 *              Cholesky L0 = C*C', zero-skip triangular inverse U = C^-1,
 *              symmetric inverse Q = W*W' (1x4 scalar FMA loop under strict IEEE-754),
 *              exact per-observation leverages P_ii, and exact bias-corrected
 *              Var_KSS(psi), Var_KSS(alpha), Cov_KSS(alpha, psi).
 *
 * Uses the exact same KSS1 binary input format and cntvct_el0 hardware timer
 * (with POSIX clock_gettime(CLOCK_MONOTONIC) fallback on non-AArch64 builds).
 */

#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define KSS_MAGIC 0x000000003153534BULL
#define KSS_MAX_DIM 0x0FFFFFFFULL

#if defined(__aarch64__)
static inline uint64_t read_cntvct(void) {
    uint64_t v;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
}

static inline uint64_t read_cntfrq(void) {
    uint64_t v;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(v));
    return v;
}
#else
#include <time.h>
static inline uint64_t read_cntvct(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t read_cntfrq(void) {
    return 1000000000ULL;
}
#endif

static uint32_t uf_find(uint32_t *parent, uint32_t x) {
    uint32_t r = x;
    while (parent[r] != r) r = parent[r];
    while (parent[x] != r) {
        uint32_t nxt = parent[x];
        parent[x] = r;
        x = nxt;
    }
    return r;
}

static void uf_union(uint32_t *parent, uint32_t *sz, uint32_t a, uint32_t b) {
    uint32_t ra = uf_find(parent, a);
    uint32_t rb = uf_find(parent, b);
    if (ra == rb) return;
    if (sz[ra] < sz[rb]) {
        uint32_t tmp = ra;
        ra = rb;
        rb = tmp;
    }
    parent[rb] = ra;
    sz[ra] += sz[rb];
}

typedef struct {
    uint32_t N;
    uint32_t W;
    uint32_t F;
    uint32_t *w;
    uint32_t *f;
    double *y;
} Panel;

static void extract_largest_cc(Panel *p, uint32_t *uf_parent, uint32_t *uf_sz,
                               uint32_t *comp_cnt, int32_t *w_map, int32_t *f_map) {
    uint32_t N = p->N, W = p->W, F = p->F;
    uint32_t NV = W + F;
    for (uint32_t i = 0; i < NV; i++) {
        uf_parent[i] = i;
        uf_sz[i] = 1;
        comp_cnt[i] = 0;
    }
    for (uint32_t k = 0; k < N; k++) {
        uf_union(uf_parent, uf_sz, p->w[k], W + p->f[k]);
    }
    uint32_t best_root = 0, best_cnt = 0;
    for (uint32_t k = 0; k < N; k++) {
        uint32_t r = uf_find(uf_parent, p->w[k]);
        uint32_t c = ++comp_cnt[r];
        if (c > best_cnt || (c == best_cnt && r < best_root)) {
            best_cnt = c;
            best_root = r;
        }
    }
    for (uint32_t i = 0; i < W; i++) w_map[i] = -1;
    for (uint32_t i = 0; i < F; i++) f_map[i] = -1;

    uint32_t newN = 0, newW = 0, newF = 0;
    for (uint32_t k = 0; k < N; k++) {
        if (uf_find(uf_parent, p->w[k]) == best_root) {
            uint32_t ow = p->w[k];
            uint32_t of = p->f[k];
            if (w_map[ow] < 0) w_map[ow] = (int32_t)(newW++);
            if (f_map[of] < 0) f_map[of] = (int32_t)(newF++);
            p->w[newN] = (uint32_t)w_map[ow];
            p->f[newN] = (uint32_t)f_map[of];
            p->y[newN] = p->y[k];
            newN++;
        }
    }
    p->N = newN;
    p->W = newW;
    p->F = newF;
}

static void bfs_order(uint32_t n, const uint32_t *csr_row, const uint32_t *csr_col,
                      uint32_t start, uint8_t *vis, uint32_t *queue) {
    memset(vis, 0, n);
    uint32_t tail = 0;
    uint32_t seed = start;
    for (uint32_t pass = 0; pass <= n; pass++) {
        uint32_t s = (pass == 0) ? seed : (pass - 1);
        if (s >= n || vis[s]) continue;
        vis[s] = 1;
        uint32_t head = tail;
        queue[tail++] = s;
        while (head < tail) {
            uint32_t u = queue[head++];
            uint32_t rs = csr_row[u], re = csr_row[u + 1];
            for (uint32_t idx = rs; idx < re; idx++) {
                uint32_t v = csr_col[idx];
                if (!vis[v]) {
                    vis[v] = 1;
                    queue[tail++] = v;
                }
            }
        }
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <input.bin> [pii_out.bin]\n", argv[0]);
        return 1;
    }
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) {
        perror("open");
        return 2;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 32) {
        close(fd);
        return 2;
    }
    const uint8_t *raw = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (raw == MAP_FAILED) return 3;

    uint64_t hdr[4];
    memcpy(hdr, raw, 32);
    if (hdr[0] != KSS_MAGIC) {
        fprintf(stderr, "Bad magic\n");
        return 2;
    }
    if (hdr[1] == 0 || hdr[2] == 0 || hdr[3] == 0 ||
        hdr[1] > KSS_MAX_DIM || hdr[2] > KSS_MAX_DIM || hdr[3] > KSS_MAX_DIM) {
        fprintf(stderr, "Invalid dimensions in header\n");
        return 2;
    }
    uint32_t N_raw = (uint32_t)hdr[1];
    uint32_t W_raw = (uint32_t)hdr[2];
    uint32_t F_raw = (uint32_t)hdr[3];

    size_t w_bytes = ((size_t)N_raw * 4 + 15) & ~(size_t)15;
    size_t f_bytes = ((size_t)N_raw * 4 + 15) & ~(size_t)15;
    size_t y_bytes = (size_t)N_raw * sizeof(double);
    size_t req_bytes = 32 + w_bytes + f_bytes + y_bytes;
    if ((size_t)st.st_size < req_bytes) {
        fprintf(stderr, "Truncated KSS1 file\n");
        return 2;
    }
    const uint32_t *w_in = (const uint32_t *)(raw + 32);
    const uint32_t *f_in = (const uint32_t *)(raw + 32 + w_bytes);
    const double *y_in = (const double *)(raw + 32 + w_bytes + f_bytes);

    for (uint32_t k = 0; k < N_raw; k++) {
        if (w_in[k] >= W_raw || f_in[k] >= F_raw || !isfinite(y_in[k])) {
            fprintf(stderr, "Out-of-bounds ID or non-finite y at obs %u\n", k);
            return 2;
        }
    }

    uint64_t t_start = read_cntvct();
    uint64_t freq = read_cntfrq();

    // Working panel arrays
    Panel p;
    p.N = N_raw;
    p.W = W_raw;
    p.F = F_raw;
    p.w = (uint32_t *)malloc((size_t)N_raw * sizeof(uint32_t));
    p.f = (uint32_t *)malloc((size_t)N_raw * sizeof(uint32_t));
    p.y = (double *)malloc((size_t)N_raw * sizeof(double));
    if (!p.w || !p.f || !p.y) return 3;
    memcpy(p.w, w_in, (size_t)N_raw * sizeof(uint32_t));
    memcpy(p.f, f_in, (size_t)N_raw * sizeof(uint32_t));
    memcpy(p.y, y_in, (size_t)N_raw * sizeof(double));

    uint32_t max_nv = W_raw + F_raw;
    uint32_t *uf_parent = (uint32_t *)malloc((size_t)max_nv * sizeof(uint32_t));
    uint32_t *uf_sz = (uint32_t *)malloc((size_t)max_nv * sizeof(uint32_t));
    uint32_t *comp_cnt = (uint32_t *)malloc((size_t)max_nv * sizeof(uint32_t));
    int32_t *w_map = (int32_t *)malloc((size_t)W_raw * sizeof(int32_t));
    int32_t *f_map = (int32_t *)malloc((size_t)F_raw * sizeof(int32_t));
    if (!uf_parent || !uf_sz || !comp_cnt || !w_map || !f_map) return 3;

    // Phase 1: Largest Connected Component
    extract_largest_cc(&p, uf_parent, uf_sz, comp_cnt, w_map, f_map);
    uint32_t N_cc = p.N, W_cc = p.W, F_cc = p.F;
    if (N_cc < 2 || W_cc == 0 || F_cc < 2) {
        fprintf(stderr, "Degenerate connected component (N=%u, W=%u, F=%u)\n", N_cc, W_cc, F_cc);
        return 6;
    }

    // Phase 2: Iterative Tarjan Articulation-Point Pruning (LOO Connected Set)
    uint32_t *w_off = (uint32_t *)malloc((size_t)(W_cc + 1) * sizeof(uint32_t));
    uint32_t *w_cur = (uint32_t *)malloc((size_t)W_cc * sizeof(uint32_t));
    uint32_t *w_obs = (uint32_t *)malloc((size_t)N_cc * sizeof(uint32_t));
    uint8_t *bad_w = (uint8_t *)malloc((size_t)W_cc);
    int32_t *m_of_w = (int32_t *)malloc((size_t)W_cc * sizeof(int32_t));
    uint32_t *w_of_m = (uint32_t *)malloc((size_t)W_cc * sizeof(uint32_t));

    uint32_t *adj_off = (uint32_t *)malloc((size_t)(W_cc + F_cc + 1) * sizeof(uint32_t));
    uint32_t *adj_cur = (uint32_t *)malloc((size_t)(W_cc + F_cc) * sizeof(uint32_t));
    uint32_t *adj_to = (uint32_t *)malloc((size_t)(2 * N_cc) * sizeof(uint32_t));
    uint32_t *edge_u = (uint32_t *)malloc((size_t)N_cc * sizeof(uint32_t));
    uint32_t *edge_v = (uint32_t *)malloc((size_t)N_cc * sizeof(uint32_t));

    int32_t *disc = (int32_t *)malloc((size_t)(W_cc + F_cc) * sizeof(int32_t));
    int32_t *low = (int32_t *)malloc((size_t)(W_cc + F_cc) * sizeof(int32_t));
    int32_t *t_parent = (int32_t *)malloc((size_t)(W_cc + F_cc) * sizeof(int32_t));
    uint32_t *t_iter = (uint32_t *)malloc((size_t)(W_cc + F_cc) * sizeof(uint32_t));
    uint32_t *t_stack = (uint32_t *)malloc((size_t)(W_cc + F_cc) * sizeof(uint32_t));
    uint8_t *is_ap = (uint8_t *)malloc((size_t)(W_cc + F_cc));
    int32_t *firm_seen = (int32_t *)malloc((size_t)F_cc * sizeof(int32_t));

    uint32_t loo_iters = 0;
    uint32_t M_final = 0;
    for (;;) {
        uint32_t N = p.N, W = p.W, F = p.F;
        memset(w_off, 0, (size_t)(W + 1) * sizeof(uint32_t));
        for (uint32_t k = 0; k < N; k++) w_off[p.w[k] + 1]++;
        for (uint32_t w = 0; w < W; w++) {
            w_off[w + 1] += w_off[w];
            w_cur[w] = w_off[w];
        }
        for (uint32_t k = 0; k < N; k++) {
            uint32_t w = p.w[k];
            w_obs[w_cur[w]++] = k;
        }

        memset(bad_w, 0, (size_t)W);
        for (uint32_t j = 0; j < F; j++) firm_seen[j] = -1;
        uint32_t M = 0;
        uint32_t E = 0;
        for (uint32_t w = 0; w < W; w++) {
            uint32_t s = w_off[w], e = w_off[w + 1];
            uint32_t tw = e - s;
            m_of_w[w] = -1;
            if (tw <= 1) {
                bad_w[w] = 1;
                continue;
            }
            if (tw == 2) {
                uint32_t f0 = p.f[w_obs[s]];
                uint32_t f1 = p.f[w_obs[s + 1]];
                if (f0 != f1) {
                    uint32_t mid = M++;
                    m_of_w[w] = (int32_t)mid;
                    w_of_m[mid] = w;
                    edge_u[E] = mid;
                    edge_v[E] = f0;
                    E++;
                    edge_u[E] = mid;
                    edge_v[E] = f1;
                    E++;
                }
            } else {
                uint32_t f0 = p.f[w_obs[s]];
                int is_m = 0;
                for (uint32_t idx = s + 1; idx < e; idx++) {
                    if (p.f[w_obs[idx]] != f0) {
                        is_m = 1;
                        break;
                    }
                }
                if (is_m) {
                    uint32_t mid = M++;
                    m_of_w[w] = (int32_t)mid;
                    w_of_m[mid] = w;
                    for (uint32_t idx = s; idx < e; idx++) {
                        uint32_t fj = p.f[w_obs[idx]];
                        if (firm_seen[fj] != (int32_t)w) {
                            firm_seen[fj] = (int32_t)w;
                            edge_u[E] = mid;
                            edge_v[E] = fj;
                            E++;
                        }
                    }
                }
            }
        }
        M_final = M;

        uint32_t NV = M + F;
        memset(adj_off, 0, (size_t)(NV + 1) * sizeof(uint32_t));
        for (uint32_t e = 0; e < E; e++) {
            adj_off[edge_u[e] + 1]++;
            adj_off[M + edge_v[e] + 1]++;
        }
        for (uint32_t v = 0; v < NV; v++) {
            adj_off[v + 1] += adj_off[v];
            adj_cur[v] = adj_off[v];
        }
        for (uint32_t e = 0; e < E; e++) {
            uint32_t u = edge_u[e];
            uint32_t v = M + edge_v[e];
            adj_to[adj_cur[u]++] = v;
            adj_to[adj_cur[v]++] = u;
        }

        for (uint32_t v = 0; v < NV; v++) {
            disc[v] = -1;
            t_parent[v] = -1;
            is_ap[v] = 0;
        }
        int32_t timer = 0;
        for (uint32_t start = 0; start < NV; start++) {
            if (disc[start] != -1 || adj_off[start] == adj_off[start + 1]) continue;
            uint32_t sp = 0;
            t_stack[sp++] = start;
            t_iter[start] = adj_off[start];
            disc[start] = low[start] = timer++;
            uint32_t root_children = 0;
            while (sp > 0) {
                uint32_t u = t_stack[sp - 1];
                uint32_t idx = t_iter[u];
                if (idx < adj_off[u + 1]) {
                    t_iter[u] = idx + 1;
                    uint32_t v = adj_to[idx];
                    if (disc[v] == -1) {
                        t_parent[v] = (int32_t)u;
                        if (u == start) root_children++;
                        disc[v] = low[v] = timer++;
                        t_iter[v] = adj_off[v];
                        t_stack[sp++] = v;
                    } else if ((int32_t)v != t_parent[u]) {
                        if (disc[v] < low[u]) low[u] = disc[v];
                    }
                } else {
                    sp--;
                    int32_t par = t_parent[u];
                    if (par != -1) {
                        if (low[u] < low[par]) low[par] = low[u];
                        if ((uint32_t)par != start && low[u] >= disc[par]) {
                            is_ap[par] = 1;
                        }
                    }
                }
            }
            if (root_children > 1) is_ap[start] = 1;
        }

        uint32_t n_bad = 0;
        for (uint32_t m = 0; m < M; m++) {
            if (is_ap[m]) bad_w[w_of_m[m]] = 1;
        }
        for (uint32_t w = 0; w < W; w++) {
            if (bad_w[w]) n_bad++;
        }
        if (n_bad == 0) break;

        loo_iters++;
        for (uint32_t i = 0; i < W; i++) w_map[i] = -1;
        for (uint32_t i = 0; i < F; i++) f_map[i] = -1;
        uint32_t newN = 0, newW = 0, newF = 0;
        for (uint32_t k = 0; k < N; k++) {
            uint32_t ow = p.w[k];
            if (!bad_w[ow]) {
                uint32_t of = p.f[k];
                if (w_map[ow] < 0) w_map[ow] = (int32_t)(newW++);
                if (f_map[of] < 0) f_map[of] = (int32_t)(newF++);
                p.w[newN] = (uint32_t)w_map[ow];
                p.f[newN] = (uint32_t)f_map[of];
                p.y[newN] = p.y[k];
                newN++;
            }
        }
        p.N = newN;
        p.W = newW;
        p.F = newF;
        extract_largest_cc(&p, uf_parent, uf_sz, comp_cnt, w_map, f_map);
        if (p.N < 2 || p.W == 0 || p.F < 2) {
            fprintf(stderr, "Degenerate LOO set after pruning (N=%u, W=%u, F=%u)\n", p.N, p.W, p.F);
            return 6;
        }
    }

    uint32_t N = p.N, W = p.W, F = p.F;
    if (N < 2 || W == 0 || F < 2) {
        fprintf(stderr, "Degenerate LOO set (N=%u, W=%u, F=%u)\n", N, W, F);
        return 6;
    }
    uint32_t F0 = F - 1;
    uint32_t ld = (F0 + 3U) & ~3U;  // multiple of 4 doubles (32B aligned)

    // Phase 3: Build Schur-complement Laplacian L0 (dense + CSR) and RHS r
    double *L0 = (double *)calloc((size_t)F0 * ld, sizeof(double));
    double *rhs = (double *)calloc((size_t)ld, sizeof(double));
    double *nf_orig = (double *)calloc((size_t)ld, sizeof(double));
    double *y_bar_w = (double *)malloc((size_t)W * sizeof(double));

    for (uint32_t k = 0; k < N; k++) {
        uint32_t fj = p.f[k];
        if (fj < F0) nf_orig[fj] += 1.0;
    }
    for (uint32_t w = 0; w < W; w++) {
        uint32_t s = w_off[w], e = w_off[w + 1];
        uint32_t tw = e - s;
        double inv_tw = 1.0 / (double)tw;
        double sum_y = 0.0;
        for (uint32_t idx = s; idx < e; idx++) sum_y += p.y[w_obs[idx]];
        double ybar = sum_y * inv_tw;
        y_bar_w[w] = ybar;
        for (uint32_t idx = s; idx < e; idx++) {
            uint32_t k = w_obs[idx];
            uint32_t fi = p.f[k];
            if (fi < F0) {
                rhs[fi] += p.y[k] - ybar;
                L0[(size_t)fi * ld + fi] += 1.0;
            }
        }
        for (uint32_t a = s; a < e; a++) {
            uint32_t fa = p.f[w_obs[a]];
            if (fa >= F0) continue;
            double *row = L0 + (size_t)fa * ld;
            for (uint32_t b = s; b < e; b++) {
                uint32_t fb = p.f[w_obs[b]];
                if (fb < F0) row[fb] -= inv_tw;
            }
        }
    }

    // Extract sparse CSR of L0 for PCG AKM solve + Reverse-BFS ordering
    uint32_t *csr_row = (uint32_t *)malloc((size_t)(F0 + 1) * sizeof(uint32_t));
    uint32_t nnz = 0;
    for (uint32_t i = 0; i < F0; i++) {
        csr_row[i] = nnz;
        const double *row = L0 + (size_t)i * ld;
        for (uint32_t j = 0; j < F0; j++) {
            if (row[j] != 0.0) nnz++;
        }
    }
    csr_row[F0] = nnz;
    uint32_t *csr_col = (uint32_t *)malloc((size_t)nnz * sizeof(uint32_t));
    double *csr_val = (double *)malloc((size_t)nnz * sizeof(double));
    double *inv_diag = (double *)calloc((size_t)ld, sizeof(double));
    uint32_t pos = 0;
    for (uint32_t i = 0; i < F0; i++) {
        const double *row = L0 + (size_t)i * ld;
        if (!(row[i] > 1e-14)) {
            fprintf(stderr, "Non-positive Schur Laplacian diagonal at firm %u\n", i);
            return 6;
        }
        inv_diag[i] = 1.0 / row[i];
        for (uint32_t j = 0; j < F0; j++) {
            if (row[j] != 0.0) {
                csr_col[pos] = j;
                csr_val[pos] = row[j];
                pos++;
            }
        }
    }

    // Jacobi-PCG for L0 * psi0 = rhs
    double *psi = (double *)calloc((size_t)(ld + 4), sizeof(double));
    double *r_vec = (double *)calloc((size_t)ld, sizeof(double));
    double *z_vec = (double *)calloc((size_t)ld, sizeof(double));
    double *p_vec = (double *)calloc((size_t)ld, sizeof(double));
    double *ap_vec = (double *)calloc((size_t)ld, sizeof(double));

    double r0_norm2 = 0.0, rz = 0.0;
    for (uint32_t i = 0; i < F0; i++) {
        double ri = rhs[i];
        r_vec[i] = ri;
        r0_norm2 += ri * ri;
        double zi = inv_diag[i] * ri;
        z_vec[i] = zi;
        p_vec[i] = zi;
        rz += ri * zi;
    }
    if (!isfinite(r0_norm2) || !isfinite(rz)) return 6;
    double tol2 = 1e-26 * r0_norm2;
    uint32_t pcg_iters = 0;
    int pcg_converged = 0;
    for (uint32_t it = 0; it <= 5000; it++) {
        double r_norm2 = 0.0;
        for (uint32_t i = 0; i < F0; i++) r_norm2 += r_vec[i] * r_vec[i];
        if (!isfinite(r_norm2)) return 6;
        if (r_norm2 <= tol2) {
            pcg_converged = 1;
            break;
        }
        if (it == 5000) break;
        pcg_iters++;

        double pAp = 0.0;
        for (uint32_t i = 0; i < F0; i++) {
            double s = 0.0;
            uint32_t rs = csr_row[i], re = csr_row[i + 1];
            for (uint32_t idx = rs; idx < re; idx++) {
                s += csr_val[idx] * p_vec[csr_col[idx]];
            }
            ap_vec[i] = s;
            pAp += p_vec[i] * s;
        }
        if (!(pAp > 0.0) || !(rz > 0.0)) return 6;
        double alpha_cg = rz / pAp;
        double rz_new = 0.0;
        for (uint32_t i = 0; i < F0; i++) {
            psi[i] += alpha_cg * p_vec[i];
            double ri = r_vec[i] - alpha_cg * ap_vec[i];
            r_vec[i] = ri;
            double zi = inv_diag[i] * ri;
            z_vec[i] = zi;
            rz_new += ri * zi;
        }
        if (!isfinite(rz_new)) return 6;
        double beta_cg = rz_new / rz;
        for (uint32_t i = 0; i < F0; i++) {
            p_vec[i] = z_vec[i] + beta_cg * p_vec[i];
        }
        rz = rz_new;
    }
    if (!pcg_converged) {
        fprintf(stderr, "Jacobi-PCG did not converge within 5000 iterations\n");
        return 6;
    }
    psi[F0] = 0.0;

    // Recover worker effects & plug-in variance decomposition
    double *alpha = (double *)malloc((size_t)W * sizeof(double));
    for (uint32_t w = 0; w < W; w++) {
        uint32_t s = w_off[w], e = w_off[w + 1];
        double sum_p = 0.0;
        for (uint32_t idx = s; idx < e; idx++) sum_p += psi[p.f[w_obs[idx]]];
        alpha[w] = y_bar_w[w] - sum_p / (double)(e - s);
    }

    double *resid = (double *)malloc((size_t)N * sizeof(double));
    double mean_y = 0.0, mean_pe = 0.0, mean_fe = 0.0;
    for (uint32_t k = 0; k < N; k++) {
        double yk = p.y[k];
        double pek = alpha[p.w[k]];
        double fek = psi[p.f[k]];
        mean_y += yk;
        mean_pe += pek;
        mean_fe += fek;
        resid[k] = yk - pek - fek;
    }
    double invN = 1.0 / (double)N;
    mean_y *= invN;
    mean_pe *= invN;
    mean_fe *= invN;

    double ss_y = 0.0, ss_pe = 0.0, ss_fe = 0.0, ss_ap = 0.0, ss_e = 0.0;
    for (uint32_t k = 0; k < N; k++) {
        double dy = p.y[k] - mean_y;
        double da = alpha[p.w[k]] - mean_pe;
        double dp = psi[p.f[k]] - mean_fe;
        double ek = resid[k];
        ss_y += dy * dy;
        ss_pe += da * da;
        ss_fe += dp * dp;
        ss_ap += da * dp;
        ss_e += ek * ek;
    }
    double dof = (double)(N - 1);
    double var_y = ss_y / dof;
    double var_alpha_pi = ss_pe / dof;
    double var_psi_pi = ss_fe / dof;
    double cov_ap_pi = ss_ap / dof;
    double corr_ap_pi = (var_alpha_pi > 0.0 && var_psi_pi > 0.0)
                        ? (cov_ap_pi / sqrt(var_alpha_pi * var_psi_pi))
                        : NAN;
    double r2_akm = (ss_y > 0.0) ? (1.0 - ss_e / ss_y) : NAN;

    // Phase 4a: 2-pass Reverse-BFS ordering of L0 to minimize Cholesky fill-in
    uint8_t *vis = (uint8_t *)malloc((size_t)F0);
    uint32_t *q1 = (uint32_t *)malloc((size_t)F0 * sizeof(uint32_t));
    uint32_t *q2 = (uint32_t *)malloc((size_t)F0 * sizeof(uint32_t));
    uint32_t *inv_perm = (uint32_t *)malloc((size_t)(F + 1) * sizeof(uint32_t));
    uint32_t u0 = 0, min_deg = 0xFFFFFFFFU;
    for (uint32_t i = 0; i < F0; i++) {
        uint32_t d = csr_row[i + 1] - csr_row[i];
        if (d < min_deg) {
            min_deg = d;
            u0 = i;
        }
    }
    bfs_order(F0, csr_row, csr_col, u0, vis, q1);
    bfs_order(F0, csr_row, csr_col, q1[F0 - 1], vis, q2);
    for (uint32_t i = 0; i < F0; i++) {
        uint32_t orig = q2[F0 - 1 - i];
        inv_perm[orig] = i;
    }
    inv_perm[F0] = F0;

    // Build permuted L0 (lower triangle) + envelope first_nz[i] + permuted nf
    memset(L0, 0, (size_t)F0 * ld * sizeof(double));
    uint32_t *first_nz = (uint32_t *)malloc((size_t)F0 * sizeof(uint32_t));
    double *nf = (double *)calloc((size_t)ld, sizeof(double));
    for (uint32_t i = 0; i < F0; i++) first_nz[i] = i;
    for (uint32_t orig_r = 0; orig_r < F0; orig_r++) {
        uint32_t pr = inv_perm[orig_r];
        nf[pr] = nf_orig[orig_r];
        uint32_t rs = csr_row[orig_r], re = csr_row[orig_r + 1];
        for (uint32_t idx = rs; idx < re; idx++) {
            uint32_t pc = inv_perm[csr_col[idx]];
            if (pc <= pr) {
                L0[(size_t)pr * ld + pc] = csr_val[idx];
                if (pc < first_nz[pr]) first_nz[pr] = pc;
            }
        }
    }

    // Phase 4b: Envelope-tracked Cholesky L0 = C * C' (exact!)
    for (uint32_t i = 0; i < F0; i++) {
        double *ci = L0 + (size_t)i * ld;
        uint32_t fi_nz = first_nz[i];
        for (uint32_t j = fi_nz; j < i; j++) {
            const double *cj = L0 + (size_t)j * ld;
            uint32_t k0 = (fi_nz > first_nz[j]) ? fi_nz : first_nz[j];
            double s = 0.0;
            for (uint32_t k = k0; k < j; k++) s += ci[k] * cj[k];
            ci[j] = (ci[j] - s) / cj[j];
        }
        double diag_s = 0.0;
        for (uint32_t k = fi_nz; k < i; k++) diag_s += ci[k] * ci[k];
        double piv = ci[i] - diag_s;
        if (!(piv > 1e-14)) {
            fprintf(stderr, "Non-positive Cholesky pivot at row %u\n", i);
            return 6;
        }
        ci[i] = sqrt(piv);
    }

    // Phase 4c: Lower-triangular inverse U = C^-1 with exact zero-skip!
    double *U = (double *)calloc((size_t)F0 * ld, sizeof(double));
    for (uint32_t i = 0; i < F0; i++) {
        const double *ci = L0 + (size_t)i * ld;
        double *ui = U + (size_t)i * ld;
        double inv_d = 1.0 / ci[i];
        ui[i] = inv_d;
        for (uint32_t m = first_nz[i]; m < i; m++) {
            double cim = ci[m];
            if (cim == 0.0) continue;
            double scale = -cim * inv_d;
            const double *um = U + (size_t)m * ld;
            for (uint32_t j = 0; j <= m; j++) {
                ui[j] += scale * um[j];
            }
        }
    }

    // Phase 4d: Transpose W = U' (upper triangular) and symmetric Q = W * W'
    double *W_mat = L0;
    memset(W_mat, 0, (size_t)F0 * ld * sizeof(double));
    for (uint32_t i = 0; i < F0; i++) {
        const double *ui = U + (size_t)i * ld;
        for (uint32_t j = 0; j <= i; j++) {
            W_mat[(size_t)j * ld + i] = ui[j];
        }
    }

    double *Q = (double *)calloc((size_t)F * ld, sizeof(double));
    for (uint32_t jb = 0; jb < F0; jb += 64) {
        uint32_t j_end = (jb + 64 < F0) ? (jb + 64) : F0;
        for (uint32_t i = 0; i < j_end; i++) {
            const double *wi = W_mat + (size_t)i * ld;
            double *qi = Q + (size_t)i * ld;
            uint32_t j = (jb > i) ? jb : i;
            for (; j + 3 < j_end; j += 4) {
                const double *w0 = W_mat + (size_t)(j + 0) * ld;
                const double *w1 = W_mat + (size_t)(j + 1) * ld;
                const double *w2 = W_mat + (size_t)(j + 2) * ld;
                const double *w3 = W_mat + (size_t)(j + 3) * ld;
                double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
                for (uint32_t k = j; k < F0; k++) {
                    double x = wi[k];
                    s0 += x * w0[k];
                    s1 += x * w1[k];
                    s2 += x * w2[k];
                    s3 += x * w3[k];
                }
                qi[j + 0] = s0;
                Q[(size_t)(j + 0) * ld + i] = s0;
                qi[j + 1] = s1;
                Q[(size_t)(j + 1) * ld + i] = s1;
                qi[j + 2] = s2;
                Q[(size_t)(j + 2) * ld + i] = s2;
                qi[j + 3] = s3;
                Q[(size_t)(j + 3) * ld + i] = s3;
            }
            for (; j < j_end; j++) {
                const double *wj = W_mat + (size_t)j * ld;
                double s = 0.0;
                for (uint32_t k = j; k < F0; k++) s += wi[k] * wj[k];
                qi[j] = s;
                Q[(size_t)j * ld + i] = s;
            }
        }
    }

    // Phase 4e: Exact per-observation leverages P_ii and KSS bias terms
    double *qm = (double *)calloc((size_t)F, sizeof(double));
    for (uint32_t i = 0; i < F0; i++) {
        const double *qi = Q + (size_t)i * ld;
        double s = 0.0;
        for (uint32_t j = 0; j < F0; j++) s += qi[j] * nf[j];
        qm[i] = s * invN;
    }

    double *Pii = (double *)malloc((size_t)N * sizeof(double));
    double *qbar = (double *)malloc((size_t)ld * sizeof(double));
    double *ptilde = (double *)malloc((size_t)ld * sizeof(double));

    double bias_fe = 0.0, bias_cov = 0.0, bias_pe = 0.0;
    double pii_min = 1.0, pii_max = 0.0, pii_sum = 0.0;

    for (uint32_t w = 0; w < W; w++) {
        uint32_t s = w_off[w], e = w_off[w + 1];
        uint32_t tw = e - s;
        double inv_tw = 1.0 / (double)tw;

        uint32_t f0 = p.f[w_obs[s]];
        int is_mover = 0;
        for (uint32_t idx = s + 1; idx < e; idx++) {
            if (p.f[w_obs[idx]] != f0) {
                is_mover = 1;
                break;
            }
        }
        if (!is_mover) {
            double p_val = inv_tw;
            double b_pe_val = inv_tw - invN;
            if (p_val < pii_min) pii_min = p_val;
            if (p_val > pii_max) pii_max = p_val;
            if (!(1.0 - p_val > 1e-12)) return 6;
            double denom_inv = 1.0 / (1.0 - p_val);
            for (uint32_t idx = s; idx < e; idx++) {
                uint32_t k = w_obs[idx];
                Pii[k] = p_val;
                pii_sum += p_val;
                double sig2 = p.y[k] * resid[k] * denom_inv;
                bias_pe += b_pe_val * sig2;
            }
        } else if (tw == 2) {
            uint32_t k0 = w_obs[s], k1 = w_obs[s + 1];
            uint32_t j1 = inv_perm[p.f[k0]], j2 = inv_perm[p.f[k1]];
            const double *q1 = Q + (size_t)j1 * ld;
            const double *q2 = Q + (size_t)j2 * ld;
            double q11 = (j1 < F0) ? q1[j1] : 0.0;
            double q22 = (j2 < F0) ? q2[j2] : 0.0;
            double q12 = (j1 < F0 && j2 < F0) ? q1[j2] : 0.0;
            double reff = q11 + q22 - 2.0 * q12;
            double p_val = 0.5 + 0.25 * reff;

            double s1 = 0.0, s2 = 0.0;
            for (uint32_t j = 0; j < F0; j++) {
                double diff = q1[j] - q2[j];
                double nd = nf[j] * diff;
                s1 += nd;
                s2 += nd * diff;
            }
            double b_fe = 0.25 * (s2 - (s1 * s1) * invN);
            double lin0 = 0.25 * (q11 - q22) - 0.5 * (qm[j1] - qm[j2]);
            double lin1 = -lin0;
            double dp = p_val - 0.5;

            if (p_val < pii_min) pii_min = p_val;
            if (p_val > pii_max) pii_max = p_val;
            Pii[k0] = p_val;
            Pii[k1] = p_val;
            pii_sum += 2.0 * p_val;

            if (!(1.0 - p_val > 1e-12)) return 6;
            double denom_inv = 1.0 / (1.0 - p_val);
            double sig0 = p.y[k0] * resid[k0] * denom_inv;
            double sig1 = p.y[k1] * resid[k1] * denom_inv;

            bias_fe += b_fe * (sig0 + sig1);
            bias_cov += (lin0 - b_fe + dp) * sig0 + (lin1 - b_fe + dp) * sig1;
            double c_pe = 0.5 - invN;
            bias_pe += (c_pe - 2.0 * lin0 + b_fe - dp) * sig0
                     + (c_pe - 2.0 * lin1 + b_fe - dp) * sig1;
        } else {
            for (uint32_t j = 0; j < F0; j++) qbar[j] = 0.0;
            for (uint32_t idx = s; idx < e; idx++) {
                uint32_t pf = inv_perm[p.f[w_obs[idx]]];
                const double *qf = Q + (size_t)pf * ld;
                for (uint32_t j = 0; j < F0; j++) qbar[j] += qf[j];
            }
            for (uint32_t j = 0; j < F0; j++) qbar[j] *= inv_tw;

            for (uint32_t idx = s; idx < e; idx++) {
                uint32_t k = w_obs[idx];
                uint32_t fk = inv_perm[p.f[k]];
                const double *qf = Q + (size_t)fk * ld;
                double s1 = 0.0, s2 = 0.0;
                for (uint32_t j = 0; j < F0; j++) {
                    double pt = qf[j] - qbar[j];
                    ptilde[j] = pt;
                    double nd = nf[j] * pt;
                    s1 += nd;
                    s2 += nd * pt;
                }
                double fbar_dot = 0.0;
                for (uint32_t m = s; m < e; m++) {
                    uint32_t fm = inv_perm[p.f[w_obs[m]]];
                    if (fm < F0) fbar_dot += ptilde[fm];
                }
                fbar_dot *= inv_tw;
                double pt_fk = (fk < F0) ? ptilde[fk] : 0.0;
                double p_val = inv_tw + pt_fk - fbar_dot;
                double b_fe = s2 - (s1 * s1) * invN;
                double lin = fbar_dot - s1 * invN;
                double dp = p_val - inv_tw;
                double b_cov = lin - b_fe + dp;
                double b_pe = (inv_tw - invN) - 2.0 * lin + b_fe - dp;

                if (p_val < pii_min) pii_min = p_val;
                if (p_val > pii_max) pii_max = p_val;
                Pii[k] = p_val;
                pii_sum += p_val;

                if (!(1.0 - p_val > 1e-12)) return 6;
                double sig2 = p.y[k] * resid[k] / (1.0 - p_val);
                bias_fe += b_fe * sig2;
                bias_cov += b_cov * sig2;
                bias_pe += b_pe * sig2;
            }
        }
    }

    double var_psi_kss = var_psi_pi - bias_fe / dof;
    double cov_ap_kss = cov_ap_pi - bias_cov / dof;
    double var_alpha_kss = var_alpha_pi - bias_pe / dof;
    double corr_ap_kss = (var_alpha_kss > 0.0 && var_psi_kss > 0.0)
                         ? (cov_ap_kss / sqrt(var_alpha_kss * var_psi_kss))
                         : NAN;

    uint64_t t_end = read_cntvct();
    double compute_ms = (double)(t_end - t_start) * 1000.0 / (double)freq;

    if (argc >= 3) {
        FILE *fp = fopen(argv[2], "wb");
        if (!fp) {
            perror("fopen pii_out");
            return 4;
        }
        fwrite(Pii, sizeof(double), (size_t)N, fp);
        fclose(fp);
    }

    printf("n_raw=%u\n", N_raw);
    printf("w_raw=%u\n", W_raw);
    printf("f_raw=%u\n", F_raw);
    printf("n_cc=%u\n", N_cc);
    printf("w_cc=%u\n", W_cc);
    printf("f_cc=%u\n", F_cc);
    printf("n_loo=%u\n", N);
    printf("w_loo=%u\n", W);
    printf("f_loo=%u\n", F);
    printf("m_loo=%u\n", M_final);
    printf("loo_iters=%u\n", loo_iters);
    printf("pcg_iters=%u\n", pcg_iters);
    printf("var_y=%.17g\n", var_y);
    printf("var_psi_pi=%.17g\n", var_psi_pi);
    printf("var_alpha_pi=%.17g\n", var_alpha_pi);
    printf("cov_ap_pi=%.17g\n", cov_ap_pi);
    printf("corr_ap_pi=%.17g\n", corr_ap_pi);
    printf("r2_akm=%.17g\n", r2_akm);
    printf("var_psi_kss=%.17g\n", var_psi_kss);
    printf("var_alpha_kss=%.17g\n", var_alpha_kss);
    printf("cov_ap_kss=%.17g\n", cov_ap_kss);
    printf("corr_ap_kss=%.17g\n", corr_ap_kss);
    printf("pii_min=%.17g\n", pii_min);
    printf("pii_max=%.17g\n", pii_max);
    printf("pii_sum=%.17g\n", pii_sum);
    printf("compute_ms=%.17g\n", compute_ms);

    return 0;
}
