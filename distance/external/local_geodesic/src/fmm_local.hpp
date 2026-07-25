// fmm_local.hpp — Localized, parallel, single-source-per-vertex geodesic FMM.
//
// Design (see plans/plan_local_geodesic_neighbors_2026-06-30.md):
//   * The per-vertex stencil structure (incl. obtuse-angle virtual splitting) is
//     built ONCE by reusing the proven Kimmel-Sethian construction from the repo
//     FMM (InitGraph/Split in march.hpp/globals.hpp). It is geometry-only and
//     source-independent, so it is shared READ-ONLY across threads (the mesh is
//     never copied per source).
//   * For each source vertex we run a localized Fast Marching restricted to its
//     topological ring-(R+margin) BFS region and TERMINATE EARLY once all ring-R
//     neighbors are finalized. Per-thread mutable scratch (U / state / region) is
//     reset in O(region), not O(V), between sources.
//   * Output is CSR: for each (row) vertex, its ring-R neighbors (self excluded),
//     globally indexed, sorted ascending by geodesic distance, with hop ids.
//
// Distances use the repo FMM sentinel MAX_DISTANCE (=999) as "infinity"; local
// ring patches are always far below it. Unreachable targets are returned as +Inf.

#pragma once
#include "globals.hpp"
#include "march.hpp"

#include <vector>
#include <queue>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <limits>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace localgeo {

// ---- Result: CSR over rows (rows == #source vertices requested) -------------
struct RingGeoResult {
    std::vector<int64_t> indptr;            // (rows + 1)
    std::vector<int64_t> neighbor_indices;  // (nnz,)  global vertex ids
    std::vector<float>   distances;         // (nnz,)  geodesic from center; +Inf if unreachable
    std::vector<int16_t> hops;              // (nnz,)  topological ring id (1..R)
    std::vector<int64_t> row_vertices;      // (rows,) row -> source vertex id
    int64_t n_unreachable = 0;              // diagnostic: # of +Inf entries emitted
};

// ---- Shared read-only mesh structure ---------------------------------------
struct SharedMesh {
    int V = 0;
    std::vector<int64_t> st_ptr;   // (V+1) CSR pointers into st
    std::vector<Stencil> st;       // per-vertex numerical update stencils
    std::vector<int64_t> vn_ptr;   // (V+1) CSR pointers into vn
    std::vector<int>     vn;       // per-vertex "update-target" neighbours
    std::vector<int64_t> adj_ptr;  // (V+1) CSR pointers into adj  (pure 1-ring)
    std::vector<int>     adj;      // pure topological 1-ring (for BFS region)
};

// Build pure topological 1-ring adjacency (CSR) from row-major faces (F,3).
inline void build_adjacency(const int* faces, int F, int V,
                            std::vector<int64_t>& adj_ptr, std::vector<int>& adj) {
    std::vector<std::vector<int>> nb(V);
    auto add = [&](int a, int b) {
        if (a < 0 || a >= V || b < 0 || b >= V) return;
        auto& v = nb[a];
        if (std::find(v.begin(), v.end(), b) == v.end()) v.push_back(b);
    };
    for (int f = 0; f < F; ++f) {
        int a = faces[3 * f + 0], b = faces[3 * f + 1], c = faces[3 * f + 2];
        add(a, b); add(b, a);
        add(b, c); add(c, b);
        add(c, a); add(a, c);
    }
    adj_ptr.assign(V + 1, 0);
    for (int i = 0; i < V; ++i) adj_ptr[i + 1] = adj_ptr[i] + (int64_t)nb[i].size();
    adj.resize(adj_ptr[V]);
    for (int i = 0; i < V; ++i)
        std::copy(nb[i].begin(), nb[i].end(), adj.begin() + adj_ptr[i]);
}

// Build the shared stencil/VN structure by reusing the repo FMM construction.
// TRI_colmajor must be the (3*tnum) column-major triangle index buffer expected
// by FastMarchingAlgorithm::CombineVectors (all v0, then all v1, then all v2).
inline SharedMesh build_shared_mesh(const double* X, const double* Y, const double* Z,
                                    const int* TRI_colmajor, int vnum, int tnum,
                                    const int* faces_rowmajor, int F) {
    FastMarchingAlgorithm fma(X, Y, Z, TRI_colmajor, vnum, tnum);  // builds stencils + splits
    SharedMesh m;
    m.V = vnum;
    m.st_ptr.assign(vnum + 1, 0);
    m.vn_ptr.assign(vnum + 1, 0);
    for (int i = 0; i < vnum; ++i) {
        m.st_ptr[i + 1] = m.st_ptr[i] + fma.V[i].si;
        m.vn_ptr[i + 1] = m.vn_ptr[i] + fma.V[i].vn;
    }
    m.st.resize(m.st_ptr[vnum]);
    m.vn.resize(m.vn_ptr[vnum]);
    for (int i = 0; i < vnum; ++i) {
        for (int s = 0; s < fma.V[i].si; ++s) m.st[m.st_ptr[i] + s] = fma.V[i].ST[s];
        for (int k = 0; k < fma.V[i].vn; ++k) m.vn[m.vn_ptr[i] + k] = fma.V[i].VN[k];
    }
    build_adjacency(faces_rowmajor, F, vnum, m.adj_ptr, m.adj);
    return m;
}

// ---- Eikonal stencil update (port of FastMarchingAlgorithm::update) ---------
// Returns the candidate distance for the centre vertex of stencil `s`, given the
// (already-alive) values uk = U[s.v1], ul = U[s.v2]; or MAX_DISTANCE if invalid.
inline double stencil_update(const Stencil& s, double uk, double ul) {
    double u = ul - uk;
    double t;
    if (u >= 0) {
        double c = s.Ctheta_mul_l2_div_l1_minus_one_mul_2;
        if (Quadratic(s.shortcut1_2, u * c, u * u + s.shortcut2_2, &t)
            && (-(u + u) >= c * t)
            && s.Ctheta_mul_l1_div_l2_minus_one_mul_2 * (t - u) <= (u + u))
            return uk + t;
        return MAX_DISTANCE;
    } else {
        double c = s.Ctheta_mul_l1_div_l2_minus_one_mul_2;
        if (Quadratic(s.shortcut1_1, -u * c, u * u + s.shortcut2_1, &t)
            && (u + u >= c * t)
            && s.Ctheta_mul_l2_div_l1_minus_one_mul_2 * (t + u) <= -(u + u))
            return ul + t;
        return MAX_DISTANCE;
    }
}

// ---- Per-thread scratch (O(region) reset between sources) -------------------
struct Scratch {
    std::vector<double>  U;
    std::vector<char>    state;   // 0 = FAR/not finalized, 1 = ALIVE/finalized
    std::vector<char>    inreg;   // region membership
    std::vector<int16_t> hop;     // BFS hop from source (-1 = unset)
    std::vector<int>     region;  // list of touched vertices (for reset)
    explicit Scratch(int V)
        : U(V, MAX_DISTANCE), state(V, 0), inreg(V, 0), hop(V, (int16_t)-1) {}
    void reset() {
        for (int v : region) { U[v] = MAX_DISTANCE; state[v] = 0; inreg[v] = 0; hop[v] = -1; }
        region.clear();
    }
};

// Incremental neighbour update (port of TUpdateNeighbors): recompute U[n] using
// only the stencils of n that involve the just-finalized vertex `a`.
inline double recompute(const SharedMesh& m, const Scratch& sc, int n, int a) {
    double u = sc.U[n];
    for (int64_t e = m.st_ptr[n]; e < m.st_ptr[n + 1]; ++e) {
        const Stencil& s = m.st[e];
        int k = s.v1, l = s.v2;
        if (k == a) {
            u = MIN(u, sc.U[k] + s.l1);
            double t3 = stencil_update(s, sc.U[k], sc.U[l]);
            if (t3 < u) u = t3;
        } else if (l == a) {
            u = MIN(u, sc.U[l] + s.l2);
            double t3 = stencil_update(s, sc.U[k], sc.U[l]);
            if (t3 < u) u = t3;
        }
    }
    return u;
}

// March from a single source `s`; append ring-R neighbours to out_* buffers.
inline void march_source(const SharedMesh& m, Scratch& sc, int s, int R, int margin,
                         bool sort_by_dist,
                         std::vector<int>& out_nbr, std::vector<float>& out_dist,
                         std::vector<int16_t>& out_hop) {
    const int Rm = R + margin;

    // --- BFS region (pure 1-ring), record hop, count ring<=R targets ---------
    sc.inreg[s] = 1; sc.hop[s] = 0; sc.region.push_back(s);
    std::queue<int> bfs; bfs.push(s);
    int numTargets = 0;
    while (!bfs.empty()) {
        int u = bfs.front(); bfs.pop();
        int h = sc.hop[u];
        if (h >= Rm) continue;
        for (int64_t e = m.adj_ptr[u]; e < m.adj_ptr[u + 1]; ++e) {
            int w = m.adj[e];
            if (!sc.inreg[w]) {
                sc.inreg[w] = 1; sc.hop[w] = (int16_t)(h + 1); sc.region.push_back(w);
                if (sc.hop[w] <= R) ++numTargets;
                bfs.push(w);
            }
        }
    }

    // --- localized FMM (lazy-deletion heap), early stop at ring<=R -----------
    using QE = std::pair<double, int>;
    std::priority_queue<QE, std::vector<QE>, std::greater<QE>> pq;
    sc.U[s] = 0.0;
    pq.push({0.0, s});
    int finalized = 0;
    while (!pq.empty()) {
        QE top = pq.top(); pq.pop();
        int a = top.second;
        if (sc.state[a]) continue;       // stale heap entry
        sc.state[a] = 1;                 // finalize; sc.U[a] holds final distance
        if (a != s && sc.hop[a] <= R) {
            if (++finalized == numTargets) break;  // all ring-R targets settled
        }
        for (int64_t e = m.vn_ptr[a]; e < m.vn_ptr[a + 1]; ++e) {
            int n = m.vn[e];
            if (sc.state[n] || !sc.inreg[n]) continue;
            double nu = recompute(m, sc, n, a);
            if (nu < sc.U[n]) { sc.U[n] = nu; pq.push({nu, n}); }
        }
    }

    // --- collect ring-R neighbours (hop in [1, R]) --------------------------
    const float INF = std::numeric_limits<float>::infinity();
    size_t start = out_nbr.size();
    for (int v : sc.region) {
        int h = sc.hop[v];
        if (h >= 1 && h <= R) {
            double d = sc.U[v];
            out_nbr.push_back(v);
            out_dist.push_back(d >= MAX_DISTANCE ? INF : (float)d);
            out_hop.push_back((int16_t)h);
        }
    }
    if (sort_by_dist) {
        size_t cnt = out_nbr.size() - start;
        std::vector<size_t> order(cnt);
        for (size_t i = 0; i < cnt; ++i) order[i] = start + i;
        std::sort(order.begin(), order.end(), [&](size_t i, size_t j) {
            if (out_dist[i] != out_dist[j]) return out_dist[i] < out_dist[j];
            return out_nbr[i] < out_nbr[j];  // stable tie-break by global id
        });
        std::vector<int>     nb(cnt); std::vector<float> ds(cnt); std::vector<int16_t> hp(cnt);
        for (size_t i = 0; i < cnt; ++i) { nb[i] = out_nbr[order[i]]; ds[i] = out_dist[order[i]]; hp[i] = out_hop[order[i]]; }
        std::copy(nb.begin(), nb.end(), out_nbr.begin() + start);
        std::copy(ds.begin(), ds.end(), out_dist.begin() + start);
        std::copy(hp.begin(), hp.end(), out_hop.begin() + start);
    }
}

// ---- Top-level driver: parallel over requested rows ------------------------
inline RingGeoResult compute_ring_geodesics(
        const SharedMesh& m, int R, int margin,
        const int64_t* subset, int64_t nrows_subset,
        int n_threads, bool sort_by_dist) {
    const int64_t nrows = (subset != nullptr) ? nrows_subset : (int64_t)m.V;
    RingGeoResult res;
    res.row_vertices.resize(nrows);
    for (int64_t r = 0; r < nrows; ++r)
        res.row_vertices[r] = (subset != nullptr) ? subset[r] : r;

    // disjoint per-row output buffers (each thread writes its own rows)
    std::vector<std::vector<int>>     nbr(nrows);
    std::vector<std::vector<float>>   dst(nrows);
    std::vector<std::vector<int16_t>> hpv(nrows);

#ifdef _OPENMP
    if (n_threads > 0) omp_set_num_threads(n_threads);
#endif
#pragma omp parallel
    {
        Scratch sc(m.V);
#pragma omp for schedule(dynamic, 64)
        for (int64_t r = 0; r < nrows; ++r) {
            int s = (int)res.row_vertices[r];
            if (s < 0 || s >= m.V) continue;  // invalid id -> empty row
            sc.reset();
            std::vector<int>& on = nbr[r];
            std::vector<float>& od = dst[r];
            std::vector<int16_t>& oh = hpv[r];
            march_source(m, sc, s, R, margin, sort_by_dist, on, od, oh);
        }
    }

    // serialize to CSR
    res.indptr.assign(nrows + 1, 0);
    for (int64_t r = 0; r < nrows; ++r) res.indptr[r + 1] = res.indptr[r] + (int64_t)nbr[r].size();
    int64_t nnz = res.indptr[nrows];
    res.neighbor_indices.resize(nnz);
    res.distances.resize(nnz);
    res.hops.resize(nnz);
    int64_t n_inf = 0;
    for (int64_t r = 0; r < nrows; ++r) {
        int64_t off = res.indptr[r];
        for (size_t i = 0; i < nbr[r].size(); ++i) {
            res.neighbor_indices[off + i] = nbr[r][i];
            res.distances[off + i] = dst[r][i];
            res.hops[off + i] = hpv[r][i];
            if (std::isinf(dst[r][i])) ++n_inf;
        }
    }
    res.n_unreachable = n_inf;
    return res;
}

}  // namespace localgeo
