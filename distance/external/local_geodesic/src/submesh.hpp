// submesh.hpp — exact-geodesic driver via per-source local submesh extraction.
//
// For method="vtp"/"mmp" we do NOT run the localized FMM.  Instead, for each
// requested center vertex we:
//   1. BFS its topological ring-(R+margin) region (same buffer the FMM uses),
//   2. build a small submesh (local vertices + the faces whose 3 corners are all
//      in the region), reindexed to [0, nlocal),
//   3. run the EXACT polyhedral solver (VTP or MMP) on that submesh from the
//      local source, and
//   4. emit the geodesic-from-center distance to every ring-R vertex (hop 1..R),
//      mapped back to global ids — the SAME CSR contract as the FMM path.
//
// margin=2 makes the extracted region large enough that the exact geodesic to a
// ring-R vertex (whose incident faces lie within ring-(R+1)) is not truncated by
// the submesh boundary (validated by the margin-stability test).

#pragma once
#include "fmm_local.hpp"      // localgeo::RingGeoResult
#include "exact_solvers.hpp"  // run_exact_vtp / run_exact_mmp

#include <vector>
#include <queue>
#include <cstdint>
#include <cmath>
#include <limits>
#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace localgeo {

// ---- Topology (1-ring adjacency + vertex->incident-face incidence) ----------
struct MeshTopo {
    int V = 0, F = 0;
    const double* verts = nullptr;   // (V,3) row-major, borrowed
    const int*    faces = nullptr;   // (F,3) row-major, borrowed
    std::vector<int64_t> adj_ptr; std::vector<int> adj;   // pure 1-ring (BFS)
    std::vector<int64_t> vf_ptr;  std::vector<int> vf;    // vertex -> face ids
};

inline MeshTopo build_topo(const double* verts, int V, const int* faces, int F) {
    MeshTopo t; t.V = V; t.F = F; t.verts = verts; t.faces = faces;
    std::vector<std::vector<int>> nb(V), vfaces(V);
    auto add = [&](int a, int b) {
        if (a < 0 || a >= V || b < 0 || b >= V) return;
        auto& v = nb[a];
        if (std::find(v.begin(), v.end(), b) == v.end()) v.push_back(b);
    };
    for (int f = 0; f < F; ++f) {
        int a = faces[3 * f + 0], b = faces[3 * f + 1], c = faces[3 * f + 2];
        add(a, b); add(b, a); add(b, c); add(c, b); add(c, a); add(a, c);
        if (a >= 0 && a < V) vfaces[a].push_back(f);
        if (b >= 0 && b < V) vfaces[b].push_back(f);
        if (c >= 0 && c < V) vfaces[c].push_back(f);
    }
    t.adj_ptr.assign(V + 1, 0);
    for (int i = 0; i < V; ++i) t.adj_ptr[i + 1] = t.adj_ptr[i] + (int64_t)nb[i].size();
    t.adj.resize(t.adj_ptr[V]);
    for (int i = 0; i < V; ++i) std::copy(nb[i].begin(), nb[i].end(), t.adj.begin() + t.adj_ptr[i]);
    t.vf_ptr.assign(V + 1, 0);
    for (int i = 0; i < V; ++i) t.vf_ptr[i + 1] = t.vf_ptr[i] + (int64_t)vfaces[i].size();
    t.vf.resize(t.vf_ptr[V]);
    for (int i = 0; i < V; ++i) std::copy(vfaces[i].begin(), vfaces[i].end(), t.vf.begin() + t.vf_ptr[i]);
    return t;
}

// ---- Per-thread scratch, O(region) reset between sources --------------------
struct ExScratch {
    std::vector<int16_t> hop;    // global -> hop from source (-1 unset)
    std::vector<int>     local;  // global -> submesh-local index (-1 if outside)
    std::vector<int>     touched;
    std::vector<int64_t> face_gen;   // face visited stamp
    int64_t gen = 0;
    ExScratch(int V, int F) : hop(V, (int16_t)-1), local(V, -1), face_gen(F, 0) {}
    void reset() {
        for (int v : touched) { hop[v] = -1; local[v] = -1; }
        touched.clear();
        ++gen;  // invalidate all face stamps in O(1)
    }
};

// Build the ring-(R+margin) submesh around source `s`. Output buffers are cleared
// and refilled. `local_source` is s's index in the submesh (always 0).
inline void extract_submesh(const MeshTopo& t, ExScratch& sc, int s, int R, int margin,
                            std::vector<double>& pts, std::vector<int>& tris,
                            std::vector<int>& loc2glob, std::vector<int16_t>& lhop,
                            int& local_source, int& nlocal, int& nflocal) {
    const int Rm = R + margin;
    loc2glob.clear(); lhop.clear();
    sc.hop[s] = 0; sc.local[s] = 0; sc.touched.push_back(s);
    loc2glob.push_back(s); lhop.push_back(0);
    std::queue<int> bfs; bfs.push(s);
    while (!bfs.empty()) {
        int u = bfs.front(); bfs.pop();
        int h = sc.hop[u];
        if (h >= Rm) continue;
        for (int64_t e = t.adj_ptr[u]; e < t.adj_ptr[u + 1]; ++e) {
            int w = t.adj[e];
            if (sc.local[w] == -1) {
                sc.local[w] = (int)loc2glob.size();
                sc.hop[w] = (int16_t)(h + 1);
                sc.touched.push_back(w);
                loc2glob.push_back(w);
                lhop.push_back((int16_t)(h + 1));
                bfs.push(w);
            }
        }
    }
    nlocal = (int)loc2glob.size();
    local_source = 0;

    pts.resize(3 * (size_t)nlocal);
    for (int i = 0; i < nlocal; ++i) {
        int g = loc2glob[i];
        pts[3 * i + 0] = t.verts[3 * g + 0];
        pts[3 * i + 1] = t.verts[3 * g + 1];
        pts[3 * i + 2] = t.verts[3 * g + 2];
    }

    tris.clear();
    for (int i = 0; i < nlocal; ++i) {
        int g = loc2glob[i];
        for (int64_t e = t.vf_ptr[g]; e < t.vf_ptr[g + 1]; ++e) {
            int f = t.vf[e];
            if (sc.face_gen[f] == sc.gen) continue;  // already emitted
            sc.face_gen[f] = sc.gen;
            int a = t.faces[3 * f + 0], b = t.faces[3 * f + 1], c = t.faces[3 * f + 2];
            int la = sc.local[a], lb = sc.local[b], lc = sc.local[c];
            if (la >= 0 && lb >= 0 && lc >= 0) {
                tris.push_back(la); tris.push_back(lb); tris.push_back(lc);
            }
        }
    }
    nflocal = (int)tris.size() / 3;
}

// Sort a single row's (nbr, dist, hop) ascending by distance, tie-break by id.
inline void sort_row(std::vector<int>& on, std::vector<float>& od, std::vector<int16_t>& oh) {
    size_t cnt = on.size();
    std::vector<size_t> order(cnt);
    for (size_t i = 0; i < cnt; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t i, size_t j) {
        if (od[i] != od[j]) return od[i] < od[j];
        return on[i] < on[j];
    });
    std::vector<int> nb(cnt); std::vector<float> ds(cnt); std::vector<int16_t> hp(cnt);
    for (size_t i = 0; i < cnt; ++i) { nb[i] = on[order[i]]; ds[i] = od[order[i]]; hp[i] = oh[order[i]]; }
    on.swap(nb); od.swap(ds); oh.swap(hp);
}

// ---- Top-level exact driver (method: 1=vtp, 2=mmp) -------------------------
inline RingGeoResult compute_ring_geodesics_exact(
        const MeshTopo& t, int R, int margin,
        const int64_t* subset, int64_t nrows_subset,
        int n_threads, bool sort_by_dist, int method) {
    const int64_t nrows = (subset != nullptr) ? nrows_subset : (int64_t)t.V;
    RingGeoResult res;
    res.row_vertices.resize(nrows);
    for (int64_t r = 0; r < nrows; ++r)
        res.row_vertices[r] = (subset != nullptr) ? subset[r] : r;

    std::vector<std::vector<int>>     nbr(nrows);
    std::vector<std::vector<float>>   dst(nrows);
    std::vector<std::vector<int16_t>> hpv(nrows);

#ifdef _OPENMP
    if (n_threads > 0) omp_set_num_threads(n_threads);
#endif
#pragma omp parallel
    {
        ExScratch sc(t.V, t.F);
        std::vector<double> pts, dist;
        std::vector<int>    tris, loc2glob;
        std::vector<int16_t> lhop;
        const float INF = std::numeric_limits<float>::infinity();
#pragma omp for schedule(dynamic, 16)
        for (int64_t r = 0; r < nrows; ++r) {
            int s = (int)res.row_vertices[r];
            if (s < 0 || s >= t.V) continue;
            sc.reset();
            int local_source = 0, nlocal = 0, nflocal = 0;
            extract_submesh(t, sc, s, R, margin, pts, tris, loc2glob, lhop,
                            local_source, nlocal, nflocal);
            dist.assign((size_t)nlocal, kGeodesicInf);
            if (nflocal > 0) {
                if (method == 1)
                    run_exact_vtp(pts.data(), nlocal, tris.data(), nflocal, local_source, dist.data());
                else
                    run_exact_mmp(pts.data(), nlocal, tris.data(), nflocal, local_source, dist.data());
            }
            std::vector<int>& on = nbr[r];
            std::vector<float>& od = dst[r];
            std::vector<int16_t>& oh = hpv[r];
            for (int i = 0; i < nlocal; ++i) {
                int h = lhop[i];
                if (h >= 1 && h <= R) {
                    double d = dist[i];
                    on.push_back(loc2glob[i]);
                    od.push_back(d >= kInfThreshold ? INF : (float)d);
                    oh.push_back((int16_t)h);
                }
            }
            if (sort_by_dist) sort_row(on, od, oh);
        }
    }

    // serialize to CSR (identical to the FMM path)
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
