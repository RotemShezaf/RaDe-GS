// bindings.cpp — pybind11 wrapper for the localized geodesic neighbour solver.
//
//   import local_geodesic
//   out = local_geodesic.compute_ring_geodesics(vertices, faces, ring=3, ...)
//
// Returns a dict of numpy arrays (CSR): indptr, neighbor_indices, distances,
// hops, row_vertices, plus n_unreachable. See README.md / the module docstring.

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <vector>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <cctype>

#include "fmm_local.hpp"
#include "submesh.hpp"

namespace py = pybind11;

static py::dict compute_ring_geodesics_py(
        py::array_t<double, py::array::c_style | py::array::forcecast> vertices,
        py::array faces,
        int ring,
        int margin,
        py::object vertex_subset,
        int n_threads,
        bool sort_by_distance,
        std::string method) {

    if (ring < 1) throw std::invalid_argument("ring must be >= 1");
    if (margin < 0) throw std::invalid_argument("margin must be >= 0");

    // method: 'fmm' (localized FMM, default) | 'vtp' | 'mmp' (exact on submesh)
    std::string method_l = method;
    for (auto& ch : method_l) ch = (char)std::tolower((unsigned char)ch);
    int method_id;
    if (method_l == "fmm")      method_id = 0;
    else if (method_l == "vtp") method_id = 1;
    else if (method_l == "mmp") method_id = 2;
    else throw std::invalid_argument("method must be one of {'fmm','vtp','mmp'}");

    auto vbuf = vertices.request();
    if (vbuf.ndim != 2 || vbuf.shape[1] != 3)
        throw std::invalid_argument("vertices must have shape (V, 3)");
    const int V = (int)vbuf.shape[0];
    const double* vptr = static_cast<const double*>(vbuf.ptr);

    // X / Y / Z (the repo FMM constructor wants separate coordinate arrays)
    std::vector<double> X(V), Y(V), Z(V);
    for (int i = 0; i < V; ++i) { X[i] = vptr[3 * i + 0]; Y[i] = vptr[3 * i + 1]; Z[i] = vptr[3 * i + 2]; }

    // faces -> int32, accept (F,3) int32/int64
    py::array_t<int32_t, py::array::c_style | py::array::forcecast> f32 = faces;
    auto fbuf = f32.request();
    if (fbuf.ndim != 2 || fbuf.shape[1] != 3)
        throw std::invalid_argument("faces must have shape (F, 3)");
    const int F = (int)fbuf.shape[0];
    const int32_t* fptr = static_cast<const int32_t*>(fbuf.ptr);

    // row-major faces buffer (for 1-ring adjacency)
    std::vector<int> faces_rm(3 * F);
    for (int i = 0; i < 3 * F; ++i) faces_rm[i] = (int)fptr[i];

    // column-major TRI buffer (for CombineVectors: all v0, then v1, then v2)
    std::vector<int> tri_cm(3 * F);
    for (int f = 0; f < F; ++f) {
        tri_cm[0 * F + f] = (int)fptr[3 * f + 0];
        tri_cm[1 * F + f] = (int)fptr[3 * f + 1];
        tri_cm[2 * F + f] = (int)fptr[3 * f + 2];
    }

    // optional vertex subset
    const int64_t* subset = nullptr;
    int64_t nrows_subset = 0;
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> subset_arr;
    if (!vertex_subset.is_none()) {
        subset_arr = py::cast<py::array_t<int64_t, py::array::c_style | py::array::forcecast>>(vertex_subset);
        auto sbuf = subset_arr.request();
        if (sbuf.ndim != 1) throw std::invalid_argument("vertex_subset must be 1-D");
        subset = static_cast<const int64_t*>(sbuf.ptr);
        nrows_subset = (int64_t)sbuf.shape[0];
    }

    localgeo::RingGeoResult res;
    {
        py::gil_scoped_release release;  // heavy C++ work without the GIL
        if (method_id == 0) {
            // Localized FMM (reuses the shared stencil structure).
            localgeo::SharedMesh mesh = localgeo::build_shared_mesh(
                X.data(), Y.data(), Z.data(), tri_cm.data(), V, F, faces_rm.data(), F);
            res = localgeo::compute_ring_geodesics(mesh, ring, margin, subset, nrows_subset,
                                                   n_threads, sort_by_distance);
        } else {
            // Exact (VTP / MMP) on a per-source ring-(R+margin) submesh.
            localgeo::MeshTopo topo = localgeo::build_topo(vptr, V, faces_rm.data(), F);
            res = localgeo::compute_ring_geodesics_exact(topo, ring, margin, subset, nrows_subset,
                                                         n_threads, sort_by_distance, method_id);
        }
    }

    // move results into numpy arrays
    auto to_np_i64 = [](std::vector<int64_t>& v) {
        auto a = py::array_t<int64_t>(v.size());
        std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(int64_t));
        return a;
    };
    auto to_np_f32 = [](std::vector<float>& v) {
        auto a = py::array_t<float>(v.size());
        std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(float));
        return a;
    };
    auto to_np_i16 = [](std::vector<int16_t>& v) {
        auto a = py::array_t<int16_t>(v.size());
        std::memcpy(a.mutable_data(), v.data(), v.size() * sizeof(int16_t));
        return a;
    };

    py::dict out;
    out["indptr"] = to_np_i64(res.indptr);
    out["neighbor_indices"] = to_np_i64(res.neighbor_indices);
    out["distances"] = to_np_f32(res.distances);
    out["hops"] = to_np_i16(res.hops);
    out["row_vertices"] = to_np_i64(res.row_vertices);
    out["n_unreachable"] = res.n_unreachable;
    out["num_vertices"] = V;
    out["ring"] = ring;
    out["margin"] = margin;
    out["method"] = method_l;
    return out;
}

PYBIND11_MODULE(local_geodesic, m) {
    m.doc() =
        "Localized parallel geodesic neighbour solver (FMM). For each requested "
        "mesh vertex, runs a single-source Fast Marching from that vertex, "
        "terminating once all topological ring-R neighbours are finalized "
        "(propagating within ring-(R+margin) as an accuracy buffer), and returns "
        "the geodesic-from-center distance to each ring-R neighbour as CSR.";

    m.def("compute_ring_geodesics", &compute_ring_geodesics_py,
          py::arg("vertices"),
          py::arg("faces"),
          py::arg("ring") = 3,
          py::arg("margin") = 2,
          py::arg("vertex_subset") = py::none(),
          py::arg("n_threads") = -1,
          py::arg("sort_by_distance") = true,
          py::arg("method") = "fmm",
          R"doc(
Compute per-vertex localized geodesic distances to ring-R mesh neighbours.

Parameters
----------
vertices : (V, 3) float64
faces : (F, 3) int32/int64
ring : int                  patch ring R (neighbours returned have hop in 1..R)
margin : int = 2            extra BFS rings used as the accuracy buffer / submesh halo
vertex_subset : (M,) int64 or None   compute only for these vertices (None = all)
n_threads : int = -1        OpenMP threads (-1 = all cores)
sort_by_distance : bool = True   sort each row ascending by geodesic distance
method : str = "fmm"        geodesic solver:
    "fmm" — localized Fast Marching (approximate, fast; default, unchanged);
    "vtp" — EXACT VTP-optimized polyhedral geodesic on the ring-(R+margin) submesh;
    "mmp" — EXACT MMP (Surazhsky-Kirsanov-Gortler) on the same submesh.
    "vtp"/"mmp" give bias-free geodesics (no FMM approximation) at higher cost.

Returns
-------
dict with CSR arrays:
  indptr (rows+1) int64, neighbor_indices (nnz) int64 [global, self-excluded],
  distances (nnz) float32 [+Inf if unreachable], hops (nnz) int16 [1..R],
  row_vertices (rows) int64, plus n_unreachable, num_vertices, ring, margin, method.
)doc");
}
