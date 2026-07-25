// exact_vtp.cpp — VTP-optimized EXACT geodesic on a submesh, single source.
//
// The vendored VTP library (distance/external/vtp/src/, copied into geolib_vtp/)
// declares `namespace geodesic { class GeodesicAlgorithmExact ... }`.  The MMP
// library (exact_mmp.cpp) declares the SAME names.  To keep them ODR-distinct in
// one extension module we:
//   1. pre-include, at GLOBAL scope, every std header the library uses, so that
//      its own internal `#include <...>` become no-ops (their include guards are
//      already set) and no std symbol is pulled into the wrapper namespace;
//   2. wrap the library headers in an outer namespace `lg_vtp`, giving
//      `lg_vtp::geodesic::...` — link-distinct from `lg_mmp::geodesic::...`.
// Quoted `#include "..."` inside the headers resolve to geolib_vtp/ (the header's
// own directory is searched first), so no shared include path is needed.

// --- (1) std headers at global scope (superset used by BOTH vendored libs) ---
#include <algorithm>
#include <cmath>
#include <math.h>
#include <vector>
#include <list>
#include <set>
#include <queue>
#include <map>
#include <string>
#include <ctime>
#include <time.h>
#include <cassert>
#include <assert.h>
#include <cstddef>
#include <limits>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <memory>
#include <cstdlib>
#include <stdlib.h>
#include <cstdio>
#include <stdio.h>
#include <cstring>

#include "exact_solvers.hpp"

// --- (2) vendored VTP library, isolated in lg_vtp:: --------------------------
namespace lg_vtp {
#include "geolib_vtp/geodesic_mesh.h"
#include "geolib_vtp/geodesic_algorithm_exact.h"
}  // namespace lg_vtp

namespace localgeo {

void run_exact_vtp(const double* pts, int nv, const int* tris, int nf,
                   int src, double* out_dist) {
    // initialize_mesh_data is a template taking (num_v, Points& pts, num_f, Faces& tri)
    // by reference; pass mutable lvalue pointers (it does not modify the data).
    double* p = const_cast<double*>(pts);
    int* t = const_cast<int*>(tris);

    lg_vtp::geodesic::Mesh mesh;
    mesh.initialize_mesh_data((unsigned)nv, p, (unsigned)nf, t);

    lg_vtp::geodesic::GeodesicAlgorithmExact alg(&mesh);
    alg.propagate((unsigned)src);  // single source, covers the (small) submesh

    std::vector<lg_vtp::geodesic::Vertex>& vs = mesh.vertices();
    for (int i = 0; i < nv; ++i) out_dist[i] = vs[i].geodesic_distance();
}

}  // namespace localgeo
