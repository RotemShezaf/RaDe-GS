// exact_mmp.cpp — original EXACT MMP geodesic on a submesh, single source.
//
// Vendored from pygeodesic/geodesic_kirsanov/ (Danil Kirsanov's implementation of
// the Surazhsky-Kirsanov-Gortler / Mitchell-Mount-Papadimitriou exact algorithm),
// copied into geolib_mmp/.  Same ODR-isolation scheme as exact_vtp.cpp, wrapped in
// the outer namespace `lg_mmp` (see that file's header comment for the rationale).

// --- std headers at global scope (superset used by BOTH vendored libs) -------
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

// --- vendored Kirsanov MMP library, isolated in lg_mmp:: ---------------------
namespace lg_mmp {
#include "geolib_mmp/geodesic_mesh.h"
#include "geolib_mmp/geodesic_algorithm_exact.h"
}  // namespace lg_mmp

namespace localgeo {

void run_exact_mmp(const double* pts, int nv, const int* tris, int nf,
                   int src, double* out_dist) {
    double* p = const_cast<double*>(pts);
    int* t = const_cast<int*>(tris);

    lg_mmp::geodesic::Mesh mesh;
    mesh.initialize_mesh_data((unsigned)nv, p, (unsigned)nf, t);

    lg_mmp::geodesic::GeodesicAlgorithmExact alg(&mesh);

    // Kirsanov's API propagates from a vector of SurfacePoint sources and reads
    // per-vertex distances via best_source (the exact algorithm does not store a
    // geodesic_distance on the Vertex the way VTP does).
    std::vector<lg_mmp::geodesic::SurfacePoint> sources;
    sources.push_back(lg_mmp::geodesic::SurfacePoint(&mesh.vertices()[src]));
    alg.propagate(sources);  // single source, covers the (small) submesh

    std::vector<lg_mmp::geodesic::Vertex>& vs = mesh.vertices();
    for (int i = 0; i < nv; ++i) {
        lg_mmp::geodesic::SurfacePoint pt(&vs[i]);
        double d = kGeodesicInf;
        alg.best_source(pt, d);  // nearest (only) source distance
        out_dist[i] = d;
    }
}

}  // namespace localgeo
