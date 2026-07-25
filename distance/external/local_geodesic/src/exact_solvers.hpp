// exact_solvers.hpp — declarations for the exact single-source geodesic solvers.
//
// Each solver runs an EXACT polyhedral geodesic on a small (already-extracted)
// submesh from a single source vertex, and writes one distance per submesh
// vertex.  The two implementations live in separate translation units
// (exact_vtp.cpp / exact_mmp.cpp) so their vendored `geodesic::` libraries —
// which share class names — stay ODR-isolated (each is wrapped in its own outer
// namespace, lg_vtp:: / lg_mmp::).
//
//   method="vtp" -> run_exact_vtp : VTP-optimized exact (Qin et al. 2016),
//                                    vendored from distance/external/vtp/src/.
//   method="mmp" -> run_exact_mmp : original exact MMP (Surazhsky-Kirsanov-
//                                    Gortler / Mitchell-Mount-Papadimitriou),
//                                    vendored from pygeodesic/geodesic_kirsanov/.
//
// Both return GEODESIC_INF (=1e100) for vertices unreachable within the submesh.

#pragma once

namespace localgeo {

// Sentinel used by both vendored libraries for "unreachable" (geodesic_constants).
constexpr double kGeodesicInf = 1e100;
// Values >= this are treated as +Inf when emitted.
constexpr double kInfThreshold = 1e50;

// pts   : 3*nv doubles, row-major xyz of the submesh vertices.
// tris  : 3*nf ints, row-major triangle indices (0-based into the submesh).
// src   : submesh-local index of the single source vertex.
// out_dist : length-nv buffer that receives the exact geodesic-from-src distance
//            for every submesh vertex (kGeodesicInf if unreachable).
void run_exact_vtp(const double* pts, int nv, const int* tris, int nf,
                   int src, double* out_dist);
void run_exact_mmp(const double* pts, int nv, const int* tris, int nf,
                   int src, double* out_dist);

}  // namespace localgeo
