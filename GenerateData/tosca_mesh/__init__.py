"""TOSCA mesh-vertex geodesic track.

A pure-geometry pipeline (no Gaussian splatting) that builds, for each TOSCA
shape, a nested hierarchy of meshes and ground-truth geodesic distances on
them, for training a geodesic transformer on mesh vertices.

Modules
-------
- ``mesh_levels_lib``    : shared library — base selection, CGAL remesh to
  level 0, nested subset decimation (levels 1-6), cotangent-Laplacian normals.
- ``mesh_validation``    : sliver-triangle + nesting-containment validation.
- ``create_mesh_levels`` : CLI driver (one shape per call) for the above.
- ``mesh_geodesic_lib``  : FPS sources, VTP geodesic on level 0, subset transfer.
- ``compute_mesh_geodesic``: CLI driver for geodesic computation + transfer.

See ``plans/plan_tosca_mesh_multilevel_transformer_2026-06-06.md``.
"""
