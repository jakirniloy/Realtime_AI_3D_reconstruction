"""
Stage 6 – Mesh Reconstruction
Converts labelled point clouds to watertight meshes using:
  A. Poisson Surface Reconstruction (smooth, watertight)
  B. Ball-Pivoting Algorithm (BPA) – faster, preserves edges
  C. Alpha Shapes – good for thin structures (fingers, legs)

Poisson reconstruction:
  Solves ∇²χ = ∇·V  (Poisson equation)
  where V is the oriented normal field from the point cloud.
  Output: implicit isosurface extracted at depth=9 by default.

Normal estimation:
  For each point p, fit a tangent plane to its K nearest neighbours.
  Normal = eigenvector corresponding to smallest eigenvalue of
           the K×3 covariance matrix (PCA approach).
  Orientation: propagate consistently via Riemannian graph.
"""

import numpy as np
import logging
from pathlib import Path
from typing import Optional, Dict

log = logging.getLogger("MeshReconstructor")

try:
    import open3d as o3d
    OPEN3D_OK = True
except ImportError:
    log.warning("open3d not installed.")
    OPEN3D_OK = False


class MeshReconstructor:
    """
    Args:
        output_dir: where to write exported files
        method: 'poisson' | 'bpa' | 'alpha'
        poisson_depth: octree depth (8=fast, 9=default, 11=high quality)
        bpa_radii: ball radii to try in BPA
    """

    def __init__(
        self,
        output_dir: Path = Path("output"),
        method: str = "poisson",
        poisson_depth: int = 9,
        bpa_radii: tuple = (0.005, 0.01, 0.02),
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.method = method
        self.poisson_depth = poisson_depth
        self.bpa_radii = list(bpa_radii)

    def reconstruct(self, labelled_cloud) -> Dict:
        """
        Reconstruct a mesh for each part in the labelled point cloud.

        Returns:
            dict: label → o3d.geometry.TriangleMesh
        """
        if not OPEN3D_OK or labelled_cloud is None:
            return {}

        meshes: Dict = {}

        for label, pcd in labelled_cloud.part_clouds.items():
            if label == "skeleton":
                continue  # skeleton is rendered as lines, not mesh

            mesh = self._reconstruct_single(pcd)
            if mesh is not None:
                meshes[label] = mesh

        return meshes

    def _reconstruct_single(self, pcd) -> Optional[object]:
        """
        Reconstruct a single mesh from a point cloud.
        Falls back through methods if the preferred one produces degenerate output.
        """
        if not OPEN3D_OK:
            return None

        # Require minimum points for a meaningful mesh
        if len(pcd.points) < 100:
            return None

        # --- Step 1: Estimate & orient normals ---
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.05, max_nn=30)
        )
        pcd.orient_normals_consistent_tangent_plane(k=15)

        # --- Step 2: Surface reconstruction ---
        mesh = None

        if self.method == "poisson":
            mesh = self._poisson(pcd)
        elif self.method == "bpa":
            mesh = self._bpa(pcd)
        elif self.method == "alpha":
            mesh = self._alpha(pcd)

        if mesh is None or len(mesh.triangles) < 10:
            # Fallback: try BPA if Poisson fails
            mesh = self._bpa(pcd)

        if mesh is not None:
            # Post-processing
            mesh = self._postprocess(mesh)

        return mesh

    def _poisson(self, pcd) -> Optional[object]:
        """Screened Poisson Surface Reconstruction."""
        try:
            mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
                pcd, depth=self.poisson_depth, n_threads=-1
            )
            # Remove low-density vertices (artefacts at the boundary)
            densities_np = np.asarray(densities)
            threshold = np.percentile(densities_np, 10)
            vertices_to_remove = densities_np < threshold
            mesh.remove_vertices_by_mask(vertices_to_remove)
            return mesh
        except Exception as e:
            log.debug(f"Poisson failed: {e}")
            return None

    def _bpa(self, pcd) -> Optional[object]:
        """Ball-Pivoting Algorithm."""
        try:
            # Compute radius from average point spacing
            distances = pcd.compute_nearest_neighbor_distance()
            avg_dist = np.mean(distances)
            radii = [avg_dist * r for r in [1, 2, 4]]
            radii_o3d = o3d.utility.DoubleVector(radii)
            mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
                pcd, radii_o3d
            )
            return mesh
        except Exception as e:
            log.debug(f"BPA failed: {e}")
            return None

    def _alpha(self, pcd) -> Optional[object]:
        """Alpha Shape reconstruction (Open3D >= 0.16)."""
        try:
            alpha = 0.03
            mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(
                pcd, alpha
            )
            return mesh
        except Exception as e:
            log.debug(f"Alpha shape failed: {e}")
            return None

    def _postprocess(self, mesh) -> object:
        """Clean up mesh: remove degenerate triangles, smooth, simplify."""
        mesh.remove_degenerate_triangles()
        mesh.remove_duplicated_triangles()
        mesh.remove_duplicated_vertices()
        mesh.remove_non_manifold_edges()

        # Laplacian smoothing (5 iterations)
        mesh = mesh.filter_smooth_laplacian(number_of_iterations=5)

        # Simplify if too dense (>100k triangles → target 50k)
        n_tri = len(mesh.triangles)
        if n_tri > 100_000:
            mesh = mesh.simplify_quadric_decimation(50_000)

        mesh.compute_vertex_normals()
        return mesh

    def export(self, meshes: Dict, frame_id: int = 0, fmt: str = "glb"):
        """Export all part meshes to files."""
        if not OPEN3D_OK:
            return

        export_dir = self.output_dir / "exports"
        export_dir.mkdir(exist_ok=True)

        for label, mesh in meshes.items():
            filename = export_dir / f"part_{label}_frame{frame_id:06d}.{fmt}"
            o3d.io.write_triangle_mesh(str(filename), mesh)
            log.info(f"Exported: {filename}")
