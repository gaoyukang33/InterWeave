"""Strict four-state occupancy ablation for the frozen InterWeave V2 model.

This subclass intentionally preserves ``CoarseStageDataset.add_object_points``
indexing, including its historical out-of-bounds handling. The only training
signal change is that a voxel containing both static scene and dynamic object
occupancy is encoded as state 3 instead of being overwritten by state 2.

    0: free
    1: static scene only
    2: dynamic object only
    3: static scene and dynamic object overlap
"""

import torch

from datasets.coarse_dataset import CoarseStageDataset


class FourStateDataset(CoarseStageDataset):
    @staticmethod
    def _write_object_state(occ, indices):
        current = occ[indices]
        has_static_scene = (current & 1) != 0
        occ[indices] = torch.where(
            has_static_scene,
            torch.full_like(current, 3),
            torch.full_like(current, 2),
        )

    def add_object_points(self, points, occ):
        """Match V2 rasterization and preserve scene/object overlap as state 3."""
        points = points.reshape(-1, 3)
        voxel_size = torch.div(
            self.scene_grid_torch[3:6] - self.scene_grid_torch[:3],
            self.scene_grid_torch[6:],
        )
        voxel = torch.div(points - self.scene_grid_torch[:3], voxel_size).long()
        lower_bound = torch.all(voxel >= 0, dim=-1)
        upper_bound = torch.all(voxel < self.scene_grid_torch[6:], dim=-1)
        in_bound = torch.logical_and(lower_bound, upper_bound)

        # Preserve V2 behavior exactly: out-of-bounds object points map to zero.
        voxel[torch.logical_not(in_bound)] = 0

        if self.train:
            voxel = torch.cat([self.batch_id_obj, voxel], dim=-1)
            indices = (voxel[:, 0], voxel[:, 1], voxel[:, 2], voxel[:, 3])
            self._write_object_state(occ, indices)
        elif self.vis:
            indices = (0, voxel[:, 0], voxel[:, 1], voxel[:, 2])
            self._write_object_state(occ, indices)
        else:
            voxel = torch.cat([self.batch_id_obj, voxel], dim=-1)
            indices = (voxel[:, 0], voxel[:, 1], voxel[:, 2], voxel[:, 3])
            self._write_object_state(occ, indices)
