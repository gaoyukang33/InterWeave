"""CoarseStage dataset variant with lossless four-state scene/object voxels.

State encoding is a two-bit occupancy field:
    0: free
    1: static scene only
    2: dynamic object only
    3: static scene and dynamic object overlap
"""

import torch

from datasets.coarse_dataset import CoarseStageDataset


class CoarseStageFourStateDataset(CoarseStageDataset):
    def reset_four_state_stats(self):
        self._four_state_object_voxels = 0
        self._four_state_overlap_voxels = 0

    def get_four_state_stats(self):
        total = getattr(self, "_four_state_object_voxels", 0)
        overlap = getattr(self, "_four_state_overlap_voxels", 0)
        return {
            "object_voxels": total,
            "overlap_voxels": overlap,
            "overlap_ratio": overlap / max(total, 1),
        }

    def add_object_points(self, points, occ):
        """Rasterize object points without overwriting static occupancy."""
        points = points.reshape(-1, 3)
        voxel_size = torch.div(
            self.scene_grid_torch[3:6] - self.scene_grid_torch[:3],
            self.scene_grid_torch[6:],
        )
        voxel = torch.div(points - self.scene_grid_torch[:3], voxel_size).long()
        in_bound = torch.all(voxel >= 0, dim=-1) & torch.all(
            voxel < self.scene_grid_torch[6:], dim=-1
        )
        # Do not redirect OOB object points to voxel [0,0,0].
        voxel = voxel[in_bound]
        if voxel.numel() == 0:
            return

        if self.train:
            batch_size = occ.shape[0]
            points_per_batch = points.shape[0] // batch_size
            batch_ids = torch.arange(batch_size, device=occ.device)[:, None]
            batch_ids = batch_ids.expand(batch_size, points_per_batch).reshape(-1)
            batch_ids = batch_ids[in_bound]
            # Remove duplicate indices before state updates. Otherwise a repeated point
            # could turn an object-only state into a false overlap.
            indices = torch.cat([batch_ids[:, None], voxel], dim=-1)
            indices = torch.unique(indices, dim=0)
            b, x, y, z = indices.unbind(dim=1)
            static = (occ[b, x, y, z] & 1) != 0
            self._four_state_object_voxels = getattr(self, "_four_state_object_voxels", 0) + len(indices)
            self._four_state_overlap_voxels = getattr(self, "_four_state_overlap_voxels", 0) + int(static.sum().item())
            occ[b, x, y, z] = torch.where(
                static, torch.full_like(occ[b, x, y, z], 3),
                torch.full_like(occ[b, x, y, z], 2),
            )
        else:
            voxel = torch.unique(voxel, dim=0)
            x, y, z = voxel.unbind(dim=1)
            target = occ[0] if occ.ndim == 4 else occ
            static = (target[x, y, z] & 1) != 0
            self._four_state_object_voxels = getattr(self, "_four_state_object_voxels", 0) + len(voxel)
            self._four_state_overlap_voxels = getattr(self, "_four_state_overlap_voxels", 0) + int(static.sum().item())
            target[x, y, z] = torch.where(
                static, torch.full_like(target[x, y, z], 3),
                torch.full_like(target[x, y, z], 2),
            )
