"""Checkpoint-preserving adapters used only by the unified inference runner."""

from models.motion_state import TwoStageHOSIDenoiser
from models.coarse_stage_multivoxel_base import Unet as CoarseStageFourStateUnet


class InterWeaveV2LegacyInferenceAdapter(TwoStageHOSIDenoiser):
    """Restore the bridge contract used to train the Aug-18 V2 checkpoints."""

    def __init__(self, *args, **kwargs):
        kwargs["legacy_normalized_bridge"] = True
        super().__init__(*args, **kwargs)


class CoarseStageFourStateInferenceAdapter(CoarseStageFourStateUnet):
    """Accept the active shared sampler API without changing checkpoint keys.

    The current sampler passes two InterWeave bridge-only keyword arguments. The
    historical four-state denoiser neither consumes nor needs them. Subclassing
    keeps its state_dict names byte-for-byte compatible while making this sole
    interface difference explicit.
    """

    def forward(self, *args, **kwargs):
        kwargs.pop("obj_rot_mat_ref", None)
        kwargs.pop("world_to_canonical", None)
        return super().forward(*args, **kwargs)
