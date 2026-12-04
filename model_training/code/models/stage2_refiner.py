"""Stage2 v5: iterative relation repair with persistent contact anchors.

The trusted Stage1 root and lower body are conditions only.  The trainable
state contains upper-body rotations, object residual motion, hand rotations,
and a dense object-frame relation field for one palm and five fingertips per
hand.  This keeps the contact representation in the same denoising loop as
the motion that must realize it.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional

import torch
from torch import nn
import torch.nn.functional as F
import pytorch3d.transforms as transforms

from models.contact_backbone import (
    ContactRepairBlock,
    SurfaceTokenEncoder,
    _expand_timestep,
    InterWeaveStage2ContactRepair,
)
from models.fullbody_backbone import (
    CORRECTION_DIMS,
    GATED_MODALITIES,
    MODALITIES,
    UPPER_POSITION_REFINEMENT_JOINTS,
    UPPER_ROTATION_CHANNELS,
    UPPER_ROTATION_JOINTS,
    WRIST_JOINTS,
    neutral_hand_rot6d_like,
)
from models.hand_decoder import (
    PointPoolEncoder,
    TimestepEncoder,
)


SITE_NAMES = ("palm", "index", "middle", "pinky", "ring", "thumb")
SITES_PER_HAND = len(SITE_NAMES)
HAND_SITES = 2 * SITES_PER_HAND
FINGER_CHAINS = 10
HAND_JOINTS_PER_FINGER = 3
RELATION_FEATURES = 5  # delta xyz, signed normal distance, soft contact
UPPER_TOKENS = len(UPPER_ROTATION_JOINTS)
UPPER_ROTATION_DIM = UPPER_TOKENS * 3
UPPER_POSITION_DIM = len(UPPER_POSITION_REFINEMENT_JOINTS) * 3
MOTION_TOKENS = 1 + UPPER_TOKENS + FINGER_CHAINS + HAND_SITES
RELATION_SCALE_METERS = 0.50
ANCHOR_FEATURES = 4  # persistent object-frame xyz plus active flag


def world_to_object_sites(
    sites_world: torch.Tensor,
    state: torch.Tensor,
    object_rotation_reference: Optional[torch.Tensor] = None,
    canonical_to_world: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Transform [B,T,S,3] sites to the object's canonical coordinates."""
    if sites_world.ndim != 4 or sites_world.shape[-1] != 3:
        raise ValueError("sites_world must be [B,T,S,3]")
    rotation = transforms.rotation_6d_to_matrix(state[..., 12:18])
    if (object_rotation_reference is None) != (canonical_to_world is None):
        raise ValueError(
            "object_rotation_reference and canonical_to_world must be provided together"
        )
    if object_rotation_reference is not None:
        batch = state.shape[0]
        if object_rotation_reference.shape != (batch, 3, 3):
            raise ValueError("object_rotation_reference must be [B,3,3]")
        if canonical_to_world.shape != (batch, 4, 4):
            raise ValueError("canonical_to_world must be [B,4,4]")
        world_to_canonical = canonical_to_world[:, :3, :3].transpose(-1, -2)
        rotation = (
            world_to_canonical[:, None]
            @ rotation
            @ object_rotation_reference[:, None]
        )
    return torch.einsum(
        "btij,btsj->btsi",
        rotation.transpose(-1, -2),
        sites_world - state[..., 9:12].unsqueeze(-2),
    )


def dense_relation_field(
    sites_world: torch.Tensor,
    state: torch.Tensor,
    object_points: torch.Tensor,
    object_normals: Optional[torch.Tensor],
    contact_distance: float = 0.025,
    contact_temperature: float = 0.010,
    object_rotation_reference: Optional[torch.Tensor] = None,
    canonical_to_world: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Build [B,T,12,K,5] object-frame hand-to-surface relations."""
    if object_points.ndim != 3 or object_points.shape[-1] != 3:
        raise ValueError("object_points must be [B,K,3]")
    if object_normals is None:
        object_normals = F.normalize(
            object_points - object_points.mean(dim=1, keepdim=True),
            dim=-1,
            eps=1e-6,
        )
    if object_normals.shape != object_points.shape:
        raise ValueError("object_normals must match object_points")
    local = world_to_object_sites(
        sites_world,
        state,
        object_rotation_reference=object_rotation_reference,
        canonical_to_world=canonical_to_world,
    )
    delta = local.unsqueeze(-2) - object_points[:, None, None]
    normals = F.normalize(object_normals, dim=-1, eps=1e-6)
    signed = (delta * normals[:, None, None]).sum(dim=-1, keepdim=True)
    distance = torch.linalg.vector_norm(delta, dim=-1, keepdim=True)
    contact = 2.0 * torch.sigmoid(
        (float(contact_distance) - distance) / float(contact_temperature)
    ) - 1.0
    metric = torch.cat((delta, signed), dim=-1) / RELATION_SCALE_METERS
    return torch.cat((metric.clamp(-2.0, 2.0), contact), dim=-1)


def persistent_surface_anchors(
    sites_world: torch.Tensor,
    state: torch.Tensor,
    object_points: torch.Tensor,
    hand_contact: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
    topology_margin: float = 0.015,
    object_rotation_reference: Optional[torch.Tensor] = None,
    canonical_to_world: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Latch one surface point per hand site for each contact episode.

    HOSI generation is offline, so an episode may use its closest Stage1
    approach as the reference frame. This avoids selecting a wrong surface
    region when a coarse contact flag turns on before the hand reaches the
    object. The chosen surface patch is then fixed for the whole episode.
    """
    if hand_contact.ndim != 3 or hand_contact.shape[-1] != 2:
        raise ValueError("hand_contact must be [B,T,2]")
    batch, frames, sites = sites_world.shape[:3]
    if sites != HAND_SITES or state.shape[:2] != (batch, frames):
        raise ValueError("sites/state shape mismatch")
    if object_points.ndim != 3 or object_points.shape[0] != batch:
        raise ValueError("object_points must be [B,K,3]")
    if valid_mask is None:
        valid_mask = torch.ones(
            batch, frames, dtype=torch.bool, device=sites_world.device
        )
    else:
        valid_mask = valid_mask.to(device=sites_world.device, dtype=torch.bool)

    local = world_to_object_sites(
        sites_world,
        state,
        object_rotation_reference=object_rotation_reference,
        canonical_to_world=canonical_to_world,
    )
    distance = torch.linalg.vector_norm(
        local.unsqueeze(-2) - object_points[:, None, None], dim=-1
    )
    nearest_index = distance.argmin(dim=-1)
    points = object_points[:, None, None].expand(-1, frames, sites, -1, -1)
    nearest = torch.gather(
        points, -2,
        nearest_index[..., None, None].expand(-1, -1, -1, 1, 3),
    ).squeeze(-2)

    hand_active = (
        hand_contact.to(dtype=torch.bool) & valid_mask.unsqueeze(-1)
    ).transpose(1, 2)
    site_distance = distance.amin(dim=-1).reshape(
        batch, frames, 2, SITES_PER_HAND
    ).transpose(1, 2)
    closest = site_distance.amin(dim=-1, keepdim=True)
    topology = site_distance <= closest + float(topology_margin)
    # Label maximal contiguous contact runs without reading CUDA scalars in
    # Python. Frames share an episode exactly when their non-zero labels match.
    previous_active = F.pad(hand_active[..., :-1], (1, 0), value=False)
    episode_start = hand_active & ~previous_active
    episode_label = episode_start.long().cumsum(dim=-1) * hand_active.long()
    same_episode = (
        episode_label.unsqueeze(-1) == episode_label.unsqueeze(-2)
    ) & hand_active.unsqueeze(-1) & hand_active.unsqueeze(-2)

    # For every active frame, select the closest frame inside its contact
    # episode. argmin retains the original earliest-frame tie breaking.
    frame_distance = site_distance.amin(dim=-1)
    reference = frame_distance.unsqueeze(-2).expand(
        -1, -1, frames, -1
    ).masked_fill(~same_episode, torch.inf).argmin(dim=-1)

    nearest_by_hand = nearest.reshape(
        batch, frames, 2, SITES_PER_HAND, 3
    ).transpose(1, 2)
    anchor = torch.gather(
        nearest_by_hand,
        2,
        reference[..., None, None].expand(
            -1, -1, -1, SITES_PER_HAND, 3
        ),
    )
    site_active = torch.gather(
        topology,
        2,
        reference[..., None].expand(-1, -1, -1, SITES_PER_HAND),
    )
    anchor = anchor * hand_active[..., None, None].to(anchor.dtype)
    site_active = site_active & hand_active[..., None]
    anchor = anchor.transpose(1, 2).reshape(batch, frames, HAND_SITES, 3)
    site_active = site_active.transpose(1, 2).reshape(
        batch, frames, HAND_SITES
    )
    return torch.cat(
        (
            anchor / RELATION_SCALE_METERS,
            site_active.to(anchor.dtype).unsqueeze(-1),
        ),
        dim=-1,
    )


class InterWeaveRefiner(InterWeaveStage2ContactRepair):
    """Co-denoise motion/relation under a persistent surface-anchor goal."""

    checkpoint_schema = "interweave_stage2_relation_repair_train_v5_anchor_iterative"

    def __init__(
        self,
        dim_model: int = 512,
        num_heads: int = 8,
        num_layers: int = 8,
        ff_dim: int = 2048,
        dropout: float = 0.1,
        beta_dim: int = 16,
        relation_points: int = 128,
        preserve_prefix_frames: int = 2,
        max_object_translation: float = 0.05,
        max_object_rotation_degrees: float = 12.0,
    ) -> None:
        nn.Module.__init__(self)
        if dim_model % num_heads:
            raise ValueError("dim_model must be divisible by num_heads")
        if relation_points < 8:
            raise ValueError("relation_points must be at least 8")
        self.dim_model = int(dim_model)
        self.relation_points = int(relation_points)
        self.preserve_prefix_frames = int(preserve_prefix_frames)
        self.max_object_translation = float(max_object_translation)
        self.max_object_rotation = torch.deg2rad(
            torch.tensor(float(max_object_rotation_degrees))
        ).item()

        self.object_input = nn.Linear(CORRECTION_DIMS["object"] + 9, dim_model)
        self.upper_joint_input = nn.Linear(12, dim_model)
        self.finger_input = nn.Linear(36, dim_model)
        self.relation_input = nn.Sequential(
            nn.Linear(2 * RELATION_FEATURES + 6, dim_model),
            nn.SiLU(),
            nn.LayerNorm(dim_model),
        )
        self.relation_pool_score = nn.Linear(dim_model, 1)
        self.relation_pool = nn.Linear(2 * dim_model, dim_model)
        self.anchor_input = nn.Sequential(
            nn.Linear(ANCHOR_FEATURES, dim_model),
            nn.SiLU(),
            nn.LayerNorm(dim_model),
        )
        self.anchor_gate = nn.Linear(dim_model, dim_model)
        self.tip_to_finger = nn.Linear(dim_model, dim_model, bias=False)
        self.palm_to_wrist = nn.Linear(dim_model, dim_model, bias=False)
        self.relation_to_object = nn.Linear(dim_model, dim_model, bias=False)

        self.stage1_condition = nn.Linear(229, dim_model)
        self.surface_encoder = SurfaceTokenEncoder(dim_model)
        self.scene_geometry = PointPoolEncoder(dim_model)
        self.shape_condition = nn.Linear(beta_dim, dim_model)
        self.null_scene = nn.Parameter(torch.zeros(1, dim_model))
        self.null_shape = nn.Parameter(torch.zeros(1, dim_model))

        self.token_embedding = nn.Parameter(torch.zeros(MOTION_TOKENS, dim_model))
        self.site_embedding = nn.Parameter(torch.zeros(HAND_SITES, dim_model))
        nn.init.normal_(self.token_embedding, std=0.02)
        nn.init.normal_(self.site_embedding, std=0.02)
        self.time_encoder = TimestepEncoder(dim_model)
        self.blocks = nn.ModuleList(
            ContactRepairBlock(dim_model, num_heads, ff_dim, dropout)
            for _ in range(num_layers)
        )
        self.final_norm = nn.LayerNorm(dim_model)

        self.object_output = nn.Linear(dim_model, CORRECTION_DIMS["object"])
        self.upper_rotation_output = nn.Linear(dim_model, 3)
        self.upper_position_output = nn.Linear(dim_model, UPPER_POSITION_DIM)
        self.finger_output = nn.Linear(dim_model, HAND_JOINTS_PER_FINGER * 6)
        self.relation_surface_output = nn.Linear(
            dim_model, dim_model, bias=False
        )
        self.relation_output = nn.Sequential(
            nn.LayerNorm(dim_model),
            nn.Linear(dim_model, dim_model),
            nn.SiLU(),
            nn.Linear(dim_model, RELATION_FEATURES),
        )
        self.site_contact_output = nn.Linear(dim_model, 1)

    @staticmethod
    def _validate_relation(
        value: torch.Tensor, batch: int, frames: int, points: int, name: str
    ) -> None:
        expected = (batch, frames, HAND_SITES, points, RELATION_FEATURES)
        if value.shape != expected:
            raise ValueError(f"{name} must have shape {expected}, got {tuple(value.shape)}")

    def forward(
        self,
        noisy_root: torch.Tensor,
        noisy_lower: torch.Tensor,
        noisy_upper: torch.Tensor,
        noisy_object: torch.Tensor,
        noisy_hand: torch.Tensor,
        noisy_relation: torch.Tensor,
        stage1_state: torch.Tensor,
        timesteps: Mapping[str, torch.Tensor],
        valid_mask: Optional[torch.Tensor] = None,
        object_points: Optional[torch.Tensor] = None,
        object_normals: Optional[torch.Tensor] = None,
        object_mask: Optional[torch.Tensor] = None,
        scene_points: Optional[torch.Tensor] = None,
        betas: Optional[torch.Tensor] = None,
        coarse_hand_rot6d: Optional[torch.Tensor] = None,
        coarse_relation: Optional[torch.Tensor] = None,
        persistent_anchor: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if stage1_state.ndim != 3 or stage1_state.shape[-1] != 229:
            raise ValueError("stage1_state must be [B,T,229]")
        batch, frames = stage1_state.shape[:2]
        values = {
            "root": noisy_root,
            "lower": noisy_lower,
            "upper": noisy_upper,
            "object": noisy_object,
            "hand": noisy_hand,
        }
        for name, value in values.items():
            if value.shape != (batch, frames, CORRECTION_DIMS[name]):
                raise ValueError(f"invalid {name} shape: {tuple(value.shape)}")
            if name not in timesteps:
                raise ValueError(f"missing timestep for {name}")
        if "relation" not in timesteps:
            raise ValueError("missing timestep for relation")
        if object_points is None or object_points.shape != (
            batch,
            self.relation_points,
            3,
        ):
            raise ValueError(
                f"object_points must be [B,{self.relation_points},3]"
            )
        self._validate_relation(
            noisy_relation, batch, frames, self.relation_points, "noisy_relation"
        )
        if coarse_relation is None:
            raise ValueError("coarse_relation is required")
        self._validate_relation(
            coarse_relation, batch, frames, self.relation_points, "coarse_relation"
        )
        if persistent_anchor is None:
            persistent_anchor = stage1_state.new_zeros(
                batch, frames, HAND_SITES, ANCHOR_FEATURES
            )
        if persistent_anchor.shape != (
            batch, frames, HAND_SITES, ANCHOR_FEATURES
        ):
            raise ValueError(
                "persistent_anchor must be [B,T,12,4], got "
                f"{tuple(persistent_anchor.shape)}"
            )
        if valid_mask is None:
            valid_mask = torch.ones(
                batch, frames, dtype=torch.bool, device=stage1_state.device
            )
        else:
            valid_mask = valid_mask.to(device=stage1_state.device, dtype=torch.bool)
        if object_mask is None:
            object_mask = torch.ones(
                batch, dtype=torch.bool, device=stage1_state.device
            )
        else:
            object_mask = object_mask.to(device=stage1_state.device, dtype=torch.bool)
        if coarse_hand_rot6d is None:
            coarse_hand_rot6d = neutral_hand_rot6d_like(noisy_hand)
        if coarse_hand_rot6d.shape != noisy_hand.shape:
            raise ValueError("coarse_hand_rot6d must match noisy_hand")

        if object_normals is None:
            relation_normals = F.normalize(
                object_points - object_points.mean(dim=1, keepdim=True),
                dim=-1,
                eps=1e-6,
            )
        else:
            relation_normals = F.normalize(object_normals, dim=-1, eps=1e-6)
        surface = self.surface_encoder(object_points, relation_normals)
        surface_geometry = torch.cat(
            (object_points, relation_normals), dim=-1
        )[:, None, None].expand(-1, frames, HAND_SITES, -1, -1)
        relation_pairs = self.relation_input(
            torch.cat(
                (noisy_relation, coarse_relation, surface_geometry), dim=-1
            )
        )
        relation_weight = torch.softmax(
            self.relation_pool_score(relation_pairs).float(), dim=-2
        ).to(relation_pairs.dtype)
        relation_weighted = (relation_pairs * relation_weight).sum(dim=-2)
        relation_mean = relation_pairs.mean(dim=-2)
        relation = self.relation_pool(
            torch.cat((relation_weighted, relation_mean), dim=-1)
        )
        anchor_embedding = self.anchor_input(persistent_anchor)
        anchor_active = persistent_anchor[..., 3:4].clamp(0.0, 1.0)
        relation = relation + anchor_active * self.anchor_gate(anchor_embedding)
        relation = relation + self.site_embedding[None, None]

        upper_base = stage1_state.index_select(
            -1,
            torch.as_tensor(UPPER_ROTATION_CHANNELS, device=stage1_state.device),
        ).reshape(batch, frames, UPPER_TOKENS, 6)
        upper_noisy = noisy_upper[..., :UPPER_ROTATION_DIM].reshape(
            batch, frames, UPPER_TOKENS, 3
        )
        upper_positions = self._upper_object_positions(stage1_state)
        upper = self.upper_joint_input(
            torch.cat((upper_noisy, upper_base, upper_positions), dim=-1)
        )

        hand_noisy = noisy_hand.reshape(batch, frames, FINGER_CHAINS, 18)
        hand_base = coarse_hand_rot6d.reshape(batch, frames, FINGER_CHAINS, 18)
        fingers = self.finger_input(torch.cat((hand_noisy, hand_base), dim=-1))
        tip_indices = torch.as_tensor(
            [1, 2, 3, 4, 5, 7, 8, 9, 10, 11],
            device=stage1_state.device,
        )
        fingers = fingers + self.tip_to_finger(relation.index_select(2, tip_indices))
        palm_indices = torch.as_tensor([0, 6], device=stage1_state.device)
        palm_relation = relation.index_select(2, palm_indices)
        wrist_relation = []
        for joint in UPPER_ROTATION_JOINTS:
            if joint == WRIST_JOINTS[0]:
                wrist_relation.append(palm_relation[:, :, 0])
            elif joint == WRIST_JOINTS[1]:
                wrist_relation.append(palm_relation[:, :, 1])
            else:
                wrist_relation.append(torch.zeros_like(palm_relation[:, :, 0]))
        upper = upper + self.palm_to_wrist(torch.stack(wrist_relation, dim=2))

        obj = self.object_input(
            torch.cat((noisy_object, stage1_state[..., 9:18]), dim=-1)
        )
        obj = obj + self.relation_to_object(relation.mean(dim=2))
        tokens = torch.cat(
            (obj.unsqueeze(2), upper, fingers, relation),
            dim=2,
        )
        tokens = tokens + self.token_embedding[None, None]

        level = {
            name: _expand_timestep(timesteps[name], batch, frames)
            for name in (*MODALITIES, "relation")
        }
        token_level = torch.cat(
            (
                level["object"].unsqueeze(-1),
                level["upper"].unsqueeze(-1).expand(-1, -1, UPPER_TOKENS),
                level["hand"].unsqueeze(-1).expand(-1, -1, FINGER_CHAINS),
                level["relation"].unsqueeze(-1).expand(-1, -1, HAND_SITES),
            ),
            dim=-1,
        )
        time_condition = self.time_encoder(token_level).reshape(
            batch, frames * MOTION_TOKENS, self.dim_model
        )
        tokens = tokens.reshape(batch, frames * MOTION_TOKENS, self.dim_model)
        object_valid = valid_mask & object_mask[:, None]
        token_valid_frame = torch.cat(
            (
                object_valid.unsqueeze(-1),
                valid_mask.unsqueeze(-1).expand(-1, -1, UPPER_TOKENS),
                valid_mask.unsqueeze(-1).expand(-1, -1, FINGER_CHAINS),
                object_valid.unsqueeze(-1).expand(-1, -1, HAND_SITES),
            ),
            dim=-1,
        )
        token_valid = token_valid_frame.reshape(batch, -1)
        positions = torch.arange(frames, device=stage1_state.device).repeat_interleave(
            MOTION_TOKENS
        )

        scene = (
            self.scene_geometry(scene_points)
            if scene_points is not None
            else self.null_scene.expand(batch, -1)
        )
        shape = (
            self.shape_condition(betas)
            if betas is not None
            else self.null_shape.expand(batch, -1)
        )
        memory = torch.cat(
            (
                self.stage1_condition(stage1_state),
                surface,
                scene[:, None],
                shape[:, None],
            ),
            dim=1,
        )
        memory_valid = torch.cat(
            (
                valid_mask,
                object_mask[:, None].expand(-1, surface.shape[1]),
                torch.ones(
                    batch, 2, dtype=torch.bool, device=stage1_state.device
                ),
            ),
            dim=1,
        )
        for block in self.blocks:
            tokens = block(
                tokens,
                time_condition,
                positions,
                token_valid,
                memory,
                memory_valid,
            )
        hidden = self.final_norm(tokens).reshape(
            batch, frames, MOTION_TOKENS, self.dim_model
        )
        cursor = 0
        object_hidden = hidden[:, :, cursor]
        cursor += 1
        upper_hidden = hidden[:, :, cursor : cursor + UPPER_TOKENS]
        cursor += UPPER_TOKENS
        finger_hidden = hidden[:, :, cursor : cursor + FINGER_CHAINS]
        cursor += FINGER_CHAINS
        relation_hidden = hidden[:, :, cursor:]

        upper_rotation = self.upper_rotation_output(upper_hidden).flatten(-2)
        upper_position = self.upper_position_output(upper_hidden.mean(dim=2))
        site_contact_logits = self.site_contact_output(relation_hidden).squeeze(-1)
        contact_logits = site_contact_logits.reshape(
            batch, frames, 2, SITES_PER_HAND
        ).amax(dim=-1)
        gate_logits = stage1_state.new_full((batch, frames, len(GATED_MODALITIES)), 12.0)
        gate_logits[..., :2] = -12.0
        return {
            "pred_root_x0": torch.zeros_like(noisy_root),
            "pred_lower_x0": torch.zeros_like(noisy_lower),
            "pred_upper_x0": torch.cat((upper_rotation, upper_position), dim=-1),
            "pred_object_x0": self.object_output(object_hidden),
            "pred_hand_x0": self.finger_output(finger_hidden).flatten(-2),
            "pred_relation_x0": self.relation_output(
                relation_hidden.unsqueeze(-2)
                + self.relation_surface_output(surface)[:, None, None]
            ),
            "site_contact_logits": site_contact_logits,
            "contact_logits": contact_logits,
            "gate_logits": gate_logits,
        }

    def _sample_ddim_impl(
        self,
        diffusion,
        stage1_state: torch.Tensor,
        sampling_steps: int = 50,
        valid_mask: Optional[torch.Tensor] = None,
        object_points: Optional[torch.Tensor] = None,
        object_normals: Optional[torch.Tensor] = None,
        object_mask: Optional[torch.Tensor] = None,
        scene_points: Optional[torch.Tensor] = None,
        betas: Optional[torch.Tensor] = None,
        coarse_hand_rot6d: Optional[torch.Tensor] = None,
        coarse_relation: Optional[torch.Tensor] = None,
        persistent_anchor: Optional[torch.Tensor] = None,
        initial_noise: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        batch, frames = stage1_state.shape[:2]
        shapes = {
            name: (batch, frames, CORRECTION_DIMS[name]) for name in MODALITIES
        }
        shapes["relation"] = (
            batch,
            frames,
            HAND_SITES,
            self.relation_points,
            RELATION_FEATURES,
        )
        if initial_noise is None:
            samples = {
                name: (
                    torch.zeros(shape, device=stage1_state.device, dtype=stage1_state.dtype)
                    if name in ("root", "lower")
                    else torch.randn(shape, device=stage1_state.device, dtype=stage1_state.dtype)
                )
                for name, shape in shapes.items()
            }
        else:
            samples = {}
            for name, shape in shapes.items():
                value = initial_noise.get(name)
                if value is None or value.shape != shape:
                    raise ValueError(f"initial_noise[{name!r}] must have shape {shape}")
                samples[name] = value.to(stage1_state).clone()
        schedule = diffusion.ddim_schedule(sampling_steps).to(stage1_state.device)
        prediction = None
        for index, timestep_value in enumerate(schedule):
            previous_value = (
                schedule[index + 1]
                if index + 1 < len(schedule)
                else timestep_value.new_tensor(-1)
            )
            timestep = timestep_value.expand(batch)
            previous = previous_value.expand(batch)
            levels = {name: timestep for name in MODALITIES}
            levels["relation"] = timestep
            prediction = self(
                *(samples[name] for name in MODALITIES),
                samples["relation"],
                stage1_state,
                levels,
                valid_mask=valid_mask,
                object_points=object_points,
                object_normals=object_normals,
                object_mask=object_mask,
                scene_points=scene_points,
                betas=betas,
                coarse_hand_rot6d=coarse_hand_rot6d,
                coarse_relation=coarse_relation,
                persistent_anchor=persistent_anchor,
            )
            for name in MODALITIES:
                samples[name] = diffusion.ddim_step(
                    name,
                    samples[name],
                    prediction[f"pred_{name}_x0"],
                    timestep,
                    previous,
                )
            samples["relation"] = diffusion.ddim_step(
                "hand",
                samples["relation"],
                prediction["pred_relation_x0"],
                timestep,
                previous,
            )
        if prediction is None:
            raise RuntimeError("DDIM schedule is empty")
        return {
            **prediction,
            **{f"pred_{name}_x0": value for name, value in samples.items()},
        }

    def sample_ddim(self, diffusion, stage1_state: torch.Tensor, **kwargs):
        with torch.no_grad():
            return self._sample_ddim_impl(diffusion, stage1_state, **kwargs)

    def sample_ddim_grad(self, diffusion, stage1_state: torch.Tensor, **kwargs):
        return self._sample_ddim_impl(diffusion, stage1_state, **kwargs)
