import torch

from interaction_losses import compute_stage1_geometry_losses


def _inputs(contact=True):
    batch, time, keypoints = 1, 3, 4
    pred_palms = torch.zeros(batch, time, 2, 3)
    pred_palms[..., 0] = 0.05
    pred_palms.requires_grad_(True)
    gt_palms = pred_palms.detach().clone()

    pred_wrists = torch.zeros(batch, time, 2, 3, requires_grad=True)
    gt_wrists = torch.zeros_like(pred_wrists)
    eye_wrist = torch.eye(3).reshape(1, 1, 1, 3, 3).repeat(
        batch, time, 2, 1, 1
    )
    pred_wrist_rot = eye_wrist.clone().requires_grad_(True)
    gt_wrist_rot = eye_wrist.clone()

    pred_obj_keypoints = torch.zeros(batch, time, keypoints, 3)
    pred_obj_keypoints[..., 1] = torch.linspace(-0.1, 0.1, keypoints)
    pred_obj_keypoints.requires_grad_(True)
    gt_obj_keypoints = pred_obj_keypoints.detach().clone()
    pred_obj_normals = torch.zeros_like(pred_obj_keypoints)
    pred_obj_normals[..., 0] = 1.0
    gt_obj_normals = pred_obj_normals.clone()

    pred_feet = torch.zeros(batch, time, 4, 3, requires_grad=True)
    gt_feet = torch.zeros_like(pred_feet)
    labels = torch.zeros(batch, time, 4)
    if contact:
        labels[..., :2] = 1.0
    return {
        "pred_palm_jpos": pred_palms,
        "gt_palm_jpos": gt_palms,
        "pred_wrist_jpos": pred_wrists,
        "gt_wrist_jpos": gt_wrists,
        "pred_wrist_rot": pred_wrist_rot,
        "gt_wrist_rot": gt_wrist_rot,
        "pred_obj_keypoints": pred_obj_keypoints,
        "gt_obj_keypoints": gt_obj_keypoints,
        "pred_obj_normals": pred_obj_normals,
        "gt_obj_normals": gt_obj_normals,
        "pred_foot_jpos": pred_feet,
        "gt_foot_jpos": gt_feet,
        "contact_labels": labels,
    }


def test_perfect_geometry_is_zero():
    losses = compute_stage1_geometry_losses(**_inputs())
    for loss in losses.values():
        assert torch.isfinite(loss)
        assert loss.item() == 0.0


def test_local_wrist_loss_does_not_update_object_path():
    inputs = _inputs()
    inputs["pred_wrist_jpos"] = torch.full_like(
        inputs["pred_wrist_jpos"], 0.05, requires_grad=True
    )
    loss = compute_stage1_geometry_losses(**inputs)["loss_hoi_wrist"]
    loss.backward()
    assert inputs["pred_wrist_jpos"].grad.abs().sum() > 0
    assert inputs["pred_obj_keypoints"].grad is None


def test_penetration_repels_hand_but_detaches_object():
    inputs = _inputs()
    inputs["pred_palm_jpos"] = torch.full_like(
        inputs["pred_palm_jpos"], -0.05, requires_grad=True
    )
    loss = compute_stage1_geometry_losses(**inputs)["loss_hoi_penetration"]
    assert loss.item() > 0
    loss.backward()
    assert inputs["pred_palm_jpos"].grad.abs().sum() > 0
    assert inputs["pred_obj_keypoints"].grad is None


def test_object_velocity_updates_global_object_branch():
    inputs = _inputs()
    moving = inputs["pred_obj_keypoints"].detach().clone()
    moving[:, 1:, :, 0] += 0.1
    inputs["pred_obj_keypoints"] = moving.requires_grad_(True)
    loss = compute_stage1_geometry_losses(**inputs)["loss_obj_velocity"]
    assert loss.item() > 0
    loss.backward()
    assert inputs["pred_obj_keypoints"].grad.abs().sum() > 0


def test_foot_skating_uses_static_gt_mask():
    inputs = _inputs()
    moving_feet = inputs["pred_foot_jpos"].detach().clone()
    moving_feet[:, 1:, :, 0] += 0.1
    inputs["pred_foot_jpos"] = moving_feet.requires_grad_(True)
    loss = compute_stage1_geometry_losses(**inputs)["loss_foot_skating"]
    assert loss.item() > 0
    loss.backward()
    assert inputs["pred_foot_jpos"].grad.abs().sum() > 0


def test_prefix_frames_are_ignored_for_contact_terms():
    inputs = _inputs()
    shifted = inputs["pred_palms"].detach().clone() if "pred_palms" in inputs else inputs["pred_palm_jpos"].detach().clone()
    shifted[:, 0, :, 0] = 0.25
    inputs["pred_palm_jpos"] = shifted.requires_grad_(True)
    losses = compute_stage1_geometry_losses(**inputs, ignore_prefix_frames=1)
    assert losses["loss_hoi_surface"].item() == 0.0
