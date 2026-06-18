from typing import Dict, Iterable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from longstream.utils.camera import compose_abs_from_rel
from longstream.utils.vendor.models.components.utils.rotation import quat_to_mat


# 将 [S,9] 或 [B,S,9] 的 pose tensor 统一成 [B,S,9]，方便后续 batch 计算。
def _as_batched_pose(pose: torch.Tensor) -> torch.Tensor:
    if pose.ndim == 2:
        return pose.unsqueeze(0)
    if pose.ndim == 3:
        return pose
    raise ValueError(f"Expected pose [S,9] or [B,S,9], got {tuple(pose.shape)}")


# 将 valid mask 统一成 [B,S] bool tensor；如果没有传 mask，则默认全部有效。
def _as_batched_mask(mask: Optional[torch.Tensor], ref: torch.Tensor) -> torch.Tensor:
    if mask is None:
        return torch.ones(ref.shape[:2], dtype=torch.bool, device=ref.device)
    if mask.ndim == 1:
        mask = mask.unsqueeze(0)
    if mask.shape != ref.shape[:2]:
        raise ValueError(f"Mask shape {tuple(mask.shape)} does not match {tuple(ref.shape[:2])}")
    return mask.to(device=ref.device, dtype=torch.bool)


# 对 values 按 valid mask 做平均；mask 会自动扩展到 values 的维度。
def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    while mask.ndim < values.ndim:
        mask = mask.unsqueeze(-1)
    weights = mask.to(dtype=values.dtype)
    denom = weights.sum().clamp_min(1.0)
    return (values * weights).sum() / denom


# 将 9 维 pose encoding 拆成 translation、quaternion、focal/FOV 三部分。
def _split_pose(pose: torch.Tensor):
    return pose[..., :3], pose[..., 3:7], pose[..., 7:9]


# 计算四元数旋转 loss。
# q 和 -q 表示同一个旋转，所以这里使用 abs(dot) 做 sign-invariant cosine loss。
# 公式：L_rotation = 1 - |dot(normalize(pred_q), normalize(target_q))|。
def quaternion_cosine_loss(pred_q: torch.Tensor, target_q: torch.Tensor) -> torch.Tensor:
    pred_q = F.normalize(pred_q, dim=-1, eps=1e-8)
    target_q = F.normalize(target_q, dim=-1, eps=1e-8)
    dot = torch.sum(pred_q * target_q, dim=-1).abs().clamp(max=1.0)
    return 1.0 - dot


# 计算四元数对应的旋转角误差，输出单位是弧度。
# 公式：angle = 2 * arccos(|dot(q_pred, q_gt)|)。
def quaternion_angle_error(pred_q: torch.Tensor, target_q: torch.Tensor) -> torch.Tensor:
    pred_q = F.normalize(pred_q, dim=-1, eps=1e-8)
    target_q = F.normalize(target_q, dim=-1, eps=1e-8)
    dot = torch.sum(pred_q * target_q, dim=-1).abs().clamp(0.0, 1.0)
    return 2.0 * torch.acos(dot)


# 计算 normalized translation L1 loss。
# 公式：sum(|pred_t - target_t| / max(||target_t||, eps))。
# 这样可以比较不同运动尺度的相对误差；
# 但当 GT 位移很小时，分母小，loss 会被放大，这是 seq05/07 long-tail 的原因之一。
def normalized_translation_l1(
    pred_t: torch.Tensor, target_t: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    scale = torch.linalg.norm(target_t, dim=-1, keepdim=True).clamp_min(eps)
    return torch.abs((pred_t - target_t) / scale).sum(dim=-1)


# 计算 log-space scale L1。
# 只有当 target_scale 是独立于模型输出的 GT-only metric scale 时，
# 这个数学形式才对应论文 L_scale。
# 如果 target_scale 来自 GT_depth / pred_raw_depth，则它只是 depth-scale alignment diagnostic。
def scale_log_l1_loss(
    pred_scale: torch.Tensor,
    target_scale: torch.Tensor,
    valid: Optional[torch.Tensor] = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    pred_scale = torch.as_tensor(pred_scale)
    target_scale = torch.as_tensor(target_scale, device=pred_scale.device, dtype=pred_scale.dtype)
    if pred_scale.shape != target_scale.shape:
        try:
            pred_scale, target_scale = torch.broadcast_tensors(pred_scale, target_scale)
        except RuntimeError as exc:
            raise ValueError(
                f"Scale shape mismatch: {tuple(pred_scale.shape)} vs "
                f"{tuple(target_scale.shape)}"
            ) from exc

    per_item = torch.abs(
        torch.log(pred_scale.clamp_min(eps))
        - torch.log(target_scale.clamp_min(eps))
    )
    if valid is None:
        return per_item.mean()
    valid = torch.as_tensor(valid, device=pred_scale.device, dtype=torch.bool)
    if valid.shape != per_item.shape:
        try:
            valid = torch.broadcast_to(valid, per_item.shape)
        except RuntimeError as exc:
            raise ValueError(
                f"Scale valid mask shape mismatch: {tuple(valid.shape)} vs "
                f"{tuple(per_item.shape)}"
            ) from exc
    return _masked_mean(per_item, valid)


# 将 [t,q,f] 形式的 pose encoding 转回 homogeneous w2c 矩阵。
# 这里发生 quaternion -> rotation matrix 的转换，ATE/轨迹组合时会用到。
def pose_enc_to_w2c(pose_enc: torch.Tensor) -> torch.Tensor:
    """Convert pose encodings [..., 9] to homogeneous w2c matrices [..., 4, 4]."""
    squeeze = False
    if pose_enc.ndim == 2:
        pose_enc = pose_enc.unsqueeze(0)
        squeeze = True
    if pose_enc.ndim != 3 or pose_enc.shape[-1] < 7:
        raise ValueError(f"Expected pose_enc [S,9] or [B,S,9], got {tuple(pose_enc.shape)}")

    B, S = pose_enc.shape[:2]
    dtype = pose_enc.dtype
    device = pose_enc.device
    w2c = torch.eye(4, dtype=dtype, device=device).reshape(1, 1, 4, 4).repeat(B, S, 1, 1)
    w2c[..., :3, :3] = quat_to_mat(pose_enc[..., 3:7].reshape(-1, 4)).reshape(B, S, 3, 3)
    w2c[..., :3, 3] = pose_enc[..., :3]
    return w2c[0] if squeeze else w2c


# 从 w2c 矩阵提取世界坐标系下的 camera center。
# 注意 w2c=[R|t] 中的 t 不是相机中心；
# 正确相机中心公式是 C = -R^T * t，ATE 必须比较这个 C 组成的轨迹。
def camera_centers_from_w2c(w2c: torch.Tensor) -> torch.Tensor:
    """Extract c2w camera centers from homogeneous w2c matrices."""
    squeeze = False
    if w2c.ndim == 3:
        w2c = w2c.unsqueeze(0)
        squeeze = True
    if w2c.ndim != 4 or w2c.shape[-2:] != (4, 4):
        raise ValueError(f"Expected w2c [S,4,4] or [B,S,4,4], got {tuple(w2c.shape)}")
    R = w2c[..., :3, :3]
    t = w2c[..., :3, 3]
    centers = -(R.transpose(-1, -2) @ t.unsqueeze(-1)).squeeze(-1)
    return centers[0] if squeeze else centers


# 将 keyframe-relative pose 先组合成局部 absolute pose，再提取 camera centers。
# 这个函数用于把 RelPoseHead 的输出转换成 ATE 可以比较的局部轨迹。
def rel_pose_to_camera_centers(
    rel_pose_enc: torch.Tensor, keyframe_indices: torch.Tensor
) -> torch.Tensor:
    """Compose keyframe-relative poses and return local-gauge camera centers."""
    abs_pose_enc = compose_abs_from_rel(rel_pose_enc, keyframe_indices)
    abs_w2c = pose_enc_to_w2c(abs_pose_enc)
    return camera_centers_from_w2c(abs_w2c)


# 计算 short-clip local ATE。
# 输入仍然是 relative pose encoding；内部先按 keyframe_indices 组合局部轨迹，
# 再用 camera center 计算 Sim3 aligned RMSE。
def compute_ate(
    pred_rel_pose: torch.Tensor,
    target_rel_pose: torch.Tensor,
    keyframe_indices: torch.Tensor,
    valid: Optional[torch.Tensor] = None,
    align_scale: bool = True,
) -> Dict[str, float]:
    """Compute ATE RMSE from composed relative poses using c2w camera centers."""
    from longstream.eval.metrics import ate_rmse

    pred_xyz = rel_pose_to_camera_centers(pred_rel_pose, keyframe_indices)
    gt_xyz = rel_pose_to_camera_centers(target_rel_pose, keyframe_indices)
    pred_xyz = _as_batched_pose(pred_xyz)
    gt_xyz = _as_batched_pose(gt_xyz).to(device=pred_xyz.device, dtype=pred_xyz.dtype)
    mask = _as_batched_mask(valid, pred_xyz)

    pred_np = pred_xyz[mask].detach().cpu().numpy()
    gt_np = gt_xyz[mask].detach().cpu().numpy()
    if len(pred_np) < 3:
        return {
            "ate_rmse": 0.0,
            "ate_mean": 0.0,
            "ate_median": 0.0,
            "num_pose_pairs": int(len(pred_np)),
            "align_scale": bool(align_scale),
            "sim3_scale": 1.0,
            "sim3_rotation": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "sim3_translation": [0.0, 0.0, 0.0],
        }
    return ate_rmse(pred_np, gt_np, align_scale=align_scale)


# 计算 RPE(Relative Pose Error)，直接比较每帧相对 keyframe 的 pose。
# 平移误差是 L2，旋转误差是四元数角度误差，适合解释 loss 之外的物理误差。
def compute_rpe(
    pred_pose: torch.Tensor,
    target_pose: torch.Tensor,
    valid: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Compute per-frame relative-pose error components in the target encoding."""
    pred_pose = _as_batched_pose(pred_pose)
    target_pose = _as_batched_pose(target_pose).to(device=pred_pose.device, dtype=pred_pose.dtype)
    mask = _as_batched_mask(valid, pred_pose)
    pred_t, pred_q, pred_f = _split_pose(pred_pose)
    target_t, target_q, target_f = _split_pose(target_pose)
    trans = torch.linalg.norm(pred_t - target_t, dim=-1)
    rot_rad = quaternion_angle_error(pred_q, target_q)
    focal = torch.abs(pred_f - target_f).mean(dim=-1)
    return {
        "rpe_trans": trans,
        "rpe_rot_rad": rot_rad,
        "rpe_rot_deg": rot_rad * (180.0 / torch.pi),
        "rpe_focal": focal,
        "valid": mask,
    }


# 计算本实验核心 RelativePoseLoss。
# 输入和模型输出保持一致，均为 [tx,ty,tz,qx,qy,qz,qw,fov_h,fov_w]。
# total loss = translation_weight * normalized_translation_l1
#            + rotation_weight * quaternion_cosine_loss
#            + focal_weight * focal_l1。
def relative_pose_loss(
    pred_pose: torch.Tensor,
    target_pose: torch.Tensor,
    valid: Optional[torch.Tensor] = None,
    translation_weight: float = 1.0,
    rotation_weight: float = 1.0,
    focal_weight: float = 0.0,
    eps: float = 1e-6,
) -> Dict[str, torch.Tensor]:
    pred_pose = _as_batched_pose(pred_pose)
    target_pose = _as_batched_pose(target_pose).to(
        device=pred_pose.device, dtype=pred_pose.dtype
    )
    if pred_pose.shape != target_pose.shape:
        raise ValueError(
            f"Prediction/target shape mismatch: {tuple(pred_pose.shape)} vs "
            f"{tuple(target_pose.shape)}"
        )
    mask = _as_batched_mask(valid, pred_pose)

    pred_t, pred_q, pred_f = _split_pose(pred_pose)
    target_t, target_q, target_f = _split_pose(target_pose)

    rot_per_frame = quaternion_cosine_loss(pred_q, target_q)
    trans_per_frame = normalized_translation_l1(pred_t, target_t, eps=eps)
    focal_per_frame = torch.abs(pred_f - target_f).sum(dim=-1)
    angle_per_frame = quaternion_angle_error(pred_q, target_q)
    trans_l2_per_frame = torch.linalg.norm(pred_t - target_t, dim=-1)

    rot_loss = _masked_mean(rot_per_frame, mask)
    trans_loss = _masked_mean(trans_per_frame, mask)
    focal_loss = _masked_mean(focal_per_frame, mask)
    total = (
        float(rotation_weight) * rot_loss
        + float(translation_weight) * trans_loss
        + float(focal_weight) * focal_loss
    )

    return {
        "loss": total,
        "rot_loss": rot_loss,
        "trans_loss": trans_loss,
        "focal_loss": focal_loss,
        "rot_angle_rad": _masked_mean(angle_per_frame, mask),
        "trans_l2": _masked_mean(trans_l2_per_frame, mask),
        "num_valid": mask.sum(),
    }


# RelativePoseLoss 模块封装。
# 支持单次预测 tensor，也支持多次迭代预测 list/tuple，并按 gamma 做迭代加权。
class RelativePoseLoss(nn.Module):
    # 保存 loss 权重、迭代衰减系数和数值稳定 eps。
    def __init__(
        self,
        translation_weight: float = 1.0,
        rotation_weight: float = 1.0,
        focal_weight: float = 0.0,
        gamma: float = 0.9,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.translation_weight = float(translation_weight)
        self.rotation_weight = float(rotation_weight)
        self.focal_weight = float(focal_weight)
        self.gamma = float(gamma)
        self.eps = float(eps)

    # 根据 pred_pose 的类型选择普通 loss 或迭代 loss。
    # pred_pose 可以是 tensor，也可以是模型输出 dict。
    def forward(
        self,
        pred_pose,
        target_pose: torch.Tensor,
        valid: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if isinstance(pred_pose, dict):
            if "rel_pose_enc_list" in pred_pose:
                pred_pose = pred_pose["rel_pose_enc_list"]
            elif "pose_enc_list" in pred_pose:
                pred_pose = pred_pose["pose_enc_list"]
            elif "rel_pose_enc" in pred_pose:
                pred_pose = pred_pose["rel_pose_enc"]
            elif "pose_enc" in pred_pose:
                pred_pose = pred_pose["pose_enc"]
            else:
                raise KeyError("Prediction dict has no pose encoding key")

        if isinstance(pred_pose, (list, tuple)):
            return self._forward_iterative(pred_pose, target_pose, valid)

        return relative_pose_loss(
            pred_pose=pred_pose,
            target_pose=target_pose,
            valid=valid,
            translation_weight=self.translation_weight,
            rotation_weight=self.rotation_weight,
            focal_weight=self.focal_weight,
            eps=self.eps,
        )

    # 处理模型多次 refinement 输出的情况。
    # 越靠后的预测权重越大，符合 iterative head 常见训练/评估习惯。
    def _forward_iterative(
        self,
        pred_list: Iterable[torch.Tensor],
        target_pose: torch.Tensor,
        valid: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        pred_list = list(pred_list)
        if not pred_list:
            raise ValueError("pred_list is empty")
        total = None
        last_metrics = None
        n = len(pred_list)
        for idx, pred in enumerate(pred_list):
            weight = self.gamma ** (n - idx - 1)
            metrics = relative_pose_loss(
                pred_pose=pred,
                target_pose=target_pose,
                valid=valid,
                translation_weight=self.translation_weight,
                rotation_weight=self.rotation_weight,
                focal_weight=self.focal_weight,
                eps=self.eps,
            )
            weighted = metrics["loss"] * weight
            total = weighted if total is None else total + weighted
            last_metrics = metrics
        out = dict(last_metrics)
        out["loss"] = total
        out["num_iterations"] = torch.tensor(n, device=out["loss"].device)
        return out
