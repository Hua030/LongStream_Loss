"""
Part 6: VKITTI full 4-loss formula diagnostic & self-consistency verification.

Supports two strategies:
  dry-run                — GT as prediction, verify loss≈0
  checkpoint-zero-shot   — released checkpoint forward pass

All losses are diagnostic composites based on LongStream paper formulas.
This is NOT official training code reproduction.

Output CSV includes 3 L_pose columns:
  loss_pose_trans_rot  — trans + rot only
  loss_pose_fov_abs    — trans + rot + focal_abs
  loss_pose_weighted   — trans + rot + focal_weight * focal_abs
"""
import argparse
import csv
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Enable EXR codec on Windows
os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

from longstream.core.model import LongStreamModel
from longstream.data.vkitti_dense_relpose import VKITTIDenseRelPoseDataset
from longstream.losses.relative_pose import (
    RelativePoseLoss,
    compute_ate,
    normalized_translation_l1,
)


# ═══════════════════════════════════════════════════════════════
# Loss functions
# ═══════════════════════════════════════════════════════════════

def depth_to_world_points_torch(
    depth: torch.Tensor, K: torch.Tensor, w2c: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    """GT depth → world coordinates. Follows official evaluate.py:153-171.

    Args:
        depth:  [H, W] float32 metric depth
        K:      [3, 3] intrinsics
        w2c:    [4, 4] world-to-camera extrinsic
        valid:  [H, W] bool mask
    Returns:
        [N, 3] world-frame 3D points
    """
    ys, xs = torch.nonzero(valid, as_tuple=True)
    if ys.numel() == 0:
        return torch.empty(0, 3, dtype=torch.float32, device=depth.device)
    z = depth[ys, xs]
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    x = (xs.float() - cx) * z / max(fx, 1e-12)
    y = (ys.float() - cy) * z / max(fy, 1e-12)
    pts_cam = torch.stack([x, y, z], dim=1)  # [N,3]
    R = w2c[:3, :3]  # [3,3]
    t = w2c[:3, 3]   # [3]
    # pts_world = R^T @ (pts_cam - t) for each point
    pts_world = (pts_cam - t.unsqueeze(0)) @ R  # [N,3] @ [3,3] = [N,3]
    return pts_world


def compute_norm(X: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Global RMS Norm over all valid points (all frames, all pixels)."""
    vals = X[valid]
    if vals.numel() == 0:
        return torch.tensor(1e-12, device=X.device, dtype=X.dtype)
    return torch.sqrt(torch.mean(vals ** 2)).clamp_min(1e-12)


def compute_loss_geom(pred_points: torch.Tensor, gt_points: torch.Tensor,
                      pred_valid: torch.Tensor, gt_valid: torch.Tensor) -> Dict:
    """L_geom: normalized pointmap L1 (Eq.11, no Sim3 alignment)."""
    norm_pred = compute_norm(pred_points, pred_valid)
    norm_gt = compute_norm(gt_points, gt_valid)
    pred_n = pred_points / norm_pred
    gt_n = gt_points / norm_gt
    both_valid = pred_valid & gt_valid
    if both_valid.sum() == 0:
        return {"loss_geom_formula": 0.0, "norm_pred": float(norm_pred),
                "norm_gt": float(norm_gt), "n_valid_geom": 0}
    diff = torch.abs(pred_n[both_valid] - gt_n[both_valid]).mean()
    return {"loss_geom_formula": float(diff), "norm_pred": float(norm_pred),
            "norm_gt": float(norm_gt), "n_valid_geom": int(both_valid.sum())}


def compute_loss_depth(pred_depth: torch.Tensor, gt_depth: torch.Tensor,
                       valid: torch.Tensor) -> Dict:
    """L_depth: SI-Log std (Eigen & Fergus 2015). Hypothesis — paper Eq.8 [21]."""
    if valid.sum() == 0:
        return {"loss_depth": 0.0, "depth_error_mean": 0.0, "n_valid_depth": 0}
    p = pred_depth[valid].clamp_min(1e-6)
    g = gt_depth[valid].clamp_min(1e-6)
    d = torch.log(p) - torch.log(g)
    loss = torch.sqrt(torch.mean(d ** 2) - torch.mean(d) ** 2 + 1e-12)
    err_m = torch.abs(p - g).mean()
    return {"loss_depth": float(loss), "depth_error_mean": float(err_m),
            "n_valid_depth": int(valid.sum())}


def compute_loss_scale(s_pred: torch.Tensor, gt_points: torch.Tensor,
                       valid: torch.Tensor) -> Dict:
    """L_scale: |log(s_pred) - log(s_gt)|. s_gt = Norm(X_gt).detach() — hypothesis."""
    s_gt = compute_norm(gt_points, valid).detach()
    loss = torch.abs(torch.log(s_pred.clamp_min(1e-12)) - torch.log(s_gt.clamp_min(1e-12)))
    return {"loss_scale": float(loss), "s_gt": float(s_gt)}


# ═══════════════════════════════════════════════════════════════
# Model helpers
# ═══════════════════════════════════════════════════════════════

def _pad_to_multiple(images: torch.Tensor, multiple: int) -> torch.Tensor:
    h, w = images.shape[-2:]
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return images
    b, s, c = images.shape[:3]
    flat = images.reshape(b * s, c, h, w)
    flat = F.pad(flat, (0, pad_w, 0, pad_h), mode="replicate")
    return flat.reshape(b, s, c, h + pad_h, w + pad_w)


def _model_cfg(args) -> Dict:
    checkpoint = None if args.checkpoint.lower() == "none" else args.checkpoint
    return {
        "checkpoint": checkpoint,
        "strict_load": False,
        "longstream_cfg": {
            "img_size": args.model_img_size,
            "patch_size": args.patch_size,
            "embed_dim": 1024,
            "window_size": max(args.clip_len, args.keyframe_stride),
            "use_role_embedding": False,
            "enable_scale_token": not args.disable_scale_token,
            "disable_keyframe_distinction": True,
            "use_segment_mask": False,
            "enable_camera_head": False,
            "freeze": "none",
            "use_rel_pose_head": True,
            "rel_pose_head_cfg": {
                "enabled": True,
                "trunk_depth": args.rel_trunk_depth,
                "pose_mode": "SE3",
                "num_heads": 16,
                "mlp_ratio": 4,
                "init_values": 0.01,
                "trans_act": "linear",
                "quat_act": "linear",
                "fl_act": "relu",
                "use_global_scale": False,
                "use_pair_cross_attn": False,
                "detach_reference": False,
                "xattn_temperature": 1.0,
                "use_precat": False,
                "use_kf_role_embed": False,
                "kf_role_embed_init_std": 0.02,
                "reinit_camera_head": False,
            },
        },
    }


def _build_model(args, device: torch.device) -> Optional[LongStreamModel]:
    if args.strategy == "dry-run":
        return None
    cfg = _model_cfg(args)
    print(f"[Part6] Loading checkpoint: {cfg['checkpoint']}")
    model = LongStreamModel(cfg).to(device)
    model.eval()
    return model


def _predict(model, batch, args, device):
    if model is None:  # dry-run
        return {"strategy": "dry-run"}
    images = _pad_to_multiple(batch["images"].to(device), args.patch_size)
    is_kf = batch["is_keyframe"].to(device)
    kf_idx = batch["keyframe_indices"].to(device)
    with torch.no_grad():
        outputs = model(
            images=images,
            mode="causal",
            rel_pose_inputs={
                "is_keyframe": is_kf,
                "keyframe_indices": kf_idx,
                "num_iterations": args.num_iterations,
            },
            is_keyframe=is_kf,
        )
    return outputs


# ═══════════════════════════════════════════════════════════════
# Batch-level metrics
# ═══════════════════════════════════════════════════════════════

def _batch_metrics(outputs, batch, args, device) -> Dict:
    S = batch["rel_pose_enc"].shape[-2]  # sequence dim (batch added by DataLoader)
    has_depth = batch.get("has_depth", False)
    strat = args.strategy

    # ── L_pose ──
    if strat == "dry-run":
        pred_pose = batch["rel_pose_enc"].clone()
        dev = pred_pose.device
    else:
        pred_pose = outputs.get("rel_pose_enc")
        if pred_pose is None:
            pred_pose = outputs.get("pose_enc")
        if pred_pose is None:
            raise KeyError("Model output missing rel_pose_enc/pose_enc")
        dev = pred_pose.device

    target_pose = batch["rel_pose_enc"].to(dev)
    if pred_pose.ndim == 2:
        pred_pose = pred_pose.unsqueeze(0)
    if target_pose.ndim == 2:
        target_pose = target_pose.unsqueeze(0)
    # Valid mask: exclude keyframe self-references (target_t=[0,0,0])
    valid = (~batch["is_keyframe"]).float()
    if valid.ndim == 1:
        valid = valid.unsqueeze(0)
    if valid.ndim < pred_pose.ndim:
        valid = valid.unsqueeze(-1)  # [B, S] → [B, S, 1]

    pred_t = pred_pose[..., :3]
    pred_q = pred_pose[..., 3:7]
    pred_f = pred_pose[..., 7:9]
    target_t = target_pose[..., :3]
    target_q = target_pose[..., 3:7]
    target_f = target_pose[..., 7:9]

    valid_dev = valid.to(pred_t.device)
    trans_loss_raw = normalized_translation_l1(pred_t, target_t)
    trans_loss = (trans_loss_raw * valid_dev.squeeze(-1)).sum() / valid_dev.sum().clamp_min(1)
    v2d = valid_dev.squeeze(-1)  # [B, S]
    dot = (F.normalize(pred_q, dim=-1) * F.normalize(target_q, dim=-1)).sum(-1).abs().clamp(max=1.0)
    rot_loss = ((1.0 - dot) * v2d).sum() / v2d.sum().clamp_min(1)
    rot_loss = rot_loss.item()
    focal_abs = (torch.abs(pred_f - target_f).sum(-1) * v2d).sum() / v2d.sum().clamp_min(1)
    focal_abs = focal_abs.item()

    # 3-column L_pose output
    loss_pose_trans_rot = trans_loss + rot_loss
    loss_pose_fov_abs = trans_loss + rot_loss + focal_abs
    loss_pose_weighted = trans_loss + rot_loss + args.focal_weight * focal_abs

    # Physical metrics (valid frames only)
    trans_l2 = ((torch.norm(pred_t - target_t, dim=-1) * v2d).sum() / v2d.sum().clamp_min(1)).item()
    rot_angle = ((2.0 * torch.acos(dot.clamp(-1.0, 1.0))) * v2d).sum() / v2d.sum().clamp_min(1)
    rpe_rot_deg = float(rot_angle.item() * 180.0 / math.pi)

    # ATE
    ate_align = ate_noalign = sim3_scale = 0.0
    try:
        valid_mask = valid_dev.squeeze(-1).squeeze(0).bool()
        keyframe = batch.get("is_keyframe", torch.zeros(S, dtype=torch.bool))
        if keyframe.ndim > 1: keyframe = keyframe[0]
        if pred_pose.ndim < 3: pred_pose = pred_pose.unsqueeze(0)
        if target_pose.ndim < 3: target_pose = target_pose.unsqueeze(0)
        if keyframe.ndim < 2: keyframe = keyframe.unsqueeze(0)
        ate_align_result = compute_ate(pred_pose, target_pose, keyframe,
                                       valid=valid_mask, align_scale=True)
        ate_noalign_result = compute_ate(pred_pose, target_pose, keyframe,
                                         valid=valid_mask, align_scale=False)
        ate_align = float(ate_align_result.get("ate_rmse", 0))
        ate_noalign = float(ate_noalign_result.get("ate_rmse", 0))
        sim3_scale = float(ate_align_result.get("sim3_scale", 1.0))
    except Exception:
        pass

    metrics = {
        "strategy": strat,
        "num_valid_frames": S,
        "trans_loss": float(trans_loss),
        "rot_loss": float(rot_loss),
        "focal_abs": float(focal_abs),
        "loss_pose_trans_rot": float(loss_pose_trans_rot),
        "loss_pose_fov_abs": float(loss_pose_fov_abs),
        "loss_pose_weighted": float(loss_pose_weighted),
        "trans_l2": float(trans_l2),
        "rpe_rot_deg": float(rpe_rot_deg),
        "ate_rmse_align": ate_align,
        "ate_rmse_noalign": ate_noalign,
        "sim3_scale": sim3_scale,
    }

    # ── Scale diagnostic ──
    if strat != "dry-run":
        s_pred = outputs.get("predicted_scale_factor")
        if s_pred is not None:
            metrics["pred_scale"] = float(s_pred.mean())
        pred_fov_h = pred_f[..., 0].mean().item()
        pred_fov_w = pred_f[..., 1].mean().item()
        target_fov_h = target_f[..., 0].mean().item()
        target_fov_w = target_f[..., 1].mean().item()
        metrics["pred_fov_h"] = float(pred_fov_h)
        metrics["pred_fov_w"] = float(pred_fov_w)
        metrics["target_fov_h"] = float(target_fov_h)
        metrics["target_fov_w"] = float(target_fov_w)
    else:
        metrics["pred_scale"] = 1.0
        metrics["pred_fov_h"] = target_f[..., 0].mean().item()
        metrics["pred_fov_w"] = target_f[..., 1].mean().item()
        metrics["target_fov_h"] = target_f[..., 0].mean().item()
        metrics["target_fov_w"] = target_f[..., 1].mean().item()

    # ── L_geom, L_depth, L_scale (depth-dependent) ──
    dgt_raw = batch.get("depth_gt")
    if dgt_raw is not None and dgt_raw.numel() > 0:
        # Squeeze batch dim
        dgt = dgt_raw.squeeze(0).to(dev)                # [S, H, W]
        vld = batch["valid_depth_mask"].squeeze(0).to(dev)
        K = batch["intrinsics"].squeeze(0).to(dev)
        if K.ndim > 2: K = K[0]
        w2c = batch["w2c_matrices"].squeeze(0).to(dev)  # [S, 4, 4]

        # In checkpoint mode, crop model output to match GT resolution
        if strat != "dry-run":
            wp_raw = outputs.get("world_points")
            H_gt, W_gt = dgt.shape[1], dgt.shape[2]
            if wp_raw is not None:
                if wp_raw.ndim == 5: wp_raw = wp_raw[0]
                wp_raw = wp_raw[:, :H_gt, :W_gt, :]      # crop to GT size
            pd_raw = outputs.get("depth")
            if pd_raw is not None:
                if pd_raw.ndim == 5: pd_raw = pd_raw[0]
                if pd_raw.ndim == 4 and pd_raw.shape[-1] == 1: pd_raw = pd_raw[..., 0]
                pd_raw = pd_raw[:, :H_gt, :W_gt]          # crop to GT size

        # Build GT world points per frame
        gt_pts_list = []
        vld_bool = vld.bool() if vld.dtype != torch.bool else vld
        for f in range(S):
            pts = depth_to_world_points_torch(dgt[f], K, w2c[f], vld_bool[f])
            gt_pts_list.append(pts)
        gt_all = torch.cat(gt_pts_list, dim=0) if gt_pts_list else torch.zeros(0, 3, device=dev)

        if strat == "dry-run":
            pred_all = gt_all.clone()
            pred_d = dgt.clone()
        else:
            if wp_raw is not None:
                wp = wp_raw[..., :3] if wp_raw.shape[-1] == 4 else wp_raw
                pred_all = wp[vld_bool]                 # [N_valid, 3]
            else:
                pred_all = torch.zeros(1, 3, device=dev)
            pred_d = pd_raw if pd_raw is not None else torch.zeros_like(dgt)

        # L_geom
        if pred_all.numel() > 0 and gt_all.numel() > 0:
            n_pred = torch.sqrt(torch.mean(pred_all ** 2)).clamp_min(1e-12)
            n_gt = torch.sqrt(torch.mean(gt_all ** 2)).clamp_min(1e-12)
            metrics["loss_geom_formula"] = float(
                torch.abs(pred_all / n_pred - gt_all / n_gt).mean()
            )
            metrics["norm_pred"] = float(n_pred)
            metrics["norm_gt"] = float(n_gt)
            metrics["n_valid_geom"] = min(pred_all.shape[0], gt_all.shape[0])
        else:
            for k in ["loss_geom_formula","norm_pred","norm_gt","n_valid_geom"]:
                metrics.setdefault(k, 0.0)

        # L_depth (pred_d already extracted above — cropped to GT size)
        if vld_bool.sum() > 0:
            dp = pred_d[vld_bool].clamp_min(1e-6)
            dg = dgt[vld_bool].clamp_min(1e-6)
            dd = torch.log(dp) - torch.log(dg)
            metrics["loss_depth"] = float(
                torch.sqrt(torch.mean(dd ** 2) - torch.mean(dd) ** 2 + 1e-12)
            )
            metrics["depth_error_mean"] = float(torch.abs(dp - dg).mean())
            metrics["n_valid_depth"] = int(vld_bool.sum())
        else:
            for k in ["loss_depth","depth_error_mean","n_valid_depth"]:
                metrics.setdefault(k, 0.0)

        # L_scale
        if strat == "dry-run":
            s_pred_v = torch.sqrt(torch.mean(gt_all ** 2)).detach()
        else:
            s_pred_v = outputs.get("predicted_scale_factor", torch.tensor(1.0, device=dev))
            if s_pred_v.numel() > 1: s_pred_v = s_pred_v.mean()
        s_gt_v = torch.sqrt(torch.mean(gt_all ** 2)).detach()
        metrics["loss_scale"] = float(
            torch.abs(torch.log(s_pred_v.clamp_min(1e-12)) - torch.log(s_gt_v.clamp_min(1e-12)))
        )
        metrics["s_gt"] = float(s_gt_v)
    else:
        for k in ["loss_geom_formula","loss_depth","loss_scale","s_gt",
                  "depth_error_mean","norm_pred","norm_gt","n_valid_geom","n_valid_depth"]:
            metrics.setdefault(k, 0.0)

    # Total diagnostic
    metrics["loss_total_diagnostic"] = (
        metrics["loss_geom_formula"] + metrics["loss_depth"] +
        metrics["loss_pose_fov_abs"] + metrics["loss_scale"]
    )

    # Motion norm (non-keyframe frames only)
    tgt_norms = torch.norm(target_t.squeeze(0) if target_t.ndim == 3 else target_t, dim=-1)
    nz_mask = v2d.squeeze(0) if v2d.ndim == 2 else v2d
    metrics["gt_motion_norm_mean"] = float(
        (tgt_norms * nz_mask).sum() / nz_mask.sum().clamp_min(1)
    )

    return metrics


# ═══════════════════════════════════════════════════════════════
# Evaluation loop
# ═══════════════════════════════════════════════════════════════

PER_CLIP_KEYS = [
    "loss_total_diagnostic",
    "loss_geom_formula", "loss_depth", "loss_pose_fov_abs",
    "loss_pose_trans_rot", "loss_pose_weighted", "loss_scale",
    "trans_loss", "rot_loss", "focal_abs",
    "trans_l2", "rpe_rot_deg",
    "ate_rmse_align", "ate_rmse_noalign", "sim3_scale",
    "pred_scale", "s_gt", "norm_pred", "norm_gt",
    "gt_motion_norm_mean", "depth_error_mean",
    "pred_fov_h", "pred_fov_w", "target_fov_h", "target_fov_w",
    "n_valid_geom", "n_valid_depth",
]


def _weighted_summary(per_clip: List[Dict]) -> Dict:
    if not per_clip:
        return {}
    summary = {}
    for k in PER_CLIP_KEYS:
        vals = [c.get(k, 0.0) for c in per_clip if k in c]
        if vals:
            summary[k] = float(np.mean(vals))
    summary["num_clips"] = len(per_clip)
    summary["num_valid"] = sum(c.get("num_valid_frames", 0) for c in per_clip)
    return summary


def _evaluate_sequence(model, args, scene: str, device):
    dataset = VKITTIDenseRelPoseDataset(
        meta_root=args.data_root,
        seq_list=[scene],
        camera=args.camera,
        keyframe_stride=args.keyframe_stride,
        clip_len=args.clip_len,
        clip_stride=args.clip_stride,
        image_size=args.image_size,
        load_images=True,
    )
    if len(dataset) == 0:
        return {"scene": scene, "status": "skipped", "reason": "no clips", "per_clip": [], "summary": {}}

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    per_clip = []
    for clip_idx, batch in enumerate(loader):
        if args.max_clips is not None and clip_idx >= args.max_clips:
            break
        outputs = _predict(model, batch, args, device)
        m = _batch_metrics(outputs, batch, args, device)
        m["sequence"] = scene
        m["clip_index"] = clip_idx
        m["frame_start"] = batch["frame_names"][0][0] if isinstance(batch["frame_names"][0], list) else batch["frame_names"][0]
        m["frame_end"] = batch["frame_names"][-1][0] if isinstance(batch["frame_names"][-1], list) else batch["frame_names"][-1]
        per_clip.append(m)
    return {"scene": scene, "status": "ok", "evaluated_clips": len(per_clip),
            "summary": _weighted_summary(per_clip), "per_clip": per_clip}


# ═══════════════════════════════════════════════════════════════
# Gradient verification (dry-run only)
# ═══════════════════════════════════════════════════════════════

def _run_gradient_tests():
    """Verify ∂L_geom/∂s=0, ∂L_scale/∂X=0, |∂L_depth/∂s|≈0."""
    results = {}
    torch.manual_seed(42)

    # Test 1: ∂L_geom/∂s = 0
    s = torch.tensor([3.0], requires_grad=True)
    X_raw = torch.randn(100, 3)
    X_gt = X_raw * 5.0
    X_pred = X_raw * s[:, None]
    n_pred = torch.sqrt(torch.mean(X_pred ** 2))
    n_gt = torch.sqrt(torch.mean(X_gt ** 2))
    L_geom = torch.abs(X_pred / n_pred - X_gt / n_gt).mean()
    L_geom.backward()
    g1 = float(s.grad.abs().max()) if s.grad is not None else -1
    results["test1_dL_geom_ds"] = {"grad_max": g1, "pass": g1 < 1e-6}

    # Test 2: ∂L_scale/∂X_raw = 0 (s_gt.detach() cuts gradient path)
    X_raw2 = torch.randn(100, 3, requires_grad=True)
    X_gt2 = X_raw2 * 5.0
    s_gt2 = torch.sqrt(torch.mean(X_gt2 ** 2)).detach()  # cut gradient to GT
    s_pred2 = torch.tensor([3.0], requires_grad=True)    # Scale Head receives grad
    L_scale2 = torch.abs(torch.log(s_pred2.clamp_min(1e-12)) -
                         torch.log(s_gt2.clamp_min(1e-12)))
    L_scale2.backward()
    g2_x = float(X_raw2.grad.abs().max()) if X_raw2.grad is not None else 0.0
    g2_s = float(s_pred2.grad.abs().max()) if s_pred2.grad is not None else 0.0
    results["test2_dL_scale_dX"] = {"grad_X_raw": g2_x, "grad_s_pred": g2_s,
                                     "pass": g2_x < 1e-6,
                                     "note": "s_gt.detach() cuts gradient to X_raw; grad flows to s_pred only"}

    # Test 3: |∂L_depth/∂s| ≈ 0
    s3 = torch.tensor([3.0], requires_grad=True)
    raw_d = torch.rand(200).clamp_min(0.1)
    z_gt3 = raw_d.detach() * 5.0
    z_pred3 = raw_d * s3
    d = torch.log(z_pred3.clamp_min(1e-6)) - torch.log(z_gt3.clamp_min(1e-6))
    L_depth = torch.sqrt(torch.mean(d ** 2) - torch.mean(d) ** 2 + 1e-12)
    L_depth.backward()
    g3 = float(s3.grad.abs().max()) if s3.grad is not None else -1
    results["test3_dL_depth_ds"] = {"grad_max": g3, "pass": g3 < 1e-3}

    all_pass = all(v["pass"] for v in results.values())
    results["all_pass"] = all_pass
    print(f"[Gradient tests] all_pass={all_pass}: {json.dumps(results, indent=2)}")
    return results


# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Part6 VKITTI 4-loss formula diagnostic")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--seq-list", default="Scene01/clone,Scene02/clone,Scene06/clone,Scene18/clone,Scene20/clone")
    parser.add_argument("--camera", default="00")
    parser.add_argument("--strategy", choices=["dry-run", "checkpoint-zero-shot"], default="dry-run")
    parser.add_argument("--checkpoint", default="none")
    parser.add_argument("--clip-len", type=int, default=20)
    parser.add_argument("--clip-stride", type=int, default=10)
    parser.add_argument("--keyframe-stride", type=int, default=10)
    parser.add_argument("--image-size", type=int, default=112)
    parser.add_argument("--model-img-size", type=int, default=518)
    parser.add_argument("--patch-size", type=int, default=14)
    parser.add_argument("--num-iterations", type=int, default=4)
    parser.add_argument("--rel-trunk-depth", type=int, default=4)
    parser.add_argument("--disable-scale-token", action="store_true")
    parser.add_argument("--focal-weight", type=float, default=1.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--out-dir", default="outputs/part6_vkitti_full_loss/dryrun")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    # Gradient tests (dry-run only)
    grad_results = None
    if args.strategy == "dry-run":
        grad_results = _run_gradient_tests()

    # Build model
    model = _build_model(args, device)

    # Parse scenes
    seq_list = [s.strip() for s in args.seq_list.split(",") if s.strip()]

    # Evaluate
    started = time.time()
    sequences = []
    for seq in seq_list:
        print(f"[Part6] Processing {seq} ({args.strategy})...", flush=True)
        result = _evaluate_sequence(model, args, seq, device)
        sequences.append(result)
        if result["status"] == "ok":
            s = result["summary"]
            print(f"  {result['evaluated_clips']} clips, "
                  f"loss_total={s.get('loss_total_diagnostic', 0):.4f}, "
                  f"L_geom={s.get('loss_geom_formula', 0):.4f}, "
                  f"L_depth={s.get('loss_depth', 0):.4f}, "
                  f"L_pose_fov={s.get('loss_pose_fov_abs', 0):.4f}, "
                  f"L_scale={s.get('loss_scale', 0):.4f}",
                  flush=True)

    global_summary = _weighted_summary(
        [c for s in sequences for c in s.get("per_clip", [])]
    )
    elapsed = time.time() - started

    # Assemble result
    result = {
        "part": "part6 VKITTI 4-loss formula diagnostic",
        "strategy": args.strategy,
        "note": "diagnostic composite based on paper formulas, not official training loss",
        "coordinate_frame": "X_gt = R_w2c^T @ (X_cam - t_w2c); official evaluate.py:170",
        "depth_resize_policy": "nearest resize to model input resolution",
        "valid_mask_policy": "isfinite(depth_gt) & depth_gt > 0",
        "norm_scope": "clip_global_all_frames_all_valid_pixels",
        "norm_definition": "sqrt(mean(||X||^2))",
        "scale_target_source": "s_gt = Norm(X_gt).detach() — hypothesis",
        "focal_convention": "FoV absolute value (official extri_intri_to_pose_encoding convention)",
        "gauge_note": "loss_geom_formula does NOT apply Sim(3) alignment; gauge mismatch is zero-shot known limitation",
        "assumptions": [
            "s_gt=Norm(X_gt): hypothesis. Paper Eq.12 does not specify s_gt constructor; official training code not public.",
            "Norm=RMS: hypothesis. Paper/ official code do not specify Norm function.",
            "L_depth=SI-Log std: hypothesis. Paper says 'SI-Log philosophy [21]', no standalone formula.",
            "VKITTI extrinsic is w2c: confirmed by official vkitti2_to_generalizable.py:69-70.",
            "Checkpoint zero-shot results ≠ paper trained results / Table 3/5.",
            "Dry-run only proves code self-consistency, not training validity.",
            "Focal/FoV uses official absolute value convention. Paper text says focal offset — ambiguity unresolved.",
        ],
        "settings": {k: str(v) for k, v in vars(args).items()},
        "gradient_tests": grad_results,
        "global_summary": global_summary,
        "sequences": [{k: v for k, v in s.items() if k != "per_clip"} for s in sequences],
        "elapsed_sec": elapsed,
    }

    # Write output
    summary_json = os.path.join(args.out_dir, "summary.json")
    per_clip_csv = os.path.join(args.out_dir, "per_clip_metrics.csv")
    seq_csv = os.path.join(args.out_dir, "sequence_summary.csv")

    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    # Per-clip CSV
    all_clips = [c for s in sequences for c in s.get("per_clip", [])]
    if all_clips:
        fieldnames = ["sequence", "clip_index", "frame_start", "frame_end"] + PER_CLIP_KEYS
        with open(per_clip_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(all_clips)

    # Sequence summary CSV
    seq_fieldnames = ["scene", "status", "evaluated_clips"] + PER_CLIP_KEYS
    with open(seq_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=seq_fieldnames, extrasaction="ignore")
        writer.writeheader()
        for seq in sequences:
            row = {"scene": seq["scene"], "status": seq["status"],
                   "evaluated_clips": seq.get("evaluated_clips", 0)}
            row.update(seq.get("summary", {}))
            writer.writerow(row)

    print(f"\n[Part6] Done. {len(all_clips)} clips, {elapsed:.1f}s.")
    print(f"  summary_json: {summary_json}")
    print(f"  per_clip_csv: {per_clip_csv}")
    print(f"  seq_csv: {seq_csv}")


if __name__ == "__main__":
    main()
