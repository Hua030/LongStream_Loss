"""
Part 8: VKITTI scale-aware translation-loss diagnostic.

This script is intentionally placed under outputs/part8 so the experiment does
not modify model forward code. It computes two new translation losses:

  1. loss_t_metric_global_vec:
       mean(sum(abs(pred_t_metric - gt_t)) / s_ref_vec)

  2. loss_t_raw_norm_vec:
       mean(sum(abs(raw_pred_t - gt_t / s_ref_vec)))

where s_ref_vec = sqrt(mean(||X_gt||^2)) is a clip-level GT-only scale
computed from dense VKITTI GT depth. It is a diagnostic approximation to the
paper's s_gt, not an officially confirmed training target.
"""

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

from longstream.core.model import LongStreamModel
from longstream.data.vkitti_dense_relpose import VKITTIDenseRelPoseDataset


SEQ_COLORS = {
    "Scene01/clone": "#1f77b4",
    "Scene02/clone": "#ff7f0e",
    "Scene06/clone": "#2ca02c",
    "Scene18/clone": "#d62728",
    "Scene20/clone": "#9467bd",
}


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


def depth_to_world_points_torch(
    depth: torch.Tensor, K: torch.Tensor, w2c: torch.Tensor, valid: torch.Tensor
) -> torch.Tensor:
    """GT depth to world points using w2c: X_world = R^T (X_cam - t)."""
    ys, xs = torch.nonzero(valid, as_tuple=True)
    if ys.numel() == 0:
        return torch.empty(0, 3, dtype=depth.dtype, device=depth.device)
    z = depth[ys, xs]
    fx, fy = K[0, 0].clamp_min(1e-12), K[1, 1].clamp_min(1e-12)
    cx, cy = K[0, 2], K[1, 2]
    x = (xs.float() - cx) * z / fx
    y = (ys.float() - cy) * z / fy
    pts_cam = torch.stack([x, y, z], dim=1)
    R = w2c[:3, :3]
    t = w2c[:3, 3]
    return (pts_cam - t.unsqueeze(0)) @ R


def compute_gt_scales(gt_points: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Return both old coordinate-wise RMS and vector-distance RMS."""
    if gt_points.numel() == 0:
        one = torch.tensor(1.0, device=gt_points.device)
        return {"s_ref_coord": one, "s_ref_vec": one}
    s_coord = torch.sqrt(torch.mean(gt_points ** 2)).clamp_min(1e-12).detach()
    s_vec = torch.sqrt(torch.mean(torch.sum(gt_points ** 2, dim=-1))).clamp_min(1e-12).detach()
    return {"s_ref_coord": s_coord, "s_ref_vec": s_vec}


def model_cfg(args) -> Dict:
    return {
        "checkpoint": args.checkpoint,
        "strict_load": False,
        "longstream_cfg": {
            "img_size": args.model_img_size,
            "patch_size": args.patch_size,
            "embed_dim": 1024,
            "window_size": max(args.clip_len, args.keyframe_stride),
            "use_role_embedding": False,
            "enable_scale_token": True,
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


def build_model(args, device: torch.device) -> LongStreamModel:
    model = LongStreamModel(model_cfg(args)).to(device)
    model.eval()
    return model


def _frame_names_from_batch(batch) -> List[str]:
    names = batch["frame_names"]
    out = []
    for item in names:
        if isinstance(item, (list, tuple)):
            out.append(str(item[0]))
        else:
            out.append(str(item))
    return out


def compute_clip_metrics(outputs, batch, args, device, scene: str, clip_idx: int):
    target_pose = batch["rel_pose_enc"].to(device)
    if target_pose.ndim == 2:
        target_pose = target_pose.unsqueeze(0)
    gt_t = target_pose[..., :3]

    metric_pose = outputs.get("rel_pose_enc")
    if metric_pose is None:
        raise KeyError("Model output missing rel_pose_enc")
    if metric_pose.ndim == 2:
        metric_pose = metric_pose.unsqueeze(0)
    pred_t_metric = metric_pose[..., :3]

    s_pred = outputs.get("predicted_scale_factor")
    if s_pred is None:
        s_pred = torch.ones(pred_t_metric.shape[0], dtype=pred_t_metric.dtype, device=device)
    s_pred_scalar = s_pred.reshape(-1)[0].clamp_min(1e-12)

    raw_pose = outputs.get("raw_rel_pose_enc")
    raw_source = "raw_rel_pose_enc"
    if raw_pose is None:
        raw_source = "rel_pose_enc_div_s_pred"
        raw_t = pred_t_metric / s_pred_scalar.view(1, 1, 1)
    else:
        if raw_pose.ndim == 2:
            raw_pose = raw_pose.unsqueeze(0)
        raw_t = raw_pose[..., :3]

    dgt = batch["depth_gt"].squeeze(0).to(device)
    valid_depth = batch["valid_depth_mask"].squeeze(0).to(device).bool()
    K = batch["intrinsics"].squeeze(0).to(device)
    if K.ndim == 3:
        K = K[0]
    w2c = batch["w2c_matrices"].squeeze(0).to(device)

    gt_pts = []
    for f in range(dgt.shape[0]):
        gt_pts.append(depth_to_world_points_torch(dgt[f], K, w2c[f], valid_depth[f]))
    gt_all = torch.cat(gt_pts, dim=0) if gt_pts else torch.zeros(0, 3, device=device)
    scales = compute_gt_scales(gt_all)
    s_ref_coord = scales["s_ref_coord"]
    s_ref_vec = scales["s_ref_vec"]

    is_keyframe = batch["is_keyframe"].to(device)
    if is_keyframe.ndim == 1:
        is_keyframe = is_keyframe.unsqueeze(0)
    valid_pose = ~is_keyframe.bool()

    gt_norm = torch.linalg.norm(gt_t, dim=-1).clamp_min(1e-6)
    err_metric_l1 = torch.abs(pred_t_metric - gt_t).sum(dim=-1)
    err_raw_vec_l1 = torch.abs(raw_t - gt_t / s_ref_vec).sum(dim=-1)
    err_raw_coord_l1 = torch.abs(raw_t - gt_t / s_ref_coord).sum(dim=-1)

    loss_pair_old = err_metric_l1 / gt_norm
    loss_metric_global_vec = err_metric_l1 / s_ref_vec
    loss_metric_global_coord = err_metric_l1 / s_ref_coord
    loss_raw_norm_vec = err_raw_vec_l1
    loss_raw_norm_coord = err_raw_coord_l1

    v = valid_pose
    denom = v.sum().clamp_min(1)

    def masked_mean(x):
        return float((x * v).sum().detach().cpu() / denom.detach().cpu())

    consistency = torch.linalg.norm(raw_t * s_pred_scalar - pred_t_metric, dim=-1)
    metric_l2 = torch.linalg.norm(pred_t_metric - gt_t, dim=-1)
    raw_l2_vec = torch.linalg.norm(raw_t - gt_t / s_ref_vec, dim=-1)
    motion_norm = torch.linalg.norm(gt_t, dim=-1)

    per_clip = {
        "sequence": scene,
        "clip_index": clip_idx,
        "frame_start": _frame_names_from_batch(batch)[0],
        "frame_end": _frame_names_from_batch(batch)[-1],
        "num_valid_frames": int(v.sum().detach().cpu()),
        "raw_t_source": raw_source,
        "s_pred": float(s_pred_scalar.detach().cpu()),
        "s_ref_coord": float(s_ref_coord.detach().cpu()),
        "s_ref_vec": float(s_ref_vec.detach().cpu()),
        "sqrt3_ratio": float((s_ref_vec / s_ref_coord).detach().cpu()),
        "log_s_pred_over_s_ref_vec": float((torch.log(s_pred_scalar) - torch.log(s_ref_vec)).detach().cpu()),
        "loss_t_pair_norm_old": masked_mean(loss_pair_old),
        "loss_t_metric_global_vec": masked_mean(loss_metric_global_vec),
        "loss_t_raw_norm_vec": masked_mean(loss_raw_norm_vec),
        "loss_t_metric_global_coord": masked_mean(loss_metric_global_coord),
        "loss_t_raw_norm_coord": masked_mean(loss_raw_norm_coord),
        "trans_l1_metric_m": masked_mean(err_metric_l1),
        "trans_l2_metric_m": masked_mean(metric_l2),
        "raw_l2_norm_vec": masked_mean(raw_l2_vec),
        "gt_motion_norm_mean": masked_mean(motion_norm),
        "gt_motion_norm_min": float(motion_norm[v].min().detach().cpu()) if int(v.sum()) else 0.0,
        "raw_metric_consistency_l2": masked_mean(consistency),
    }

    names = _frame_names_from_batch(batch)
    per_frame = []
    for i in range(gt_t.shape[1]):
        row = {
            "sequence": scene,
            "clip_index": clip_idx,
            "frame_index_in_clip": i,
            "frame_name": names[i],
            "is_keyframe": bool(is_keyframe[0, i].detach().cpu()),
            "valid_pose": bool(valid_pose[0, i].detach().cpu()),
            "s_pred": per_clip["s_pred"],
            "s_ref_coord": per_clip["s_ref_coord"],
            "s_ref_vec": per_clip["s_ref_vec"],
            "gt_motion_norm": float(motion_norm[0, i].detach().cpu()),
            "loss_t_pair_norm_old": float(loss_pair_old[0, i].detach().cpu()),
            "loss_t_metric_global_vec": float(loss_metric_global_vec[0, i].detach().cpu()),
            "loss_t_raw_norm_vec": float(loss_raw_norm_vec[0, i].detach().cpu()),
            "metric_l2_m": float(metric_l2[0, i].detach().cpu()),
            "raw_l2_norm_vec": float(raw_l2_vec[0, i].detach().cpu()),
            "raw_metric_consistency_l2": float(consistency[0, i].detach().cpu()),
        }
        for axis, name in enumerate(("x", "y", "z")):
            row[f"gt_t_{name}"] = float(gt_t[0, i, axis].detach().cpu())
            row[f"pred_t_metric_{name}"] = float(pred_t_metric[0, i, axis].detach().cpu())
            row[f"raw_pred_t_{name}"] = float(raw_t[0, i, axis].detach().cpu())
            row[f"target_t_norm_vec_{name}"] = float((gt_t[0, i, axis] / s_ref_vec).detach().cpu())
        per_frame.append(row)

    return per_clip, per_frame


def summarize(rows: List[Dict]) -> Dict:
    if not rows:
        return {}
    keys = [
        "s_pred",
        "s_ref_coord",
        "s_ref_vec",
        "sqrt3_ratio",
        "log_s_pred_over_s_ref_vec",
        "loss_t_pair_norm_old",
        "loss_t_metric_global_vec",
        "loss_t_raw_norm_vec",
        "loss_t_metric_global_coord",
        "loss_t_raw_norm_coord",
        "trans_l1_metric_m",
        "trans_l2_metric_m",
        "raw_l2_norm_vec",
        "gt_motion_norm_mean",
        "gt_motion_norm_min",
        "raw_metric_consistency_l2",
    ]
    out = {"num_clips": len(rows), "num_valid_frames": int(sum(r["num_valid_frames"] for r in rows))}
    for key in keys:
        vals = np.asarray([float(r[key]) for r in rows if key in r], dtype=np.float64)
        if vals.size:
            out[key] = float(vals.mean())
            out[f"{key}_median"] = float(np.median(vals))
            out[f"{key}_max"] = float(vals.max())
    return out


def write_csv(path: str, rows: List[Dict], fieldnames: List[str]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def plot_outputs(per_clip: List[Dict], out_dir: str):
    by_scene = defaultdict(list)
    for row in per_clip:
        by_scene[row["sequence"]].append(row)
    scenes = list(by_scene.keys())

    def mean_for(scene, key):
        return float(np.mean([r[key] for r in by_scene[scene]]))

    def plot_loss_bars(plot_scenes, specs, title, filename):
        x = np.arange(len(plot_scenes))
        width = min(0.8 / max(len(specs), 1), 0.28)
        offsets = (np.arange(len(specs)) - (len(specs) - 1) / 2.0) * width
        fig, ax = plt.subplots(figsize=(12, 5))
        for offset, (key, label, color) in zip(offsets, specs):
            ax.bar(
                x + offset,
                [mean_for(s, key) for s in plot_scenes],
                width,
                label=label,
                color=color,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(plot_scenes, rotation=20, ha="right")
        ax.set_ylabel("Mean translation loss")
        ax.set_title(title)
        ax.legend()
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, filename), dpi=160)
        plt.close(fig)

    loss_specs_all = [
        ("loss_t_pair_norm_old", "old: /||gt_t||", "#9e9e9e"),
        ("loss_t_metric_global_vec", "metric global: /s_ref_vec", "#1f77b4"),
        ("loss_t_raw_norm_vec", "raw norm: raw vs gt/s_ref_vec", "#d62728"),
    ]
    loss_specs_new = [
        ("loss_t_metric_global_vec", "metric global: /s_ref_vec", "#1f77b4"),
        ("loss_t_raw_norm_vec", "raw norm: raw vs gt/s_ref_vec", "#d62728"),
    ]

    # Figure 1: old vs new losses by scene.
    plot_loss_bars(
        scenes,
        loss_specs_all,
        "Part 8: Translation Loss Variants by VKITTI Scene",
        "fig1_loss_variants_by_scene.png",
    )

    # Figure 1b: same comparison without Scene06, so the old-loss bars are readable.
    scenes_without_06 = [s for s in scenes if s != "Scene06/clone"]
    plot_loss_bars(
        scenes_without_06,
        loss_specs_all,
        "Translation Loss Variants by Scene (without Scene06)",
        "fig1b_loss_variants_by_scene_without_scene06.png",
    )

    # Figure 1c: only the two new scale-aware losses.
    plot_loss_bars(
        scenes,
        loss_specs_new,
        "Scale-Aware Translation Losses by VKITTI Scene",
        "fig1c_new_losses_by_scene_no_old.png",
    )

    # Figure 1d: old loss vs the s_ref_vec metric-global loss only.
    plot_loss_bars(
        scenes,
        [
            ("loss_t_pair_norm_old", "old: /||gt_t||", "#9e9e9e"),
            ("loss_t_metric_global_vec", "metric global: /s_ref_vec", "#1f77b4"),
        ],
        "Old Pair-Normalized Loss vs s_ref_vec Global Loss",
        "fig1d_old_vs_metric_global_vec.png",
    )

    # Figure 1e: only the s_ref_vec metric-global loss by scene.
    # Keep the historical filename because the report already links to it.
    plot_loss_bars(
        scenes,
        [("loss_t_metric_global_vec", "metric global: /s_ref_vec", "#1f77b4")],
        "s_ref_vec Metric-Global Translation Loss by VKITTI Scene",
        "fig1e_metric_global_vec_histogram.png",
    )

    x = np.arange(len(scenes))
    width = 0.25

    # Figure 2: small motion amplification.
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = [SEQ_COLORS.get(r["sequence"], "#333333") for r in per_clip]
    ax.scatter(
        [r["gt_motion_norm_mean"] for r in per_clip],
        [r["loss_t_pair_norm_old"] for r in per_clip],
        s=20,
        c=colors,
        alpha=0.75,
        label="old /||gt_t||",
    )
    ax.scatter(
        [r["gt_motion_norm_mean"] for r in per_clip],
        [r["loss_t_metric_global_vec"] for r in per_clip],
        s=20,
        facecolors="none",
        edgecolors=colors,
        alpha=0.75,
        label="metric /s_ref_vec",
    )
    ax.set_xlabel("Mean GT relative motion norm (m)")
    ax.set_ylabel("Loss")
    ax.set_yscale("log")
    ax.set_title("Pair-Normalized Loss Amplifies Small-Motion Clips")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_motion_vs_loss_scatter.png"), dpi=160)
    plt.close(fig)

    # Figure 3: scale definitions.
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - width, [mean_for(s, "s_pred") for s in scenes], width, label="s_pred", color="#2ca02c")
    ax.bar(x, [mean_for(s, "s_ref_coord") for s in scenes], width, label="s_ref_coord", color="#ff7f0e")
    ax.bar(x + width, [mean_for(s, "s_ref_vec") for s in scenes], width, label="s_ref_vec", color="#9467bd")
    ax.set_xticks(x)
    ax.set_xticklabels(scenes, rotation=20, ha="right")
    ax.set_ylabel("Scale")
    ax.set_title("Scale Head Output vs GT-Only Reference Scales")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_scale_definitions.png"), dpi=160)
    plt.close(fig)

    # Figure 4: raw normalized loss vs metric-global loss, colored by log scale error.
    fig, ax = plt.subplots(figsize=(7, 5))
    log_err = np.asarray([r["log_s_pred_over_s_ref_vec"] for r in per_clip])
    sc = ax.scatter(
        [r["loss_t_raw_norm_vec"] for r in per_clip],
        [r["loss_t_metric_global_vec"] for r in per_clip],
        c=log_err,
        cmap="coolwarm",
        s=26,
        alpha=0.8,
    )
    ax.set_xlabel("L_t_raw_norm_vec")
    ax.set_ylabel("L_t_metric_global_vec")
    ax.set_title("Raw Pose Error vs Metric Output Error")
    ax.grid(alpha=0.25)
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("log(s_pred / s_ref_vec)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig4_raw_vs_metric_loss.png"), dpi=160)
    plt.close(fig)


def write_markdown(path: str, result: Dict):
    g = result["global_summary"]
    seqs = result["sequence_summary"]

    lines = []
    lines.append("# Part 8: 新 loss 分析\n")
    lines.append("## 1. 实验目的\n")
    lines.append(
        "本实验只分析 loss-pose 的 translation 部分，目标是比较旧的逐 pair 归一化 loss 和两个 scale-aware 新 loss。"
        "代码和结果都放在 `outputs/part8`，没有修改模型 forward 主代码。\n"
    )
    lines.append("## 2. 三个尺度量\n")
    lines.append("```text\ns_pred      = 模型 scale head 输出\ns_ref_coord = sqrt(mean(X_gt^2))，Part 6 旧用法，坐标分量 RMS\ns_ref_vec   = sqrt(mean(||X_gt||^2))，本实验主尺度，3D 点到原点距离 RMS\n```\n")
    lines.append(
        "`s_ref_vec` 来自 VKITTI dense GT depth 反投影得到的 `X_gt`。"
        "它是本文对论文 `s_gt` 的 GT-only diagnostic approximation；官方训练代码未公开，所以不能写成论文确认公式。\n"
    )
    lines.append("## 3. 两种新 translation loss\n")
    lines.append("```text\nL_t_metric_global = mean(sum(|pred_t_metric - gt_t|) / s_ref_vec)\nL_t_raw_norm      = mean(sum(|raw_pred_t - gt_t / s_ref_vec|))\n```\n")
    lines.append(
        "`L_t_metric_global` 检查 scale 后米制 translation 是否正确；"
        "`L_t_raw_norm` 检查 scale 前 raw pose head 是否预测归一化 translation。\n"
    )
    lines.append("## 4. 全局结果\n")
    lines.append("| Metric | Mean | Median | Max |\n")
    lines.append("|---|---:|---:|---:|\n")
    for key in [
        "loss_t_pair_norm_old",
        "loss_t_metric_global_vec",
        "loss_t_raw_norm_vec",
        "s_pred",
        "s_ref_coord",
        "s_ref_vec",
        "log_s_pred_over_s_ref_vec",
        "raw_metric_consistency_l2",
    ]:
        lines.append(
            f"| `{key}` | {g.get(key, 0):.6g} | {g.get(key + '_median', 0):.6g} | {g.get(key + '_max', 0):.6g} |\n"
        )
    lines.append("\n## 5. 分 scene 结果\n")
    lines.append("| Scene | Clips | old pair norm | metric global vec | raw norm vec | s_pred | s_ref_vec |\n")
    lines.append("|---|---:|---:|---:|---:|---:|---:|\n")
    for row in seqs:
        lines.append(
            f"| {row['scene']} | {row['num_clips']} | {row['loss_t_pair_norm_old']:.6g} | "
            f"{row['loss_t_metric_global_vec']:.6g} | {row['loss_t_raw_norm_vec']:.6g} | "
            f"{row['s_pred']:.6g} | {row['s_ref_vec']:.6g} |\n"
        )
    lines.append("\n## 6. 结果可视化\n\n")
    lines.append("### 6.1 三种 translation loss 的 scene 级对比\n\n")
    lines.append("![三种 translation loss 的 scene 级对比](fig1_loss_variants_by_scene.png)\n\n")
    lines.append("这张图直接比较旧的 `loss_t_pair_norm_old`、新的 `L_t_metric_global` 和 `L_t_raw_norm`。Scene06 的旧 loss 明显异常偏大，而用 `s_ref_vec` 做 clip 级全局归一化后，metric-global loss 回到和其他 scene 接近的量级。\n\n")
    lines.append("![去掉 Scene06 后的三种 translation loss 对比](fig1b_loss_variants_by_scene_without_scene06.png)\n\n")
    lines.append("去掉 Scene06 后，旧 loss 的 y 轴不再被极端值完全拉开，可以更清楚地看到 Scene02 仍然有明显偏大的旧 loss。这说明问题不只出现在一个 scene 上，而是逐 pair 分母在局部 motion 较小时都会带来不稳定。\n\n")
    lines.append("![只比较两种新 translation loss](fig1c_new_losses_by_scene_no_old.png)\n\n")
    lines.append("这张图去掉旧 loss，只比较 `L_t_metric_global` 和 `L_t_raw_norm`。`L_t_metric_global` 在五个 scene 上都很小且相对稳定，说明用 clip 级全局尺度后，metric translation error 不再被小 motion clip 主导；`L_t_raw_norm` 反映的是 scale 前 raw translation 与 `gt_t / s_ref_vec` 的差距，数值更大，说明 raw pose head 和 scale head 的分工仍需要单独解释。\n\n")
    lines.append("![仅旧 loss 与 s_ref_vec global loss 对比](fig1d_old_vs_metric_global_vec.png)\n\n")
    lines.append("这张图只保留旧的逐 pair 归一化 loss 和 `s_ref_vec` 版本的 `L_t_metric_global`。它更直接地显示：旧 loss 的异常大值主要来自分母 `||gt_t||` 随局部运动变化，而 `s_ref_vec` 是当前 clip 级全局尺度，所有有效帧共用同一个分母，因此跨 scene 更稳定。\n\n")
    lines.append("![仅 s_ref_vec global loss 的五个 scene 对比](fig1e_metric_global_vec_histogram.png)\n\n")
    lines.append("这张图只保留 `loss_t_metric_global_vec`，横轴是五个 VKITTI scene，纵轴是 loss。它去掉旧 loss 和 raw loss 后，可以单独观察 `s_ref_vec` 全局尺度归一化后的 translation loss 是否跨 scene 稳定。\n\n")
    lines.append("### 6.2 小 motion 对旧 loss 的放大\n\n")
    lines.append("![小 motion 对旧 loss 的放大](fig2_motion_vs_loss_scatter.png)\n\n")
    lines.append("旧 loss 的分母是 `||gt_t||`，当某个 clip 的局部相对运动很小时，即使米制 translation error 不极端，loss 也会被放大。空心点表示新的 `metric / s_ref_vec`，它不再随 pair motion 分母剧烈波动。\n\n")
    lines.append("### 6.3 三种 scale 的数值关系\n\n")
    lines.append("![三种 scale 的数值关系](fig3_scale_definitions.png)\n\n")
    lines.append("`s_pred` 是模型 scale head 输出；`s_ref_coord` 是 Part 6 旧的坐标分量 RMS；`s_ref_vec` 是本实验主尺度，即 3D 点到原点距离的 RMS。`s_ref_vec` 和 `s_ref_coord` 只差常数 `sqrt(3)`，但 `s_ref_vec` 的几何解释更清楚。\n\n")
    lines.append("### 6.4 raw normalized loss 与 metric-global loss\n\n")
    lines.append("![raw normalized loss 与 metric-global loss](fig4_raw_vs_metric_loss.png)\n\n")
    lines.append("横轴是 scale 前 raw translation 在归一化空间里的误差，纵轴是 scale 后 metric translation 用全局尺度归一化后的误差。颜色表示 `log(s_pred / s_ref_vec)`，用于观察 scale head 与 GT-only reference scale 的偏差。\n")
    lines.append("\n## 7. 输出文件\n")
    lines.append("- `per_clip_new_losses.csv`: 每个 clip 的聚合 loss 和 scale。\n")
    lines.append("- `per_frame_intermediates.csv`: 每帧 translation、target normalization 和 per-frame loss 中间值。\n")
    lines.append("- `sequence_summary.csv`: scene 级聚合。\n")
    lines.append("- `summary.json`: 配置、假设和全局结果。\n")
    lines.append("\n## 8. 边界声明\n")
    lines.append(
        "本实验没有复现官方训练 loss。公开官方代码只有 `T = T / gt_pts3d_scale` 和 "
        "`s_pred` 乘到 translation/depth/pointmap 的线索；`gt_pts3d_scale` 的构造函数未公开。"
        "因此 `s_ref_vec` 是合理诊断尺度，不是官方确认的 `s_gt`。\n"
    )

    with open(path, "w", encoding="utf-8") as f:
        f.writelines(lines)


def main():
    parser = argparse.ArgumentParser(description="Part8 VKITTI new translation-loss analysis")
    parser.add_argument("--data-root", default=os.path.join(REPO_ROOT, "..", "data", "vkitti_longstream"))
    parser.add_argument("--seq-list", default="Scene01/clone,Scene02/clone,Scene06/clone,Scene18/clone,Scene20/clone")
    parser.add_argument("--camera", default="00")
    parser.add_argument("--checkpoint", default=os.path.join(REPO_ROOT, "checkpoints", "50_longstream.pt"))
    parser.add_argument("--clip-len", type=int, default=20)
    parser.add_argument("--clip-stride", type=int, default=10)
    parser.add_argument("--keyframe-stride", type=int, default=10)
    parser.add_argument("--image-size", type=int, default=112)
    parser.add_argument("--model-img-size", type=int, default=518)
    parser.add_argument("--patch-size", type=int, default=14)
    parser.add_argument("--num-iterations", type=int, default=4)
    parser.add_argument("--rel-trunk-depth", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--out-dir", default=SCRIPT_DIR)
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    device = torch.device(args.device)
    os.makedirs(args.out_dir, exist_ok=True)

    started = time.time()
    model = build_model(args, device)

    per_clip_rows = []
    per_frame_rows = []
    seq_list = [s.strip() for s in args.seq_list.split(",") if s.strip()]

    for scene in seq_list:
        print(f"[Part8] Processing {scene}...", flush=True)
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
        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
        scene_rows = []
        for clip_idx, batch in enumerate(loader):
            if args.max_clips is not None and clip_idx >= args.max_clips:
                break
            images = _pad_to_multiple(batch["images"].to(device), args.patch_size)
            with torch.no_grad():
                outputs = model(
                    images=images,
                    mode="causal",
                    rel_pose_inputs={
                        "is_keyframe": batch["is_keyframe"].to(device),
                        "keyframe_indices": batch["keyframe_indices"].to(device),
                        "num_iterations": args.num_iterations,
                    },
                    is_keyframe=batch["is_keyframe"].to(device),
                )
            clip_row, frame_rows = compute_clip_metrics(outputs, batch, args, device, scene, clip_idx)
            per_clip_rows.append(clip_row)
            per_frame_rows.extend(frame_rows)
            scene_rows.append(clip_row)
            if (clip_idx + 1) % 20 == 0:
                print(f"  {scene}: {clip_idx + 1} clips", flush=True)
        if scene_rows:
            s = summarize(scene_rows)
            print(
                f"  done {len(scene_rows)} clips: old={s['loss_t_pair_norm_old']:.4f}, "
                f"metric_global={s['loss_t_metric_global_vec']:.4f}, "
                f"raw_norm={s['loss_t_raw_norm_vec']:.4f}",
                flush=True,
            )

    sequence_summary = []
    grouped = defaultdict(list)
    for row in per_clip_rows:
        grouped[row["sequence"]].append(row)
    for scene, rows in grouped.items():
        item = {"scene": scene}
        item.update(summarize(rows))
        sequence_summary.append(item)

    global_summary = summarize(per_clip_rows)
    result = {
        "part": "part8 VKITTI scale-aware translation-loss diagnostic",
        "note": "diagnostic approximation, not official training loss",
        "settings": {k: str(v) for k, v in vars(args).items()},
        "scale_definitions": {
            "s_pred": "model scale head output",
            "s_ref_coord": "sqrt(mean(X_gt^2)); coordinate-wise RMS; Part6 historical scale",
            "s_ref_vec": "sqrt(mean(||X_gt||^2)); vector-distance RMS; Part8 main scale",
            "s_ref_relation": "s_ref_vec = sqrt(3) * s_ref_coord up to floating point error",
        },
        "loss_definitions": {
            "loss_t_pair_norm_old": "mean(sum(|pred_t_metric - gt_t|) / ||gt_t||)",
            "loss_t_metric_global_vec": "mean(sum(|pred_t_metric - gt_t|) / s_ref_vec)",
            "loss_t_raw_norm_vec": "mean(sum(|raw_pred_t - gt_t / s_ref_vec|))",
        },
        "assumptions": [
            "s_ref_vec is a GT-only diagnostic approximation to paper s_gt; official training code is not public.",
            "raw_pred_t is read from raw_rel_pose_enc when available; otherwise it is reconstructed as rel_pose_enc translation divided by s_pred.",
            "VKITTI extrinsics are w2c and GT depth is metric after Part5 conversion.",
        ],
        "global_summary": global_summary,
        "sequence_summary": sequence_summary,
        "elapsed_sec": time.time() - started,
    }

    per_clip_fields = [
        "sequence",
        "clip_index",
        "frame_start",
        "frame_end",
        "num_valid_frames",
        "raw_t_source",
        "s_pred",
        "s_ref_coord",
        "s_ref_vec",
        "sqrt3_ratio",
        "log_s_pred_over_s_ref_vec",
        "loss_t_pair_norm_old",
        "loss_t_metric_global_vec",
        "loss_t_raw_norm_vec",
        "loss_t_metric_global_coord",
        "loss_t_raw_norm_coord",
        "trans_l1_metric_m",
        "trans_l2_metric_m",
        "raw_l2_norm_vec",
        "gt_motion_norm_mean",
        "gt_motion_norm_min",
        "raw_metric_consistency_l2",
    ]
    per_frame_fields = [
        "sequence",
        "clip_index",
        "frame_index_in_clip",
        "frame_name",
        "is_keyframe",
        "valid_pose",
        "s_pred",
        "s_ref_coord",
        "s_ref_vec",
        "gt_motion_norm",
        "loss_t_pair_norm_old",
        "loss_t_metric_global_vec",
        "loss_t_raw_norm_vec",
        "metric_l2_m",
        "raw_l2_norm_vec",
        "raw_metric_consistency_l2",
        "gt_t_x",
        "gt_t_y",
        "gt_t_z",
        "pred_t_metric_x",
        "pred_t_metric_y",
        "pred_t_metric_z",
        "raw_pred_t_x",
        "raw_pred_t_y",
        "raw_pred_t_z",
        "target_t_norm_vec_x",
        "target_t_norm_vec_y",
        "target_t_norm_vec_z",
    ]
    seq_fields = ["scene"] + list(global_summary.keys())

    write_csv(os.path.join(args.out_dir, "per_clip_new_losses.csv"), per_clip_rows, per_clip_fields)
    write_csv(os.path.join(args.out_dir, "per_frame_intermediates.csv"), per_frame_rows, per_frame_fields)
    write_csv(os.path.join(args.out_dir, "sequence_summary.csv"), sequence_summary, seq_fields)
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    plot_outputs(per_clip_rows, args.out_dir)
    write_markdown(os.path.join(args.out_dir, "part8-新loss分析.md"), result)

    print(f"[Part8] Done: {len(per_clip_rows)} clips, {time.time() - started:.1f}s")
    print(f"[Part8] Output: {args.out_dir}")


if __name__ == "__main__":
    main()
