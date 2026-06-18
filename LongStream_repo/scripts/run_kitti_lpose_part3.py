import argparse
import csv
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from longstream.core.model import LongStreamModel
from longstream.data.relpose import KITTIRelPoseDataset
from longstream.losses.relative_pose import (
    RelativePoseLoss,
    compute_ate,
    compute_rpe,
    normalized_translation_l1,
)


POSE_SUMMARY_KEYS = [
    "loss",
    "trans_loss",
    "rot_loss",
    "focal_loss",
    "trans_l2",
    "rpe_trans_mean",
    "rpe_rot_deg_mean",
    "ate_rmse_align",
    "ate_rmse_noalign",
    "sim3_scale",
    "gt_motion_norm_mean",
    "pred_scale_mean",
    "raw_vs_scaled_trans_l2",
]


def _ensure_dir(path: str):
    if path:
        os.makedirs(path, exist_ok=True)


def _seq_list(text: str) -> List[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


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
    if not args.checkpoint or args.checkpoint.lower() == "none":
        raise ValueError("--checkpoint is required for checkpoint-zero-shot")
    model = LongStreamModel(_model_cfg(args)).to(device)
    # Part 3 only evaluates pose. Keeping point/depth heads disabled avoids
    # unnecessary memory use and prevents accidental interpretation as full loss.
    model.longstream.point_head = None
    model.longstream.depth_head = None
    model.longstream.camera_head = None
    model.eval()
    return model


def _tensor(batch: Dict, key: str, device: torch.device) -> torch.Tensor:
    return batch[key].to(device, non_blocking=True)


@torch.no_grad()
def _predict(model: Optional[LongStreamModel], batch: Dict, args, device: torch.device) -> Dict:
    target = _tensor(batch, "rel_pose_enc", device)
    if model is None:
        return {
            "rel_pose_enc": target.clone(),
            "raw_rel_pose_enc": target.clone(),
            "predicted_scale_factor": torch.ones(target.shape[0], device=device),
            "strategy": "dry-run",
        }

    images = _pad_to_multiple(_tensor(batch, "images", device), args.patch_size)
    is_keyframe = _tensor(batch, "is_keyframe", device)
    keyframe_indices = _tensor(batch, "keyframe_indices", device)
    outputs = model(
        images=images,
        mode="causal",
        rel_pose_inputs={
            "is_keyframe": is_keyframe,
            "keyframe_indices": keyframe_indices,
            "num_iterations": args.num_iterations,
            "return_pose_list": True,
        },
        is_keyframe=is_keyframe,
    )
    if "rel_pose_enc" not in outputs:
        raise RuntimeError("Model did not return rel_pose_enc")
    return outputs


def _masked_mean_tensor(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    while mask.ndim < values.ndim:
        mask = mask.unsqueeze(-1)
    weights = mask.to(dtype=values.dtype)
    return (values * weights).sum() / weights.sum().clamp_min(1.0)


def _loss_scalars(metrics: Dict[str, torch.Tensor]) -> Dict[str, float]:
    return {
        "loss": float(metrics["loss"].detach().cpu()),
        "trans_loss": float(metrics["trans_loss"].detach().cpu()),
        "rot_loss": float(metrics["rot_loss"].detach().cpu()),
        "focal_loss": float(metrics["focal_loss"].detach().cpu()),
        "trans_l2": float(metrics["trans_l2"].detach().cpu()),
        "rot_angle_rad": float(metrics["rot_angle_rad"].detach().cpu()),
        "num_valid": int(metrics["num_valid"].detach().cpu()),
    }


def _batch_metrics(outputs: Dict, batch: Dict, loss_fn: RelativePoseLoss, device: torch.device) -> Dict:
    pred = outputs["rel_pose_enc"]
    target = _tensor(batch, "rel_pose_enc", device)
    valid = _tensor(batch, "valid", device)
    keyframe_indices = _tensor(batch, "keyframe_indices", device)

    out = _loss_scalars(loss_fn(pred, target, valid=valid))
    rpe = compute_rpe(pred, target, valid=valid)
    rpe_valid = rpe["valid"]
    out["rpe_trans_mean"] = float(rpe["rpe_trans"][rpe_valid].mean().detach().cpu())
    out["rpe_rot_deg_mean"] = float(rpe["rpe_rot_deg"][rpe_valid].mean().detach().cpu())
    out["focal_error_mean"] = float(rpe["rpe_focal"][rpe_valid].mean().detach().cpu())

    ate_align = compute_ate(pred, target, keyframe_indices, valid=valid, align_scale=True)
    ate_noalign = compute_ate(pred, target, keyframe_indices, valid=valid, align_scale=False)
    out["ate_rmse_align"] = float(ate_align["ate_rmse"])
    out["ate_rmse_noalign"] = float(ate_noalign["ate_rmse"])
    out["sim3_scale"] = float(ate_align.get("sim3_scale", 1.0))

    target_t = target[..., :3]
    pred_t = pred[..., :3]
    out["gt_motion_norm_mean"] = float(
        _masked_mean_tensor(torch.linalg.norm(target_t, dim=-1), valid).detach().cpu()
    )
    out["pred_translation_norm_mean"] = float(
        _masked_mean_tensor(torch.linalg.norm(pred_t, dim=-1), valid).detach().cpu()
    )

    pred_scale = outputs.get("predicted_scale_factor")
    if pred_scale is None:
        out["pred_scale_mean"] = math.nan
        out["pred_scale_min"] = math.nan
        out["pred_scale_max"] = math.nan
    else:
        scale_cpu = pred_scale.detach().float().cpu()
        out["pred_scale_mean"] = float(scale_cpu.mean())
        out["pred_scale_min"] = float(scale_cpu.min())
        out["pred_scale_max"] = float(scale_cpu.max())

    raw_rel = outputs.get("raw_rel_pose_enc")
    if raw_rel is not None and raw_rel.shape == pred.shape:
        raw_t = raw_rel[..., :3]
        out["raw_translation_norm_mean"] = float(
            _masked_mean_tensor(torch.linalg.norm(raw_t, dim=-1), valid).detach().cpu()
        )
        out["raw_vs_scaled_trans_l2"] = float(
            _masked_mean_tensor(torch.linalg.norm(raw_t - pred_t, dim=-1), valid).detach().cpu()
        )
        raw_trans_loss = normalized_translation_l1(raw_t, target_t)
        out["raw_trans_loss"] = float(_masked_mean_tensor(raw_trans_loss, valid).detach().cpu())
    else:
        out["raw_translation_norm_mean"] = math.nan
        out["raw_vs_scaled_trans_l2"] = math.nan
        out["raw_trans_loss"] = math.nan

    target_f = target[..., 7:9]
    pred_f = pred[..., 7:9]
    out["target_fov_h_mean"] = float(_masked_mean_tensor(target_f[..., 0], valid).detach().cpu())
    out["target_fov_w_mean"] = float(_masked_mean_tensor(target_f[..., 1], valid).detach().cpu())
    out["pred_fov_h_mean"] = float(_masked_mean_tensor(pred_f[..., 0], valid).detach().cpu())
    out["pred_fov_w_mean"] = float(_masked_mean_tensor(pred_f[..., 1], valid).detach().cpu())
    return out


def _weighted_summary(per_clip: List[Dict]) -> Dict:
    if not per_clip:
        return {}
    total_valid = sum(int(item.get("num_valid", 0)) for item in per_clip)
    denom = float(max(total_valid, 1))
    out = {}
    keys = sorted({k for item in per_clip for k in item if isinstance(item.get(k), (int, float))})
    for key in keys:
        if key in {"clip_index", "num_valid"}:
            continue
        vals = []
        weighted = 0.0
        weight_sum = 0
        for item in per_clip:
            val = item.get(key)
            if val is None or (isinstance(val, float) and math.isnan(val)):
                continue
            w = int(item.get("num_valid", 0))
            weighted += float(val) * w
            weight_sum += w
            vals.append(float(val))
        if weight_sum > 0:
            out[key] = weighted / float(weight_sum)
        elif vals:
            out[key] = sum(vals) / len(vals)
    out["num_clips"] = len(per_clip)
    out["num_valid"] = total_valid
    return out


def _evaluate_sequence(model, args, seq: str, device: torch.device) -> Dict:
    dataset = KITTIRelPoseDataset(
        args.data_root,
        seq_list=[seq],
        camera=args.camera,
        keyframe_stride=args.keyframe_stride,
        clip_len=args.clip_len,
        clip_stride=args.clip_stride or args.clip_len,
        image_size=args.image_size,
        load_images=(model is not None),
    )
    if len(dataset) == 0:
        return {
            "sequence": seq,
            "camera": args.camera,
            "status": "skipped",
            "reason": "no clips with camera GT were found",
            "per_clip": [],
            "summary": {},
        }

    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers)
    loss_fn = RelativePoseLoss(
        translation_weight=args.translation_weight,
        rotation_weight=args.rotation_weight,
        focal_weight=args.focal_weight,
    )
    per_clip = []
    for clip_idx, batch in enumerate(loader):
        if args.max_clips is not None and clip_idx >= args.max_clips:
            break
        outputs = _predict(model, batch, args, device)
        metrics = _batch_metrics(outputs, batch, loss_fn, device)
        metrics["sequence"] = seq
        metrics["clip_index"] = clip_idx
        metrics["frame_start"] = batch["frame_names"][0][0]
        metrics["frame_end"] = batch["frame_names"][-1][0]
        per_clip.append(metrics)
        if args.log_every and clip_idx % args.log_every == 0:
            print(json.dumps({k: metrics[k] for k in ["sequence", "clip_index", "loss", "trans_l2"]}, ensure_ascii=False), flush=True)
    return {
        "sequence": seq,
        "camera": args.camera,
        "status": "ok",
        "dataset_len": len(dataset),
        "evaluated_clips": len(per_clip),
        "summary": _weighted_summary(per_clip),
        "per_clip": per_clip,
    }


def _global_summary(sequences: List[Dict]) -> Dict:
    clips = []
    for item in sequences:
        clips.extend(item.get("per_clip", []))
    return _weighted_summary(clips)


def _write_per_clip_csv(path: str, sequences: List[Dict]):
    rows = []
    for seq in sequences:
        rows.extend(seq.get("per_clip", []))
    if not rows:
        return
    _ensure_dir(os.path.dirname(os.path.abspath(path)))
    fieldnames = sorted({k for row in rows for k in row.keys()})
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_summary_csv(path: str, sequences: List[Dict], global_summary: Dict):
    _ensure_dir(os.path.dirname(os.path.abspath(path)))
    keys = sorted({k for item in sequences for k in item.get("summary", {}).keys()} | set(global_summary.keys()))
    fieldnames = ["sequence", "status", "evaluated_clips", *keys]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in sequences:
            row = {
                "sequence": item.get("sequence"),
                "status": item.get("status"),
                "evaluated_clips": item.get("evaluated_clips", 0),
            }
            row.update(item.get("summary", {}))
            writer.writerow(row)
        row = {"sequence": "GLOBAL", "status": "ok", "evaluated_clips": global_summary.get("num_clips", 0)}
        row.update(global_summary)
        writer.writerow(row)


def _write_plots(out_dir: str, sequences: List[Dict]):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = [item for item in sequences if item.get("status") == "ok"]
    if not ok:
        return {}
    labels = [item["sequence"] for item in ok]
    x = list(range(len(ok)))
    summary = [item["summary"] for item in ok]

    paths = {}
    fig, axes = plt.subplots(4, 1, figsize=(11, 11), sharex=True)
    plot_items = [
        ("loss", "L_pose total"),
        ("trans_l2", "translation L2"),
        ("rpe_rot_deg_mean", "rotation deg"),
        ("ate_rmse_align", "ATE align-scale"),
    ]
    for ax, (key, title) in zip(axes, plot_items):
        ax.bar(x, [s.get(key, 0.0) for s in summary], color="#4c78a8")
        ax.set_ylabel(title)
        ax.grid(True, axis="y", alpha=0.3)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(labels)
    fig.suptitle("KITTI Part3 L_pose summary by sequence")
    fig.tight_layout()
    path = os.path.join(out_dir, "part3_kitti_lpose_summary.png")
    fig.savefig(path, dpi=180)
    plt.close(fig)
    paths["summary_plot"] = path

    rows = []
    for item in ok:
        rows.extend(item.get("per_clip", []))
    if rows:
        fig, ax = plt.subplots(figsize=(8, 6))
        xs = [row.get("gt_motion_norm_mean", 0.0) for row in rows]
        ys = [row.get("trans_loss", 0.0) for row in rows]
        ax.scatter(xs, ys, s=10, alpha=0.35, color="#f58518")
        ax.set_xlabel("GT motion norm")
        ax.set_ylabel("normalized translation loss")
        ax.set_title("Motion norm vs normalized translation loss")
        ax.grid(True, alpha=0.3)
        path = os.path.join(out_dir, "part3_motion_norm_vs_trans_loss.png")
        fig.tight_layout()
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths["motion_plot"] = path

        fig, ax = plt.subplots(figsize=(8, 6))
        aligned = [row.get("ate_rmse_align", 0.0) for row in rows]
        noalign = [row.get("ate_rmse_noalign", 0.0) for row in rows]
        ax.scatter(aligned, noalign, s=10, alpha=0.35, color="#54a24b")
        ax.set_xlabel("ATE align_scale=True")
        ax.set_ylabel("ATE align_scale=False")
        ax.set_title("ATE scale alignment diagnostic")
        ax.grid(True, alpha=0.3)
        path = os.path.join(out_dir, "part3_ate_align_vs_noalign.png")
        fig.tight_layout()
        fig.savefig(path, dpi=180)
        plt.close(fig)
        paths["ate_alignment_plot"] = path
    return paths


def main():
    parser = argparse.ArgumentParser(
        description="Part3 KITTI LongStream keyframe-relative L_pose experiment."
    )
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--seq-list", default="00,01,02,03,04,05,06,07,08,09,10")
    parser.add_argument("--camera", default="00")
    parser.add_argument("--strategy", choices=["dry-run", "checkpoint-zero-shot"], default="dry-run")
    parser.add_argument("--checkpoint", default="none")
    parser.add_argument("--clip-len", type=int, default=8)
    parser.add_argument("--clip-stride", type=int, default=None)
    parser.add_argument("--keyframe-stride", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=112)
    parser.add_argument("--model-img-size", type=int, default=518)
    parser.add_argument("--patch-size", type=int, default=14)
    parser.add_argument("--rel-trunk-depth", type=int, default=4)
    parser.add_argument("--num-iterations", type=int, default=4)
    parser.add_argument("--disable-scale-token", action="store_true")
    parser.add_argument("--translation-weight", type=float, default=1.0)
    parser.add_argument("--rotation-weight", type=float, default=1.0)
    parser.add_argument("--focal-weight", type=float, default=0.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=0)
    parser.add_argument("--out-dir", default="outputs/part3_kitti_lpose/dryrun")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    device = torch.device(args.device)
    _ensure_dir(args.out_dir)

    model = _build_model(args, device)
    started = time.time()
    sequences = [_evaluate_sequence(model, args, seq, device) for seq in _seq_list(args.seq_list)]
    global_summary = _global_summary(sequences)

    result = {
        "part": "part3 KITTI Loss-pose main experiment",
        "strategy": args.strategy,
        "important_boundary": [
            "This experiment evaluates KITTI L_pose only.",
            "It does not compute paper L_depth, L_geom, or L_scale on KITTI.",
            "Focal/FoV uses official FoV absolute value convention, but focal_weight defaults to 0.",
            "checkpoint-zero-shot, if used, is not LongStream paper training reproduction.",
        ],
        "settings": vars(args),
        "global_summary": global_summary,
        "sequences": sequences,
        "elapsed_sec": time.time() - started,
    }

    summary_json = os.path.join(args.out_dir, "summary.json")
    per_clip_csv = os.path.join(args.out_dir, "per_clip_metrics.csv")
    summary_csv = os.path.join(args.out_dir, "sequence_summary.csv")
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    _write_per_clip_csv(per_clip_csv, sequences)
    _write_summary_csv(summary_csv, sequences, global_summary)
    plot_paths = _write_plots(args.out_dir, sequences)

    print(
        json.dumps(
            {
                "summary_json": summary_json,
                "per_clip_csv": per_clip_csv,
                "summary_csv": summary_csv,
                "plots": plot_paths,
                "global_summary": global_summary,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
