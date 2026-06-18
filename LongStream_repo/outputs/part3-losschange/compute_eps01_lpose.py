"""
Compare L_pose(trans+rot) under two translation denominators:
  eps = 1e-6  and  eps = 0.1

Outputs are saved next to this script:
  - kitti_lpose_eps_comparison.csv / .png
  - vkitti_lpose_eps_comparison.csv / .png
  - losschange_summary.json
  - vkitti_per_frame_errors.npz (cache; avoids repeated forward passes)

This is a diagnostic experiment. It changes only the clamp epsilon in
translation loss:
  trans_loss_i = sum(|pred_t_i - target_t_i|) / max(||target_t_i||, eps)
and reports:
  L_pose_trans_rot = mean(trans_loss_i) + rot_loss
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader


SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
WORKSPACE_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
REPO_ROOT = os.path.join(WORKSPACE_ROOT, "LongStream_repo")
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")

from longstream.core.model import LongStreamModel
from longstream.data.vkitti_dense_relpose import VKITTIDenseRelPoseDataset


EPS_OLD = 1e-6
EPS_NEW = 0.1


def _default_paths() -> Dict[str, str]:
    return {
        "kitti_npz": os.path.join(
            REPO_ROOT,
            "outputs",
            "part3_kitti_lpose",
            "checkpoint_00_10_full_clip20_stride10",
            "norm_analysis",
            "per_frame_errors.npz",
        ),
        "kitti_csv": os.path.join(
            REPO_ROOT,
            "outputs",
            "part3_kitti_lpose",
            "checkpoint_00_10_full_clip20_stride10",
            "per_clip_metrics.csv",
        ),
        "vkitti_csv": os.path.join(
            REPO_ROOT,
            "outputs",
            "part6_vkitti_full_loss",
            "checkpoint_full",
            "per_clip_metrics.csv",
        ),
        "vkitti_cache": os.path.join(SCRIPT_DIR, "vkitti_per_frame_errors.npz"),
        "vkitti_data": os.path.join(WORKSPACE_ROOT, "data", "vkitti_longstream"),
        "checkpoint": os.path.join(REPO_ROOT, "checkpoints", "50_longstream.pt"),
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


def _model_cfg(args) -> Dict:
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


def _pose_rot_loss(pred_q: torch.Tensor, target_q: torch.Tensor, valid: torch.Tensor) -> float:
    dot = (
        F.normalize(pred_q, dim=-1) * F.normalize(target_q, dim=-1)
    ).sum(dim=-1).abs().clamp(max=1.0)
    vals = (1.0 - dot) * valid
    return float(vals.sum() / valid.sum().clamp_min(1.0))


@torch.no_grad()
def collect_vkitti_per_frame(args) -> None:
    """Run VKITTI checkpoint forward once and cache per-frame translation data."""
    if os.path.exists(args.vkitti_cache) and not args.refresh_vkitti:
        print(f"[VKITTI] use cache: {args.vkitti_cache}")
        return

    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    print(f"[VKITTI] collecting per-frame errors on {device}")
    model = LongStreamModel(_model_cfg(args)).to(device)
    model.longstream.point_head = None
    model.longstream.depth_head = None
    model.longstream.camera_head = None
    model.eval()

    accum = defaultdict(list)
    total = 0
    seqs = [s.strip() for s in args.vkitti_seq_list.split(",") if s.strip()]
    dataset = VKITTIDenseRelPoseDataset(
        args.vkitti_data,
        seq_list=seqs,
        camera=args.camera,
        keyframe_stride=args.keyframe_stride,
        clip_len=args.clip_len,
        clip_stride=args.clip_stride,
        image_size=args.image_size,
        load_images=True,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    for clip_idx, batch in enumerate(loader):
        images = _pad_to_multiple(batch["images"].to(device), args.patch_size)
        is_kf = batch["is_keyframe"].to(device)
        kf_idx = batch["keyframe_indices"].to(device)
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
        pred = outputs["rel_pose_enc"][0]
        target = batch["rel_pose_enc"][0].to(device)
        valid = (~batch["is_keyframe"][0].bool()).to(device)

        pred_t = pred[..., :3]
        target_t = target[..., :3]
        l1_diff = torch.abs(pred_t - target_t).sum(dim=-1)
        tgt_norm = torch.linalg.norm(target_t, dim=-1)
        rot_loss = _pose_rot_loss(pred[..., 3:7], target[..., 3:7], valid.float())

        scene = str(batch["frame_names"][0][0])  # placeholder only for debugging
        # Recover scene name from dataset metadata to avoid DataLoader string collation quirks.
        scene = dataset._clip_meta[clip_idx]["scene"]

        s = valid.shape[0]
        accum["l1_diff"].append(l1_diff.cpu().numpy())
        accum["tgt_norm"].append(tgt_norm.cpu().numpy())
        accum["valid"].append(valid.cpu().numpy())
        accum["clip_id"].append(np.array([f"{scene}_{clip_idx:04d}"] * s))
        accum["seq"].append(np.array([scene] * s))
        accum["frame"].append(np.arange(s))
        accum["clip_rot_loss"].append(np.array([rot_loss] * s, dtype=np.float32))
        total += 1
        if total % 25 == 0:
            print(f"  processed {total}/{len(dataset)} clips")

    result = {k: np.concatenate(v, axis=0) for k, v in accum.items()}
    np.savez_compressed(args.vkitti_cache, **result)
    print(f"[VKITTI] saved cache: {args.vkitti_cache}")


def _summarize_from_npz(
    npz_path: str,
    rot_lookup: Dict[Tuple[str, int], float] = None,
    seq_label_cleaner=None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    data = np.load(npz_path, allow_pickle=True)
    l1_all = data["l1_diff"]
    tgt_all = data["tgt_norm"]
    valid_all = data["valid"].astype(bool)
    clip_ids = data["clip_id"].astype(str)
    seq_all = data["seq"].astype(str)
    rot_all = data["clip_rot_loss"] if "clip_rot_loss" in data.files else None

    clip_rows = []
    for cid in sorted(set(clip_ids)):
        idx = np.where(clip_ids == cid)[0]
        v = valid_all[idx]
        seq = str(seq_all[idx[0]])
        seq_clean = seq_label_cleaner(seq) if seq_label_cleaner else seq
        try:
            clip_index = int(cid.rsplit("_", 1)[-1])
        except ValueError:
            clip_index = len(clip_rows)

        if rot_all is not None:
            rot_loss = float(rot_all[idx][0])
        elif rot_lookup is not None:
            rot_loss = float(rot_lookup[(seq_clean, clip_index)])
        else:
            rot_loss = 0.0

        l1 = l1_all[idx][v]
        tgt = tgt_all[idx][v]
        row = {
            "sequence": seq_clean,
            "clip_id": cid,
            "clip_index": clip_index,
            "num_valid": int(v.sum()),
            "rot_loss": rot_loss,
            "gt_motion_norm_mean": float(np.mean(tgt)) if len(tgt) else np.nan,
        }
        for eps in (EPS_OLD, EPS_NEW):
            trans = float(np.mean(l1 / np.maximum(tgt, eps))) if len(tgt) else np.nan
            row[f"trans_loss_eps_{eps:g}"] = trans
            row[f"lpose_trans_rot_eps_{eps:g}"] = trans + rot_loss
        clip_rows.append(row)

    clip_df = pd.DataFrame(clip_rows)
    seq_df = (
        clip_df.groupby("sequence", as_index=False)
        .agg(
            n_clips=("clip_id", "count"),
            gt_motion_norm_mean=("gt_motion_norm_mean", "mean"),
            rot_loss=("rot_loss", "mean"),
            trans_loss_eps_1e_06=("trans_loss_eps_1e-06", "mean"),
            trans_loss_eps_0_1=("trans_loss_eps_0.1", "mean"),
            lpose_trans_rot_eps_1e_06=("lpose_trans_rot_eps_1e-06", "mean"),
            lpose_trans_rot_eps_0_1=("lpose_trans_rot_eps_0.1", "mean"),
        )
    )
    return clip_df, seq_df


def _kitti_rot_lookup(csv_path: str) -> Dict[Tuple[str, int], float]:
    df = pd.read_csv(csv_path)
    return {
        (f"{int(row.sequence):02d}", int(row.clip_index)): float(row.rot_loss)
        for row in df.itertuples(index=False)
    }


def _clean_kitti_seq(seq: str) -> str:
    return f"{int(seq):02d}" if str(seq).isdigit() else str(seq)


def _clean_vkitti_seq(seq: str) -> str:
    return str(seq).replace("/clone", "")


def _plot_two_panel(seq_df: pd.DataFrame, order: List[str], title: str, out_png: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = seq_df.set_index("sequence").loc[order].reset_index()
    values_old = df["lpose_trans_rot_eps_1e_06"].to_numpy()
    values_new = df["lpose_trans_rot_eps_0_1"].to_numpy()
    x = np.arange(len(df))

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    panels = [
        (axes[0], values_old, "eps = 1e-6 (current denominator clamp)", "#4C78A8"),
        (axes[1], values_new, "eps = 0.1 m (stability diagnostic)", "#F58518"),
    ]
    for ax, vals, subtitle, color in panels:
        bars = ax.bar(x, vals, color=color, alpha=0.9)
        ax.set_ylabel("mean L_pose\n(trans + rot)", fontsize=11)
        ax.set_title(subtitle, loc="left", fontweight="bold", fontsize=12)
        ax.grid(axis="y", alpha=0.3)
        ymax = max(float(np.nanmax(vals)) * 1.18, 1.0)
        ax.set_ylim(0, ymax)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + ymax * 0.015,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df["sequence"], fontsize=10)
    fig.suptitle(title, fontweight="bold", fontsize=15)
    fig.text(
        0.5,
        0.01,
        "Only translation epsilon is changed; rotation is unchanged; focal is excluded to isolate denominator effects.",
        ha="center",
        fontsize=9,
    )
    plt.tight_layout(rect=[0, 0.035, 1, 0.94])
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"[plot] {out_png}")


def main():
    paths = _default_paths()
    parser = argparse.ArgumentParser()
    parser.add_argument("--kitti-npz", default=paths["kitti_npz"])
    parser.add_argument("--kitti-csv", default=paths["kitti_csv"])
    parser.add_argument("--vkitti-csv", default=paths["vkitti_csv"])
    parser.add_argument("--vkitti-cache", default=paths["vkitti_cache"])
    parser.add_argument("--vkitti-data", default=paths["vkitti_data"])
    parser.add_argument("--checkpoint", default=paths["checkpoint"])
    parser.add_argument("--refresh-vkitti", action="store_true")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--camera", default="00")
    parser.add_argument("--vkitti-seq-list", default="Scene01/clone,Scene02/clone,Scene06/clone,Scene18/clone,Scene20/clone")
    parser.add_argument("--clip-len", type=int, default=20)
    parser.add_argument("--clip-stride", type=int, default=10)
    parser.add_argument("--keyframe-stride", type=int, default=10)
    parser.add_argument("--image-size", type=int, default=112)
    parser.add_argument("--model-img-size", type=int, default=518)
    parser.add_argument("--patch-size", type=int, default=14)
    parser.add_argument("--num-iterations", type=int, default=4)
    parser.add_argument("--rel-trunk-depth", type=int, default=4)
    args = parser.parse_args()

    os.makedirs(SCRIPT_DIR, exist_ok=True)

    kitti_clip, kitti_seq = _summarize_from_npz(
        args.kitti_npz,
        rot_lookup=_kitti_rot_lookup(args.kitti_csv),
        seq_label_cleaner=_clean_kitti_seq,
    )
    kitti_clip.to_csv(os.path.join(SCRIPT_DIR, "kitti_lpose_eps_clip_metrics.csv"), index=False, encoding="utf-8-sig")
    kitti_seq.to_csv(os.path.join(SCRIPT_DIR, "kitti_lpose_eps_sequence_summary.csv"), index=False, encoding="utf-8-sig")
    _plot_two_panel(
        kitti_seq,
        [f"{i:02d}" for i in range(11)],
        "KITTI: L_pose(trans+rot) comparison under translation epsilon",
        os.path.join(SCRIPT_DIR, "kitti_lpose_eps_comparison.png"),
    )

    collect_vkitti_per_frame(args)
    vkitti_clip, vkitti_seq = _summarize_from_npz(
        args.vkitti_cache,
        seq_label_cleaner=_clean_vkitti_seq,
    )
    vkitti_clip.to_csv(os.path.join(SCRIPT_DIR, "vkitti_lpose_eps_clip_metrics.csv"), index=False, encoding="utf-8-sig")
    vkitti_seq.to_csv(os.path.join(SCRIPT_DIR, "vkitti_lpose_eps_sequence_summary.csv"), index=False, encoding="utf-8-sig")
    _plot_two_panel(
        vkitti_seq,
        ["Scene01", "Scene02", "Scene06", "Scene18", "Scene20"],
        "VKITTI: L_pose(trans+rot) comparison under translation epsilon",
        os.path.join(SCRIPT_DIR, "vkitti_lpose_eps_comparison.png"),
    )

    summary = {
        "definition": "L_pose_trans_rot(eps) = mean(sum(abs(pred_t-target_t))/max(norm(target_t), eps)) + rot_loss",
        "eps_old": EPS_OLD,
        "eps_new": EPS_NEW,
        "focal_excluded": True,
        "kitti_sequence_summary": kitti_seq.to_dict(orient="records"),
        "vkitti_sequence_summary": vkitti_seq.to_dict(orient="records"),
    }
    with open(os.path.join(SCRIPT_DIR, "losschange_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print("[done] results saved to", SCRIPT_DIR)


if __name__ == "__main__":
    main()
