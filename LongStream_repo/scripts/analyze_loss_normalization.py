"""
Diagnostic experiments: trans_loss normalization strategies (KITTI Part 3 data).

Experiment A: ε sweep
  trans_loss = |pred_t - target_t| / max(||target_t||, ε)
  Sweep ε ∈ {1e-6 (current), 1e-4, 0.01, 0.05, 0.1, 0.5, 1.0}

Experiment B: pure L1 (no normalization)
  trans_loss = |pred_t_x - target_t_x| + |pred_t_y - target_t_y| + |pred_t_z - target_t_z|

Workflow:
  Phase 1 — Re-run model forward pass on all clips, save per-frame raw errors to .npz
  Phase 2 — Offline sweep ε values, compute per-clip metrics, generate comparison figures

Usage:
  python scripts/analyze_loss_normalization.py \
    --data-root E:/Study/LongStream/data/kitti_longstream_gray_multiseq_eval \
    --checkpoint checkpoints/50_longstream.pt \
    --out-dir outputs/part3_kitti_lpose/checkpoint_00_10_full_clip20_stride10/norm_analysis \
    --skip-forward  # if per_frame_errors.npz already exists
"""

import argparse, json, math, os, sys, time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from longstream.data.relpose import KITTIRelPoseDataset
from longstream.core.model import LongStreamModel

# ═══════════════════════════════════════════════════════════════
# Utilities
# ═══════════════════════════════════════════════════════════════

def _ensure_dir(path: str):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

def _seq_list(spec: str) -> List[str]:
    return [s.strip() for s in spec.split(",") if s.strip()]

def _tensor(batch: Dict, key: str, device: torch.device) -> torch.Tensor:
    return batch[key].to(device, non_blocking=True)

def _pad_to_multiple(images: torch.Tensor, multiple: int) -> torch.Tensor:
    h, w = images.shape[-2:]
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return images
    return F.pad(images, (0, pad_w, 0, pad_h))


def _model_cfg(args):
    return {
        "checkpoint": args.checkpoint,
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

# ═══════════════════════════════════════════════════════════════
# Phase 1: collect per-frame raw errors
# ═══════════════════════════════════════════════════════════════

@torch.no_grad()
def collect_per_frame_errors(args, device: torch.device) -> Dict[str, np.ndarray]:
    """Run model forward on all clips, save per-frame L1 diff, target norm, etc."""
    model = LongStreamModel(_model_cfg(args)).to(device)
    model.longstream.point_head = None
    model.longstream.depth_head = None
    model.longstream.camera_head = None
    model.eval()

    accum = defaultdict(list)   # will concatenate at end
    total_clips = 0

    for seq in _seq_list(args.seq_list):
        dataset = KITTIRelPoseDataset(
            args.data_root, seq_list=[seq], camera=args.camera,
            keyframe_stride=args.keyframe_stride,
            clip_len=args.clip_len,
            clip_stride=args.clip_stride or args.clip_len,
            image_size=args.image_size, load_images=True,
        )
        if len(dataset) == 0:
            print(f"  [{seq}] skipped: no clips")
            continue

        loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
        n_seq = 0

        for clip_idx, batch in enumerate(loader):
            if args.max_clips and total_clips >= args.max_clips:
                break

            images = _pad_to_multiple(_tensor(batch, "images", device), args.patch_size)
            is_kf = _tensor(batch, "is_keyframe", device)
            kf_idx = _tensor(batch, "keyframe_indices", device)

            outputs = model(
                images=images, mode="causal",
                rel_pose_inputs={
                    "is_keyframe": is_kf, "keyframe_indices": kf_idx,
                    "num_iterations": args.num_iterations, "return_pose_list": True,
                },
                is_keyframe=is_kf,
            )

            pred = outputs["rel_pose_enc"][0]                        # [S, 9]
            target = batch["rel_pose_enc"][0].to(device)             # [S, 9]
            valid = batch["valid"][0].bool().to(device)              # [S]

            pred_t = pred[..., :3]
            target_t = target[..., :3]

            # per-frame raw errors
            l1_diff = torch.abs(pred_t - target_t).sum(dim=-1)       # [S] sum over xyz
            tgt_norm = torch.linalg.norm(target_t, dim=-1)           # [S]
            l2_err = torch.linalg.norm(pred_t - target_t, dim=-1)    # [S]

            S = valid.shape[0]
            accum["l1_diff"].append(l1_diff.cpu().numpy())
            accum["tgt_norm"].append(tgt_norm.cpu().numpy())
            accum["l2_err"].append(l2_err.cpu().numpy())
            accum["valid"].append(valid.cpu().numpy())
            accum["clip_id"].append(np.array([f"{seq}_{clip_idx:04d}"] * S))
            accum["seq"].append(np.array([seq] * S))
            accum["frame"].append(np.arange(S))

            n_seq += 1
            total_clips += 1

        print(f"  [{seq}] {n_seq} clips processed")

    print(f"\nTotal: {total_clips} clips, {sum(len(a) for a in accum['l1_diff'])} frames")

    # concatenate all frames
    result = {k: np.concatenate(v, axis=0) for k, v in accum.items()}
    return result

# ═══════════════════════════════════════════════════════════════
# Phase 2: compute per-clip metrics for each normalization variant
# ═══════════════════════════════════════════════════════════════

def _clip_metrics(l1_diff: np.ndarray, tgt_norm: np.ndarray, valid: np.ndarray,
                  eps: Optional[float] = None, use_raw_l1: bool = False) -> Dict[str, float]:
    """Compute per-clip aggregated metrics from per-frame arrays."""
    v = valid.astype(bool)
    n = max(v.sum(), 1)

    if use_raw_l1:
        # Pure L1 — no normalization
        loss_vals = l1_diff[v]
    else:
        denom = np.maximum(tgt_norm[v], eps if eps is not None else 1e-6)
        loss_vals = l1_diff[v] / denom

    return {
        "trans_loss": float(np.mean(loss_vals)),
        "trans_loss_median": float(np.median(loss_vals)),
        "trans_loss_max": float(np.max(loss_vals)) if len(loss_vals) > 0 else float('nan'),
        "n_valid": int(n),
        "n_exploded": int(np.sum(loss_vals > 100)),
        "gt_motion_norm_mean": float(np.mean(tgt_norm[v])) if n > 0 else 0.0,
    }


def compute_all_variants(data: Dict[str, np.ndarray],
                         epsilons: List[float]) -> Tuple[Dict, Dict]:
    """Compute per-clip metrics for all ε values and pure L1."""
    valid_all = data["valid"]
    l1_all = data["l1_diff"]
    tgt_all = data["tgt_norm"]
    clip_ids_all = data["clip_id"]
    l2_all = data["l2_err"]

    unique_clips = sorted(set(clip_ids_all))
    print(f"Computing metrics for {len(unique_clips)} unique clips...")

    # Organize per-clip indices
    clip_indices = {}
    for i, cid in enumerate(clip_ids_all):
        clip_indices.setdefault(cid, []).append(i)

    # Variants to compute
    variants = {}

    # Current default: ε=1e-6
    variants["ε=1e-6 (current)"] = {"eps": 1e-6, "raw_l1": False}

    # ε sweep
    for eps in epsilons:
        variants[f"ε={eps}"] = {"eps": eps, "raw_l1": False}

    # Pure L1
    variants["L1 (no norm)"] = {"eps": None, "raw_l1": True}

    # Compute per-clip for each variant
    clip_results = {label: [] for label in variants}
    seq_results = {label: defaultdict(list) for label in variants}

    for cid in unique_clips:
        indices = clip_indices[cid]
        seq_name = data["seq"][indices[0]]
        v = valid_all[indices]
        l1 = l1_all[indices]
        tgt = tgt_all[indices]
        l2 = l2_all[indices]

        # Get trans_l2 for this clip (same for all variants — it's a physical metric)
        v_bool = v.astype(bool)
        clip_trans_l2 = float(np.mean(l2[v_bool])) if v_bool.sum() > 0 else 0.0
        clip_motion = float(np.mean(tgt[v_bool])) if v_bool.sum() > 0 else 0.0

        for label, cfg in variants.items():
            m = _clip_metrics(l1, tgt, v,
                              eps=cfg.get("eps"), use_raw_l1=cfg.get("raw_l1", False))
            m["clip_id"] = cid
            m["seq"] = seq_name
            m["trans_l2"] = clip_trans_l2
            m["gt_motion_norm_mean"] = clip_motion
            clip_results[label].append(m)
            seq_results[label][seq_name].append(m)

    # Per-sequence summaries
    seq_summaries = {}
    for label in variants:
        seq_summaries[label] = {}
        for seq, clips in seq_results[label].items():
            vals = [c["trans_loss"] for c in clips]
            seq_summaries[label][seq] = {
                "mean": float(np.mean(vals)),
                "median": float(np.median(vals)),
                "std": float(np.std(vals)),
                "max": float(np.max(vals)),
                "n_exploded": int(sum(c["n_exploded"] for c in clips)),
                "n_clips": len(clips),
            }

    # Global summaries
    global_summaries = {}
    for label in variants:
        all_loss = [c["trans_loss"] for c in clip_results[label]]
        all_l2 = [c["trans_l2"] for c in clip_results[label]]
        all_motion = [c["gt_motion_norm_mean"] for c in clip_results[label]]
        global_summaries[label] = {
            "mean": float(np.mean(all_loss)),
            "median": float(np.median(all_loss)),
            "std": float(np.std(all_loss)),
            "max": float(np.max(all_loss)),
            "n_clips": len(all_loss),
            "n_exploded_total": int(sum(c["n_exploded"] for c in clip_results[label])),
            "corr_with_trans_l2": float(np.corrcoef(all_loss, all_l2)[0, 1]) if len(all_loss) > 1 else 0,
            "corr_with_motion": float(np.corrcoef(all_loss, all_motion)[0, 1]) if len(all_loss) > 1 else 0,
        }

    return clip_results, seq_summaries, global_summaries, variants

# ═══════════════════════════════════════════════════════════════
# Phase 3: generate figures
# ═══════════════════════════════════════════════════════════════

def generate_figures(clip_results: Dict, seq_summaries: Dict, global_summaries: Dict,
                     variants: Dict, out_dir: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    variant_labels = list(variants.keys())
    colors = plt.cm.tab10(np.linspace(0, 1, len(variant_labels)))

    # ── Figure 1: Loss distribution comparison ──
    fig, axes = plt.subplots(2, (len(variant_labels) + 1) // 2, figsize=(14, 8))
    axes = axes.flatten()
    for idx, label in enumerate(variant_labels):
        ax = axes[idx]
        losses = [c["trans_loss"] for c in clip_results[label]]
        # clip extreme values for visualization
        clipped = np.clip(losses, 0, np.percentile(losses, 99))
        ax.hist(clipped, bins=60, color=colors[idx], alpha=0.75, edgecolor="white")
        ax.axvline(np.median(losses), color="red", linestyle="--", linewidth=1.5,
                   label=f'median={np.median(losses):.2f}')
        ax.set_title(f"{label}\nmean={np.mean(losses):.3f}, >100: {global_summaries[label]['n_exploded_total']}")
        ax.set_xlabel("trans_loss")
        ax.legend(fontsize=7)
    # hide extra subplots
    for idx in range(len(variant_labels), len(axes)):
        axes[idx].set_visible(False)
    fig.suptitle("Experiment A+B: trans_loss distribution by normalization strategy", fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig1_loss_distributions.png"), dpi=150)
    plt.close(fig)
    print("  → fig1_loss_distributions.png")

    # ── Figure 2: Loss vs trans_l2 scatter (first 4 variants) ──
    fig, axes = plt.subplots(2, 4, figsize=(18, 9))
    axes = axes.flatten()
    for idx, label in enumerate(variant_labels[:8]):
        ax = axes[idx]
        xs = [c["trans_l2"] for c in clip_results[label]]
        ys = [c["trans_loss"] for c in clip_results[label]]
        corr = global_summaries[label]["corr_with_trans_l2"]
        ax.scatter(xs, np.clip(ys, 0, np.percentile(ys, 99.5)), s=3, alpha=0.4, color=colors[idx])
        ax.set_xlabel("trans_l2 (m)")
        ax.set_ylabel("trans_loss")
        ax.set_title(f"{label}\ncorr={corr:.3f}")
        ax.grid(True, alpha=0.3)
    for idx in range(len(variant_labels), len(axes)):
        axes[idx].set_visible(False)
    fig.suptitle("Experiment A+B: trans_loss vs trans_l2 by normalization strategy", fontweight="bold")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_loss_vs_trans_l2.png"), dpi=150)
    plt.close(fig)
    print("  → fig2_loss_vs_trans_l2.png")

    # ── Figure 3: Motion-stratified (5-bin) bar chart ──
    fig, ax = plt.subplots(figsize=(14, 6))
    bin_edges = [0, 1, 3, 6, 10, 100]
    bin_labels = ["[0,1)", "[1,3)", "[3,6)", "[6,10)", "[10,100)"]
    x = np.arange(len(bin_labels))
    width = 0.8 / len(variant_labels)

    for idx, label in enumerate(variant_labels):
        bin_means = []
        for i in range(len(bin_edges) - 1):
            lo, hi = bin_edges[i], bin_edges[i + 1]
            vals = [c["trans_loss"] for c in clip_results[label]
                    if lo <= c["gt_motion_norm_mean"] < hi]
            bin_means.append(np.mean(vals) if vals else 0)
        bars = ax.bar(x + idx * width, bin_means, width, label=label, color=colors[idx], alpha=0.8)
        # annotate n_clips
        for i in range(len(bin_edges) - 1):
            lo, hi = bin_edges[i], bin_edges[i + 1]
            n = sum(1 for c in clip_results[label] if lo <= c["gt_motion_norm_mean"] < hi)
            if idx == 0:
                ax.text(x[i] - 0.15, max(bin_means) * 1.05, f'n={n}', fontsize=7, ha='center')

    ax.set_xticks(x + width * (len(variant_labels) - 1) / 2)
    ax.set_xticklabels(bin_labels)
    ax.set_xlabel("GT motion norm (m)")
    ax.set_ylabel("Mean trans_loss")
    ax.set_title("Experiment A+B: Motion-stratified trans_loss")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_motion_stratified.png"), dpi=150)
    plt.close(fig)
    print("  → fig3_motion_stratified.png")

    # ── Figure 4: corr(loss, trans_l2) vs ε ──
    eps_variants = {k: v for k, v in global_summaries.items() if k.startswith("ε=")}
    eps_vals = []
    cors = []
    for label in sorted(eps_variants.keys(), key=lambda x: float(x.split("=")[1].split()[0])):
        eps_vals.append(float(label.split("=")[1].split()[0]))
        cors.append(eps_variants[label]["corr_with_trans_l2"])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogx(eps_vals, cors, "o-", color="#4c78a8", markersize=8, linewidth=2)
    # Add L1 baseline
    l1_corr = global_summaries["L1 (no norm)"]["corr_with_trans_l2"]
    ax.axhline(y=l1_corr, color="red", linestyle="--", alpha=0.7,
               label=f'L1 (no norm) corr={l1_corr:.3f}')
    ax.set_xlabel("ε (clamp threshold)")
    ax.set_ylabel("corr(trans_loss, trans_l2)")
    ax.set_title("Experiment A: correlation with physical error vs ε")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig4_corr_vs_eps.png"), dpi=150)
    plt.close(fig)
    print("  → fig4_corr_vs_eps.png")

    # ── Figure 5: n_exploded > 100 vs ε ──
    n_exploded = []
    for label in sorted(eps_variants.keys(), key=lambda x: float(x.split("=")[1].split()[0])):
        n_exploded.append(eps_variants[label]["n_exploded_total"])

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.semilogx(eps_vals, n_exploded, "o-", color="#e45756", markersize=8, linewidth=2)
    ax.set_xlabel("ε (clamp threshold)")
    ax.set_ylabel("Number of clips with trans_loss > 100")
    ax.set_title("Experiment A: explosion suppression vs ε")
    ax.grid(True, alpha=0.3)
    for ex, ne in zip(eps_vals, n_exploded):
        ax.annotate(str(ne), (ex, ne), textcoords="offset points", xytext=(0, 10), fontsize=9)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig5_exploded_vs_eps.png"), dpi=150)
    plt.close(fig)
    print("  → fig5_exploded_vs_eps.png")

    # ── Figure 6: Per-sequence comparison (selected variants) ──
    selected = ["ε=1e-6 (current)", "ε=0.1", "L1 (no norm)"]
    seqs = sorted(seq_summaries[selected[0]].keys())
    fig, ax = plt.subplots(figsize=(14, 5))
    x = np.arange(len(seqs))
    width = 0.25
    for idx, label in enumerate(selected):
        means = [seq_summaries[label][s]["mean"] for s in seqs]
        ax.bar(x + idx * width, means, width, label=label, color=colors[variant_labels.index(label)], alpha=0.8)
    ax.set_xticks(x + width)
    ax.set_xticklabels(seqs)
    ax.set_xlabel("Sequence")
    ax.set_ylabel("Mean trans_loss")
    ax.set_title("Per-sequence trans_loss: current vs ε=0.1 vs pure L1")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig6_per_sequence.png"), dpi=150)
    plt.close(fig)
    print("  → fig6_per_sequence.png")

# ═══════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="trans_loss normalization diagnostic")
    parser.add_argument("--data-root", default="E:/Study/LongStream/data/kitti_longstream_gray_multiseq_eval")
    parser.add_argument("--seq-list", default="00,01,02,03,04,05,06,07,08,09,10")
    parser.add_argument("--camera", default="00")
    parser.add_argument("--checkpoint", default="checkpoints/50_longstream.pt")
    parser.add_argument("--clip-len", type=int, default=20)
    parser.add_argument("--clip-stride", type=int, default=10)
    parser.add_argument("--keyframe-stride", type=int, default=10)
    parser.add_argument("--image-size", type=int, default=112)
    parser.add_argument("--model-img-size", type=int, default=518)
    parser.add_argument("--patch-size", type=int, default=14)
    parser.add_argument("--rel-trunk-depth", type=int, default=4)
    parser.add_argument("--num-iterations", type=int, default=4)
    parser.add_argument("--disable-scale-token", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--out-dir", default="outputs/part3_kitti_lpose/checkpoint_00_10_full_clip20_stride10/norm_analysis")
    parser.add_argument("--skip-forward", action="store_true",
                        help="Skip forward pass, use existing per_frame_errors.npz")
    args = parser.parse_args()

    device = torch.device(args.device)
    _ensure_dir(os.path.join(args.out_dir, "dummy"))
    print(f"Device: {device}")
    print(f"Output: {args.out_dir}")

    npz_path = os.path.join(args.out_dir, "per_frame_errors.npz")

    # ═══ Phase 1: collect per-frame errors ═══
    if args.skip_forward and os.path.exists(npz_path):
        print("\n[Phase 1] SKIPPED — loading cached per_frame_errors.npz")
        data = dict(np.load(npz_path, allow_pickle=True))
    else:
        print("\n[Phase 1] Running model forward pass on all clips...")
        t0 = time.time()
        data = collect_per_frame_errors(args, device)
        elapsed = time.time() - t0
        print(f"  Phase 1 completed in {elapsed:.0f}s ({elapsed/60:.1f} min)")
        # Save intermediate
        np.savez_compressed(npz_path, **data)
        print(f"  Saved per-frame data to {npz_path}")

    # ═══ Phase 2: sweep ε ═══
    print("\n[Phase 2] Computing metrics for all variants...")
    epsilons = [1e-4, 0.01, 0.05, 0.1, 0.5, 1.0]
    clip_results, seq_summaries, global_summaries, variants = compute_all_variants(data, epsilons)

    # ═══ Phase 3: figures ═══
    print("\n[Phase 3] Generating figures...")
    generate_figures(clip_results, seq_summaries, global_summaries, variants, args.out_dir)

    # ═══ Summary table ═══
    print("\n" + "=" * 90)
    print("SUMMARY TABLE")
    print("=" * 90)
    print(f"{'Variant':<25} {'mean':>8} {'median':>8} {'max':>10} {'exploded':>9} {'corr(L2)':>9} {'corr(mot)':>9}")
    print("-" * 90)
    for label in variants:
        g = global_summaries[label]
        print(f"{label:<25} {g['mean']:>8.3f} {g['median']:>8.3f} {g['max']:>10.2f} "
              f"{g['n_exploded_total']:>9d} {g['corr_with_trans_l2']:>9.4f} {g['corr_with_motion']:>9.4f}")

    # Save JSON summary
    summary = {
        "note": "trans_loss normalization diagnostic (Experiment A: ε sweep, Experiment B: pure L1)",
        "global_summaries": global_summaries,
        "seq_summaries": {k: dict(v) for k, v in seq_summaries.items()},
    }
    json_path = os.path.join(args.out_dir, "norm_analysis_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nSaved summary to {json_path}")
    print("Done.")


if __name__ == "__main__":
    main()
