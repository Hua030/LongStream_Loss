"""
Part 3 完整离线分析：KITTI L_pose 全量 checkpoint zero-shot (clip_len=20, keyframe_stride=10)

覆盖：
  1. Per-sequence 深度展开（seq07/01/05 异常解释）
  2. Motion norm 分层分析
  3. Scale 分布直方图 + pred_scale vs sim3_scale per-seq
  4. Focal weight ablation（纯数学重算）
  5. 与论文 Table 7 的对比框架

输入：outputs/part3_kitti_lpose/checkpoint_00_10_full_clip20_stride10/per_clip_metrics.csv
输出：outputs/part3_kitti_lpose/checkpoint_00_10_full_clip20_stride10/analysis/
"""
import csv
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ── Config ──────────────────────────────────────────────
IN_DIR = os.path.join(
    os.path.dirname(__file__), "..",
    "outputs", "part3_kitti_lpose", "checkpoint_00_10_full_clip20_stride10"
)
OUT_DIR = os.path.join(IN_DIR, "analysis")
os.makedirs(OUT_DIR, exist_ok=True)

CSV_PATH = os.path.join(IN_DIR, "per_clip_metrics.csv")
SUMMARY_JSON = os.path.join(IN_DIR, "summary.json")

# ── Load data ───────────────────────────────────────────
rows = []
with open(CSV_PATH, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    for r in reader:
        # convert numeric fields
        for k in list(r.keys()):
            if k in ("sequence", "frame_start", "frame_end"):
                continue
            try:
                r[k] = float(r[k])
            except (ValueError, TypeError):
                pass
        rows.append(r)

print(f"Loaded {len(rows)} clips")

# group by sequence
by_seq = defaultdict(list)
for r in rows:
    by_seq[r["sequence"]].append(r)

seqs_sorted = sorted(by_seq.keys())
SEQ_COLORS = {
    "00": "#1f77b4", "01": "#ff7f0e", "02": "#2ca02c", "03": "#d62728",
    "04": "#9467bd", "05": "#8c564b", "06": "#e377c2", "07": "#bcbd22",
    "08": "#17becf", "09": "#aec7e8", "10": "#ffbb78",
}


# ══════════════════════════════════════════════════════════
# 1. Per-sequence 深度展开
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("1. PER-SEQUENCE DEEP ANALYSIS")
print("=" * 70)

# 1a: Per-sequence summary table
header = f"{'seq':>4s}  {'n':>4s}  {'loss':>7s}  {'trans_l2':>8s}  {'rot_deg':>7s}  {'ATE_al':>7s}  {'ATE_no':>7s}  {'sim3':>7s}  {'pred_s':>7s}  {'motion':>7s}  {'focal':>7s}"
print(header)
print("-" * len(header))
for seq in seqs_sorted:
    items = by_seq[seq]
    n = len(items)
    m = {k: np.mean([it[k] for it in items]) for k in
         ["loss", "trans_l2", "rpe_rot_deg_mean", "ate_rmse_align",
          "ate_rmse_noalign", "sim3_scale", "pred_scale_mean",
          "gt_motion_norm_mean", "focal_loss"]}
    print(f"{seq:>4s}  {n:>4d}  {m['loss']:7.3f}  {m['trans_l2']:8.3f}  "
          f"{m['rpe_rot_deg_mean']:7.3f}  {m['ate_rmse_align']:7.3f}  "
          f"{m['ate_rmse_noalign']:7.3f}  {m['sim3_scale']:7.3f}  "
          f"{m['pred_scale_mean']:7.3f}  {m['gt_motion_norm_mean']:7.3f}  "
          f"{m['focal_loss']:7.3f}")

# 1b: Anomaly detection — seq07 high loss, low ATE
seq07 = by_seq["07"]
seq07_sorted = sorted(seq07, key=lambda x: x["loss"], reverse=True)
print(f"\n── seq07: HIGHEST loss ({np.mean([r['loss'] for r in seq07]):.2f}), "
      f"LOWEST sim3_scale ({np.mean([r['sim3_scale'] for r in seq07]):.2f}) ──")
print(f"   gt_motion_norm mean = {np.mean([r['gt_motion_norm_mean'] for r in seq07]):.3f} m "
      f"(global = {np.mean([r['gt_motion_norm_mean'] for r in rows]):.3f} m)")
print(f"   Top-5 high-loss clips:")
for r in seq07_sorted[:5]:
    print(f"     clip {int(r['clip_index']):>3d}: loss={r['loss']:.3f}, "
          f"trans_l2={r['trans_l2']:.3f}m, motion={r['gt_motion_norm_mean']:.3f}m, "
          f"ATE_al={r['ate_rmse_align']:.3f}m, sim3={r['sim3_scale']:.3f}")

# Motion norm distribution for seq07 vs global
seq07_motion = [r["gt_motion_norm_mean"] for r in seq07]
global_motion = [r["gt_motion_norm_mean"] for r in rows]
print(f"   seq07 motion norm: min={min(seq07_motion):.3f}, "
      f"median={np.median(seq07_motion):.3f}, max={max(seq07_motion):.3f}")
print(f"   global motion norm: min={min(global_motion):.3f}, "
      f"median={np.median(global_motion):.3f}, max={max(global_motion):.3f}")

# 1c: seq01 extreme sim3_scale
seq01 = by_seq["01"]
print(f"\n── seq01: EXTREME sim3_scale ({np.mean([r['sim3_scale'] for r in seq01]):.1f}) ──")
seq01_by_sim3 = sorted(seq01, key=lambda x: x["sim3_scale"], reverse=True)
print(f"   ATE_noalign - ATE_align gap = "
      f"{np.mean([r['ate_rmse_noalign']-r['ate_rmse_align'] for r in seq01]):.3f}m")
print(f"   Top-5 by sim3_scale:")
for r in seq01_by_sim3[:5]:
    print(f"     clip {int(r['clip_index']):>3d}: sim3={r['sim3_scale']:.1f}, "
          f"loss={r['loss']:.3f}, trans_l2={r['trans_l2']:.2f}m, "
          f"ATE_al={r['ate_rmse_align']:.2f}m, ATE_no={r['ate_rmse_noalign']:.2f}m, "
          f"motion={r['gt_motion_norm_mean']:.2f}m")

# 1d: seq05 second-highest loss
seq05 = by_seq["05"]
print(f"\n── seq05: second-highest loss ({np.mean([r['loss'] for r in seq05]):.2f}) ──")
seq05_sorted = sorted(seq05, key=lambda x: x["loss"], reverse=True)
high_loss_05 = [r for r in seq05 if r["loss"] > 5]
print(f"   clips with loss > 5: {len(high_loss_05)}/{len(seq05)} "
      f"({100*len(high_loss_05)/len(seq05):.1f}%)")
print(f"   mean gt_motion_norm for high-loss clips: "
      f"{np.mean([r['gt_motion_norm_mean'] for r in high_loss_05]):.3f}m")
print(f"   mean gt_motion_norm for normal clips: "
      f"{np.mean([r['gt_motion_norm_mean'] for r in seq05 if r['loss'] <= 5]):.3f}m")

# 1e: seq08 — minimal scale gap (reference)
seq08 = by_seq["08"]
print(f"\n── seq08: reference (minimal scale gap) ──")
print(f"   ATE gap = {np.mean([r['ate_rmse_noalign']-r['ate_rmse_align'] for r in seq08]):.3f}m")
print(f"   sim3_scale mean = {np.mean([r['sim3_scale'] for r in seq08]):.3f}")


# ══════════════════════════════════════════════════════════
# 2. Motion norm 分层分析
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("2. MOTION NORM STRATIFIED ANALYSIS")
print("=" * 70)

BINS = [(0, 1.0), (1.0, 3.0), (3.0, 6.0), (6.0, 10.0), (10.0, 100.0)]
for lo, hi in BINS:
    in_bin = [r for r in rows if lo <= r["gt_motion_norm_mean"] < hi]
    if not in_bin:
        continue
    n = len(in_bin)
    pct = 100 * n / len(rows)
    m_loss = np.mean([r["loss"] for r in in_bin])
    m_tl2 = np.mean([r["trans_l2"] for r in in_bin])
    m_ate = np.mean([r["ate_rmse_align"] for r in in_bin])
    m_rot = np.mean([r["rpe_rot_deg_mean"] for r in in_bin])
    print(f"  motion [{lo:>5.1f}, {hi:>5.1f}) m: {n:>4d} clips ({pct:5.1f}%) | "
          f"loss={m_loss:.3f} | trans_l2={m_tl2:.2f}m | "
          f"ATE={m_ate:.2f}m | rot={m_rot:.2f}°")

# correlation
motion_all = np.array([r["gt_motion_norm_mean"] for r in rows])
loss_all = np.array([r["loss"] for r in rows])
tl2_all = np.array([r["trans_l2"] for r in rows])
corr_motion_loss = np.corrcoef(motion_all, loss_all)[0, 1]
corr_motion_tl2 = np.corrcoef(motion_all, tl2_all)[0, 1]
print(f"\n  corr(motion, loss)    = {corr_motion_loss:.4f}")
print(f"  corr(motion, trans_l2) = {corr_motion_tl2:.4f}")


# ══════════════════════════════════════════════════════════
# 3. Scale 分析
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("3. SCALE ANALYSIS")
print("=" * 70)

# 3a: pred_scale distribution by sequence
print("\n── pred_scale_mean distribution by sequence ──")
for seq in seqs_sorted:
    vals = [r["pred_scale_mean"] for r in by_seq[seq]]
    print(f"  {seq}: mean={np.mean(vals):.3f}, std={np.std(vals):.4f}, "
          f"min={np.min(vals):.3f}, max={np.max(vals):.3f}")

# 3b: sim3_scale distribution by sequence
print("\n── sim3_scale distribution by sequence ──")
for seq in seqs_sorted:
    vals = [r["sim3_scale"] for r in by_seq[seq]]
    print(f"  {seq}: mean={np.mean(vals):.3f}, median={np.median(vals):.3f}, "
          f"std={np.std(vals):.2f}, min={np.min(vals):.3f}, max={np.max(vals):.3f}")

# 3c: pred_scale vs sim3_scale correlation per-sequence
print("\n── pred_scale vs sim3_scale correlation ──")
for seq in seqs_sorted:
    pv = [r["pred_scale_mean"] for r in by_seq[seq]]
    sv = [r["sim3_scale"] for r in by_seq[seq]]
    if len(pv) > 2:
        c = np.corrcoef(pv, sv)[0, 1]
        print(f"  {seq}: corr = {c:.4f}  (n={len(pv)})")

# 3d: ATE gap analysis
print("\n── ATE gap (noalign - align) by sequence ──")
for seq in seqs_sorted:
    gaps = [r["ate_rmse_noalign"] - r["ate_rmse_align"] for r in by_seq[seq]]
    al = [r["ate_rmse_align"] for r in by_seq[seq]]
    print(f"  {seq}: mean gap={np.mean(gaps):.3f}m, median gap={np.median(gaps):.3f}m, "
          f"mean ATE_al={np.mean(al):.3f}m, "
          f"gap/ATE_al={np.mean(gaps)/np.mean(al)*100:.1f}%")


# ══════════════════════════════════════════════════════════
# 4. Focal weight ablation
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("4. FOCAL WEIGHT ABLATION")
print("=" * 70)

for fw in [0.0, 0.1, 1.0]:
    totals = []
    for r in rows:
        total = r["trans_loss"] + r["rot_loss"] + fw * r["focal_loss"]
        totals.append(total)
    print(f"  focal_weight={fw:.1f}: total_loss mean={np.mean(totals):.4f}, "
          f"median={np.median(totals):.4f}, max={np.max(totals):.4f}")

# contribution breakdown
avg_t = np.mean([r["trans_loss"] for r in rows])
avg_r = np.mean([r["rot_loss"] for r in rows])
avg_f = np.mean([r["focal_loss"] for r in rows])
total_w0 = avg_t + avg_r
print(f"\n  Loss composition (mean):")
print(f"    trans_loss = {avg_t:.4f}  ({100*avg_t/total_w0:.1f}% of total at fw=0)")
print(f"    rot_loss   = {avg_r:.6f}  ({100*avg_r/total_w0:.2f}% of total at fw=0)")
print(f"    focal_loss = {avg_f:.4f}  (would be {100*avg_f/(total_w0+avg_f):.1f}% at fw=1.0)")


# ══════════════════════════════════════════════════════════
# 5. 与论文 Table 7 的对比框架
# ══════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("5. COMPARISON WITH PAPER TABLE 7 (Keyframe Interval N)")
print("=" * 70)

print("""
  Paper Table 7 (trained models on KITTI):
    N=1:   ATE=4.047, RPE=0.565
    N=3:   ATE=0.148, RPE=0.088
    N=8:   ATE=0.119, RPE=0.128
    N=10:  ATE=0.115, RPE=0.126   ← BEST
    N=15:  ATE=1.398, RPE=0.412
    Trend:  U-shaped (improves N=1→10, degrades at N=15)

  Ours (zero-shot checkpoint, clip_len=20, N=10):
    ATE_align = 3.88m
    RPE trans = 4.13m
    RPE rot   = 4.11°

  Key differences:
    1. Paper uses TRAINED models (trained with specific N).
       We use ZERO-SHOT checkpoint → not comparable in absolute numbers.
    2. Paper ATE is FULL-SEQUENCE (e.g., seq00 4541 frames).
       Our ATE is per-clip LOCAL (20 frames) → metric scale differs.
    3. Paper N=10 is the OPTIMAL point (U-shaped curve).
       We only have one N=10 data point → cannot confirm optimum.
    4. sim3_scale=3.02 means significant scale mismatch in zero-shot,
       while paper's trained model should have scale≈1.

  What we CAN say:
    - Our N=10 uses the same keyframe interval definition as paper N=10 ✓
    - Our ATE trend with N can be compared by running stride ablation (1,5,10,20)
      with this same script + clip_len=20
    - The DIRECTION of gap (zero-shot vs trained, local vs full ATE) is
      itself a valuable finding — it quantifies how much performance is
      left on the table without KITTI-specific training.
""")

# ══════════════════════════════════════════════════════════
# FIGURES
# ══════════════════════════════════════════════════════════
print("\nGenerating figures...")

# ── Figure A: Per-sequence overview (6 panels) ──
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()
metrics_6 = [
    ("loss", "Normalized Translation Loss", "red"),
    ("trans_l2", "Translation L2 (m)", "blue"),
    ("rpe_rot_deg_mean", "Rotation Error (°)", "green"),
    ("ate_rmse_align", "ATE align_scale=True (m)", "orange"),
    ("sim3_scale", "Sim(3) Scale Factor", "purple"),
    ("gt_motion_norm_mean", "GT Motion Norm (m)", "brown"),
]
for ax, (key, title, color) in zip(axes, metrics_6):
    means = [np.mean([r[key] for r in by_seq[s]]) for s in seqs_sorted]
    stds = [np.std([r[key] for r in by_seq[s]]) for s in seqs_sorted]
    ax.bar(seqs_sorted, means, yerr=stds, color=color, alpha=0.7, capsize=4)
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Sequence")
    if key == "sim3_scale" and max(means) > 15:
        ax.set_yscale("log")
        ax.axhline(y=1.0, color="black", linestyle="--", alpha=0.5, label="identity")
        ax.legend(fontsize=8)

fig.suptitle("KITTI L_pose: Per-Sequence Metrics (clip_len=20, keyframe_stride=10, 2308 clips)",
             fontweight="bold", fontsize=13)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "analysis_per_sequence_overview.png"), dpi=150)
plt.close()
print("  → analysis_per_sequence_overview.png")

# ── Figure B: Motion norm vs trans_loss scatter ──
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
# Left: all data
ax = axes[0]
for seq in seqs_sorted:
    mx = [r["gt_motion_norm_mean"] for r in by_seq[seq]]
    my = [r["loss"] for r in by_seq[seq]]
    ax.scatter(mx, my, s=3, alpha=0.5, c=SEQ_COLORS.get(seq, "gray"), label=seq)
ax.set_xlabel("GT Motion Norm (m)")
ax.set_ylabel("Normalized Translation Loss")
ax.set_title(f"Loss vs Motion Norm (corr={corr_motion_loss:.3f})")
ax.axhline(y=5, color="red", linestyle="--", alpha=0.3, label="loss=5")
ax.legend(fontsize=6, ncol=2, markerscale=2)

# Right: motion norm vs trans_l2
ax = axes[1]
for seq in seqs_sorted:
    mx = [r["gt_motion_norm_mean"] for r in by_seq[seq]]
    my = [r["trans_l2"] for r in by_seq[seq]]
    ax.scatter(mx, my, s=3, alpha=0.5, c=SEQ_COLORS.get(seq, "gray"), label=seq)
ax.set_xlabel("GT Motion Norm (m)")
ax.set_ylabel("Translation L2 Error (m)")
ax.set_title(f"Physical Error vs Motion Norm (corr={corr_motion_tl2:.3f})")
ax.legend(fontsize=6, ncol=2, markerscale=2)

plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "analysis_motion_norm.png"), dpi=150)
plt.close()
print("  → analysis_motion_norm.png")

# ── Figure C: ATE align vs noalign ──
fig, ax = plt.subplots(figsize=(8, 7))
for seq in seqs_sorted:
    ax_vals = [r["ate_rmse_align"] for r in by_seq[seq]]
    no_vals = [r["ate_rmse_noalign"] for r in by_seq[seq]]
    ax.scatter(ax_vals, no_vals, s=8, alpha=0.5, c=SEQ_COLORS.get(seq, "gray"), label=seq)
lims = [0, max(max([r["ate_rmse_noalign"] for r in rows]), max([r["ate_rmse_align"] for r in rows])) * 1.05]
ax.plot(lims, lims, "k--", alpha=0.3, label="y=x (no scale gap)")
ax.set_xlim(lims)
ax.set_ylim(lims)
ax.set_xlabel("ATE align_scale=True (m)")
ax.set_ylabel("ATE align_scale=False (m)")
ax.set_title("Scale Alignment Effect: ATE with vs without Sim(3) scale")
ax.legend(fontsize=7, ncol=2, markerscale=2)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "analysis_ate_align_vs_noalign.png"), dpi=150)
plt.close()
print("  → analysis_ate_align_vs_noalign.png")

# ── Figure D: Scale distributions ──
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# pred_scale histogram
ax = axes[0, 0]
all_ps = [r["pred_scale_mean"] for r in rows]
ax.hist(all_ps, bins=40, color="steelblue", alpha=0.7, edgecolor="white")
ax.axvline(x=np.mean(all_ps), color="red", linestyle="--", label=f"mean={np.mean(all_ps):.2f}")
ax.set_xlabel("predicted_scale_factor")
ax.set_ylabel("Count")
ax.set_title("Model Predicted Scale Distribution (all sequences)")
ax.legend()

# sim3_scale histogram (log scale for extreme seq01)
ax = axes[0, 1]
all_s3 = [r["sim3_scale"] for r in rows]
ax.hist(all_s3, bins=50, color="coral", alpha=0.7, edgecolor="white")
ax.axvline(x=np.median(all_s3), color="red", linestyle="--", label=f"median={np.median(all_s3):.2f}")
ax.set_xlabel("sim3_scale")
ax.set_ylabel("Count")
ax.set_title("Sim(3) Alignment Scale Distribution (all sequences)")
ax.legend()

# pred_scale per sequence boxplot
ax = axes[1, 0]
ps_data = [[r["pred_scale_mean"] for r in by_seq[s]] for s in seqs_sorted]
bp = ax.boxplot(ps_data, labels=seqs_sorted, patch_artist=True)
for patch, seq in zip(bp["boxes"], seqs_sorted):
    patch.set_facecolor(SEQ_COLORS.get(seq, "gray"))
ax.set_ylabel("predicted_scale_factor")
ax.set_title("Predicted Scale by Sequence")

# sim3_scale per sequence boxplot (log)
ax = axes[1, 1]
s3_data = [[r["sim3_scale"] for r in by_seq[s]] for s in seqs_sorted]
bp = ax.boxplot(s3_data, labels=seqs_sorted, patch_artist=True)
for patch, seq in zip(bp["boxes"], seqs_sorted):
    patch.set_facecolor(SEQ_COLORS.get(seq, "gray"))
ax.set_yscale("log")
ax.set_ylabel("sim3_scale (log scale)")
ax.set_title("Sim(3) Scale by Sequence (log)")
ax.axhline(y=1.0, color="black", linestyle="--", alpha=0.5)

plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "analysis_scale_distributions.png"), dpi=150)
plt.close()
print("  → analysis_scale_distributions.png")

# ── Figure E: Motion norm stratified analysis ──
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
bin_labels = [f"[{lo:.0f},{hi:.0f})" for lo, hi in BINS]
bin_data = {k: [] for k in ["loss", "trans_l2", "rpe_rot_deg_mean"]}
for lo, hi in BINS:
    in_bin = [r for r in rows if lo <= r["gt_motion_norm_mean"] < hi]
    bin_data["loss"].append(np.mean([r["loss"] for r in in_bin]) if in_bin else 0)
    bin_data["trans_l2"].append(np.mean([r["trans_l2"] for r in in_bin]) if in_bin else 0)
    bin_data["rpe_rot_deg_mean"].append(np.mean([r["rpe_rot_deg_mean"] for r in in_bin]) if in_bin else 0)

colors = ["red", "blue", "green"]
titles = ["Normalized Loss", "Translation L2 (m)", "Rotation Error (°)"]
for ax, key, title, color in zip(axes, ["loss", "trans_l2", "rpe_rot_deg_mean"], titles, colors):
    ax.bar(bin_labels, bin_data[key], color=color, alpha=0.7)
    ax.set_xlabel("GT Motion Norm (m)")
    ax.set_ylabel(title)
    ax.set_title(title)
    for i, v in enumerate(bin_data[key]):
        ax.text(i, v + max(bin_data[key]) * 0.02, f"{v:.2f}", ha="center", fontsize=9)

fig.suptitle("Stratified Analysis: Metrics by GT Motion Norm Bucket", fontweight="bold")
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "analysis_motion_stratified.png"), dpi=150)
plt.close()
print("  → analysis_motion_stratified.png")

# ── Figure F: Focal weight ablation ──
fig, ax = plt.subplots(figsize=(8, 5))
f_weights = [0.0, 0.1, 0.2, 0.5, 1.0]
means = []
medians = []
for fw in f_weights:
    totals = [r["trans_loss"] + r["rot_loss"] + fw * r["focal_loss"] for r in rows]
    means.append(np.mean(totals))
    medians.append(np.median(totals))
ax.plot(f_weights, means, "o-", color="red", linewidth=2, label="mean total loss")
ax.plot(f_weights, medians, "s--", color="blue", linewidth=2, label="median total loss")
ax.set_xlabel("focal_weight")
ax.set_ylabel("Total Loss")
ax.set_title("Focal Weight Ablation (2308 clips, from same checkpoint forward)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "analysis_focal_ablation.png"), dpi=150)
plt.close()
print("  → analysis_focal_ablation.png")

# ── Figure G: High-loss clip analysis per sequence ──
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
# Left: fraction of clips with loss > 5
loss5_pct = []
for seq in seqs_sorted:
    n_high = len([r for r in by_seq[seq] if r["loss"] > 5])
    loss5_pct.append(100 * n_high / len(by_seq[seq]))
axes[0].bar(seqs_sorted, loss5_pct, color="crimson", alpha=0.7)
axes[0].set_xlabel("Sequence")
axes[0].set_ylabel("% clips with loss > 5")
axes[0].set_title("High-Loss (>5) Clip Fraction per Sequence")
for i, v in enumerate(loss5_pct):
    if v > 0.5:
        axes[0].text(i, v + 0.5, f"{v:.1f}%", ha="center", fontsize=8)

# Right: loss distribution violin-like (boxplot)
loss_data = [[r["loss"] for r in by_seq[s]] for s in seqs_sorted]
bp = axes[1].boxplot(loss_data, labels=seqs_sorted, patch_artist=True)
for patch, seq in zip(bp["boxes"], seqs_sorted):
    patch.set_facecolor(SEQ_COLORS.get(seq, "gray"))
axes[1].set_ylabel("Normalized Translation Loss")
axes[1].set_title("Loss Distribution by Sequence")
axes[1].axhline(y=5, color="red", linestyle="--", alpha=0.3, label="loss=5")

plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "analysis_high_loss.png"), dpi=150)
plt.close()
print("  → analysis_high_loss.png")

# ── Figure H: pred_scale vs sim3_scale per sequence ──
fig, axes = plt.subplots(3, 4, figsize=(16, 12))
axes = axes.flatten()
for idx, seq in enumerate(seqs_sorted):
    ax = axes[idx]
    pv = [r["pred_scale_mean"] for r in by_seq[seq]]
    sv = [r["sim3_scale"] for r in by_seq[seq]]
    ax.scatter(pv, sv, s=5, alpha=0.5, c=SEQ_COLORS.get(seq, "gray"))
    if len(pv) > 2:
        c = np.corrcoef(pv, sv)[0, 1]
        ax.set_title(f"seq{seq} (corr={c:.3f}, n={len(pv)})", fontsize=10)
    else:
        ax.set_title(f"seq{seq} (n={len(pv)})", fontsize=10)
    ax.set_xlabel("pred_scale")
    ax.set_ylabel("sim3_scale")
    ax.axhline(y=1.0, color="black", linestyle="--", alpha=0.3)
# hide extra subplot
axes[-1].set_visible(False)

fig.suptitle("pred_scale vs sim3_scale by Sequence", fontweight="bold", fontsize=13)
plt.tight_layout()
fig.savefig(os.path.join(OUT_DIR, "analysis_scale_correlation.png"), dpi=150)
plt.close()
print("  → analysis_scale_correlation.png")

# ══════════════════════════════════════════════════════════
# Save summary JSON
# ══════════════════════════════════════════════════════════
analysis_summary = {
    "part": "part3 offline analysis",
    "clip_len": 20,
    "keyframe_stride": 10,
    "total_clips": len(rows),
    "per_sequence": {},
}

for seq in seqs_sorted:
    items = by_seq[seq]
    motion_vals = [r["gt_motion_norm_mean"] for r in items]
    high_loss = len([r for r in items if r["loss"] > 5])
    analysis_summary["per_sequence"][seq] = {
        "n_clips": len(items),
        "loss_mean": float(np.mean([r["loss"] for r in items])),
        "trans_l2_mean": float(np.mean([r["trans_l2"] for r in items])),
        "ate_align_mean": float(np.mean([r["ate_rmse_align"] for r in items])),
        "ate_noalign_mean": float(np.mean([r["ate_rmse_noalign"] for r in items])),
        "ate_gap_mean": float(np.mean([r["ate_rmse_noalign"] - r["ate_rmse_align"] for r in items])),
        "sim3_scale_mean": float(np.mean([r["sim3_scale"] for r in items])),
        "sim3_scale_median": float(np.median([r["sim3_scale"] for r in items])),
        "pred_scale_mean": float(np.mean([r["pred_scale_mean"] for r in items])),
        "gt_motion_norm_mean": float(np.mean(motion_vals)),
        "gt_motion_norm_min": float(np.min(motion_vals)),
        "high_loss_5_count": high_loss,
        "high_loss_5_pct": float(100 * high_loss / len(items)),
    }

with open(os.path.join(OUT_DIR, "analysis_summary.json"), "w", encoding="utf-8") as f:
    json.dump(analysis_summary, f, indent=2, ensure_ascii=False)
print("\n  → analysis_summary.json")

print(f"\nDone. All outputs in: {OUT_DIR}")
print(f"Files: {sorted(os.listdir(OUT_DIR))}")
