#!/usr/bin/env python3
"""
Part 6 VKITTI 四 Loss 诊断 — 完整画图脚本
数据来源: checkpoint_full + dryrun_full 的 per_clip_metrics.csv 和 summary.json
输出  : 12 张分析图到 out_dir
"""

import json
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from collections import defaultdict

# ── config ──────────────────────────────────────────────────
CHECKPOINT_CSV = "E:/Study/LongStream/LongStream_repo/outputs/part6_vkitti_full_loss/checkpoint_full/per_clip_metrics.csv"
DRYRUN_CSV    = "E:/Study/LongStream/LongStream_repo/outputs/part6_vkitti_full_loss/dryrun_full/per_clip_metrics.csv"
CKPT_JSON     = "E:/Study/LongStream/LongStream_repo/outputs/part6_vkitti_full_loss/checkpoint_full/summary.json"
DRYRUN_JSON   = "E:/Study/LongStream/LongStream_repo/outputs/part6_vkitti_full_loss/dryrun_full/summary.json"
EPS01_SEQ_CSV = "E:/Study/LongStream/LongStream_repo/outputs/part3-losschange/vkitti_lpose_eps_sequence_summary.csv"
PART8_SEQ_CSV = "E:/Study/LongStream/change/outputs/part8/sequence_summary.csv"
OUT_DIR       = os.path.dirname(os.path.abspath(__file__))

SCENE_ORDER = ["Scene01/clone", "Scene02/clone", "Scene06/clone", "Scene18/clone", "Scene20/clone"]
SCENE_SHORT = {"Scene01/clone": "Scene01", "Scene02/clone": "Scene02", "Scene06/clone": "Scene06",
               "Scene18/clone": "Scene18", "Scene20/clone": "Scene20"}
SCENE_COLORS = {"Scene01/clone": "#1f77b4", "Scene02/clone": "#ff7f0e", "Scene06/clone": "#d62728",
                "Scene18/clone": "#2ca02c", "Scene20/clone": "#9467bd"}

os.makedirs(OUT_DIR, exist_ok=True)

# ── load data ───────────────────────────────────────────────
df_ckpt = pd.read_csv(CHECKPOINT_CSV, encoding="utf-8")
df_dry  = pd.read_csv(DRYRUN_CSV, encoding="utf-8")
df_eps01 = pd.read_csv(EPS01_SEQ_CSV, encoding="utf-8-sig")
df_part8 = pd.read_csv(PART8_SEQ_CSV, encoding="utf-8")

with open(CKPT_JSON, encoding="utf-8") as f:
    ckpt_sum = json.load(f)
with open(DRYRUN_JSON, encoding="utf-8") as f:
    dry_sum  = json.load(f)

seq_summaries = {s["scene"]: s["summary"] for s in ckpt_sum["sequences"]}
part8_summaries = {row["scene"]: row for _, row in df_part8.iterrows()}
grads = dry_sum.get("gradient_tests", {})

# ── helpers ──────────────────────────────────────────────────
def save(fig, name, dpi=180):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  [OK] {name}")

def scene_label(seq_full):
    return SCENE_SHORT.get(seq_full, seq_full)

# ═══════════════════════════════════════════════════════════════
# Figure 1: 四Loss逐场景堆叠柱状图（断轴处理 Scene06 极端值）
# ═══════════════════════════════════════════════════════════════
def fig1():
    losses = ["loss_geom_formula", "loss_depth", "loss_pose_fov_abs", "loss_scale"]
    labels = ["L_geom (Eq.11)", "L_depth (SI-Log)", "L_pose (Eq.10)", "L_scale (Eq.12)"]
    colors_bars = ["#aec7e8", "#98df8a", "#ff9896", "#c5b0d5"]

    fig, (ax_full, ax_zoom) = plt.subplots(
        2, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [1.15, 1.0]}
    )
    x = np.arange(len(SCENE_ORDER))
    width = 0.62

    # Top: full values on symlog axis. This keeps Scene06 visible without making
    # the other four scenes unreadable.
    bottoms = np.zeros(len(SCENE_ORDER))
    for lo, lb, co in zip(losses, labels, colors_bars):
        vals = np.array([seq_summaries[s][lo] for s in SCENE_ORDER], dtype=float)
        ax_full.bar(x, vals, width, bottom=bottoms, label=lb, color=co,
                    edgecolor="white", linewidth=0.6)
        bottoms += vals
    totals = bottoms.copy()
    ax_full.set_yscale("symlog", linthresh=1.0)
    ax_full.set_xticks(x)
    ax_full.set_xticklabels([s.replace("/clone", "") for s in SCENE_ORDER], fontsize=11)
    ax_full.set_ylabel("Total stacked loss (symlog)", fontsize=12)
    ax_full.set_title("Full scale view: Scene06 is real, not a plotting artifact", fontweight="bold", loc="left")
    ax_full.grid(axis="y", alpha=0.3, which="both")
    ax_full.legend(loc="upper left", ncol=4, fontsize=9)
    for xi, total in zip(x, totals):
        ax_full.text(xi, total * 1.08 if total > 1 else total + 0.1,
                     f"{total:.1f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Bottom: linear zoom. Scene06 is clipped by design so the small components
    # and normal scenes can be read.
    cap = 35.0
    bottoms = np.zeros(len(SCENE_ORDER))
    for lo, lb, co in zip(losses, labels, colors_bars):
        vals = np.array([seq_summaries[s][lo] for s in SCENE_ORDER], dtype=float)
        shown = np.minimum(vals, np.maximum(cap - bottoms, 0))
        ax_zoom.bar(x, shown, width, bottom=bottoms, label=lb, color=co,
                    edgecolor="white", linewidth=0.6)
        for xi, vi, bi, raw in zip(x, shown, bottoms, vals):
            if vi > 0.45 and bi + vi / 2 < cap:
                ax_zoom.text(xi, bi + vi / 2, f"{raw:.1f}",
                             ha="center", va="center", fontsize=8, fontweight="bold")
        bottoms = np.minimum(bottoms + vals, cap)
    ax_zoom.set_ylim(0, cap)
    ax_zoom.set_xticks(x)
    ax_zoom.set_xticklabels([s.replace("/clone", "") for s in SCENE_ORDER], fontsize=11)
    ax_zoom.set_ylabel("Loss value (linear zoom, capped at 35)", fontsize=12)
    ax_zoom.set_title("Linear zoom: normal scenes and small loss components", fontweight="bold", loc="left")
    ax_zoom.grid(axis="y", alpha=0.3)
    idx06 = SCENE_ORDER.index("Scene06/clone")
    ax_zoom.axvline(idx06, color="red", linestyle="--", alpha=0.3)
    ax_zoom.annotate("Scene06 true total = 298.5\nL_pose = 294.8 (clipped here)",
                     xy=(idx06, cap), xytext=(idx06 + 0.35, cap - 7),
                     arrowprops=dict(arrowstyle="->", color="red", lw=1.4),
                     fontsize=10, color="red", fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.92, edgecolor="red"))

    fig.suptitle("Figure 1: Four-Loss Stacked Breakdown per Scene (VKITTI, Checkpoint Zero-Shot)\nPaper Eq.8: L = L_geom + L_depth + L_pose + L_scale",
                 fontweight="bold", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save(fig, "01_四Loss逐场景堆叠柱状图.png")

# ═══════════════════════════════════════════════════════════════
# Figure 1b: 四Loss逐场景堆叠柱状图（L_pose 使用 eps=0.1）
# ═══════════════════════════════════════════════════════════════
def fig1_eps01_lpose():
    """Same stack as Figure 1, but replace L_pose with trans eps=0.1.

    The eps experiment CSV stores L_pose_trans_rot only to isolate the
    denominator effect. For an apples-to-apples four-loss stack, we add back
    the same focal_abs term used by Figure 1.
    """
    eps_by_scene = {row["sequence"]: row for _, row in df_eps01.iterrows()}

    labels = ["L_geom (Eq.11)", "L_depth (SI-Log)", "L_pose eps=0.1", "L_scale (Eq.12)"]
    colors_bars = ["#aec7e8", "#98df8a", "#ff9896", "#c5b0d5"]

    values = []
    for seq in SCENE_ORDER:
        short = scene_label(seq)
        d = seq_summaries[seq]
        eps_pose = float(eps_by_scene[short]["lpose_trans_rot_eps_0_1"]) + float(d["focal_abs"])
        values.append([
            float(d["loss_geom_formula"]),
            float(d["loss_depth"]),
            eps_pose,
            float(d["loss_scale"]),
        ])
    values = np.array(values, dtype=float)
    totals = values.sum(axis=1)

    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(len(SCENE_ORDER))
    width = 0.62
    bottoms = np.zeros(len(SCENE_ORDER))

    for idx, (lb, co) in enumerate(zip(labels, colors_bars)):
        vals = values[:, idx]
        ax.bar(x, vals, width, bottom=bottoms, label=lb, color=co,
               edgecolor="white", linewidth=0.6)
        for xi, vi, bi in zip(x, vals, bottoms):
            if vi > 0.45:
                ax.text(xi, bi + vi / 2, f"{vi:.2f}",
                        ha="center", va="center", fontsize=8, fontweight="bold")
        bottoms += vals

    for xi, total in zip(x, totals):
        ax.text(xi, total + 0.18, f"{total:.2f}", ha="center", va="bottom",
                fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([scene_label(s) for s in SCENE_ORDER], fontsize=11)
    ax.set_ylabel("Stacked loss value", fontsize=12)
    ax.set_title(
        "Figure 1b: Four-Loss Stack with L_pose Translation Clamp eps=0.1\n"
        "L_pose eps=0.1 = trans_loss(eps=0.1) + rot_loss + focal_abs",
        fontweight="bold",
        fontsize=13,
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", ncol=4, fontsize=9)

    idx06 = SCENE_ORDER.index("Scene06/clone")
    ax.annotate(
        "Scene06 no longer dominates\n294.82 → 6.48 for L_pose",
        xy=(idx06, values[idx06, 2]),
        xytext=(idx06 + 0.35, totals.max() - 1.2),
        arrowprops=dict(arrowstyle="->", color="red", lw=1.4),
        fontsize=10,
        color="red",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.92, edgecolor="red"),
    )

    ax.text(
        0.5,
        -0.16,
        "Only the translation denominator clamp changes from eps=1e-6 to eps=0.1 m. "
        "Geometry, depth, scale, rotation, and focal_abs stay unchanged.",
        transform=ax.transAxes,
        ha="center",
        fontsize=9,
        color="gray",
        style="italic",
    )

    plt.tight_layout()
    save(fig, "01b_四Loss逐场景堆叠柱状图_Lpose_eps0.1.png")

# ═══════════════════════════════════════════════════════════════
# Figure 1c/1d: 四Loss逐场景堆叠柱状图（L_pose 使用 Part 8 新 loss）
# ═══════════════════════════════════════════════════════════════
def fig1_part8_lpose(metric_key, pose_label, title_suffix, filename):
    """Same four-loss stack, replacing only the translation part of L_pose.

    L_pose_new = L_t_new + rot_loss + focal_abs.
    L_geom, L_depth, and L_scale stay unchanged from Part 6 checkpoint summary.
    """
    labels = ["L_geom (Eq.11)", "L_depth (SI-Log)", pose_label, "L_scale (Eq.12)"]
    colors_bars = ["#aec7e8", "#98df8a", "#ff9896", "#c5b0d5"]

    values = []
    for seq in SCENE_ORDER:
        d = seq_summaries[seq]
        p8 = part8_summaries[seq]
        pose_loss = float(p8[metric_key]) + float(d["rot_loss"]) + float(d["focal_abs"])
        values.append([
            float(d["loss_geom_formula"]),
            float(d["loss_depth"]),
            pose_loss,
            float(d["loss_scale"]),
        ])
    values = np.array(values, dtype=float)
    totals = values.sum(axis=1)

    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(len(SCENE_ORDER))
    width = 0.62
    bottoms = np.zeros(len(SCENE_ORDER))

    for idx, (lb, co) in enumerate(zip(labels, colors_bars)):
        vals = values[:, idx]
        ax.bar(x, vals, width, bottom=bottoms, label=lb, color=co,
               edgecolor="white", linewidth=0.6)
        for xi, vi, bi in zip(x, vals, bottoms):
            if vi > 0.08:
                ax.text(xi, bi + vi / 2, f"{vi:.2f}",
                        ha="center", va="center", fontsize=8, fontweight="bold")
        bottoms += vals

    for xi, total in zip(x, totals):
        ax.text(xi, total + 0.12, f"{total:.2f}", ha="center", va="bottom",
                fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([scene_label(s) for s in SCENE_ORDER], fontsize=11)
    ax.set_ylabel("Stacked loss value", fontsize=12)
    ax.set_title(
        f"{title_suffix}\n"
        "Only L_pose translation term changes; rot_loss and focal_abs are kept from Part 6.",
        fontweight="bold",
        fontsize=13,
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", ncol=4, fontsize=9)
    ax.text(
        0.5,
        -0.15,
        "L_pose_new = Part8 translation loss + Part6 rot_loss + Part6 focal_abs. "
        "L_geom, L_depth, and L_scale are unchanged.",
        transform=ax.transAxes,
        ha="center",
        fontsize=9,
        color="gray",
        style="italic",
    )

    plt.tight_layout()
    save(fig, filename)

# ═══════════════════════════════════════════════════════════════
# Figure 2: 结构Loss与尺度Loss散点图（解耦验证）
# ═══════════════════════════════════════════════════════════════
def fig2():
    fig, ax = plt.subplots(figsize=(8, 6))
    for seq in SCENE_ORDER:
        d = seq_summaries[seq]
        xv = d["loss_geom_formula"] + d["loss_depth"]
        yv = d["loss_scale"]
        clips = d["num_clips"]
        ax.scatter(xv, yv, s=clips * 2, color=SCENE_COLORS[seq], alpha=0.85,
                   edgecolors="black", linewidth=0.5, zorder=5)
        ax.annotate(scene_label(seq), (xv, yv), textcoords="offset points",
                    xytext=(8, 5), fontsize=9)

    ax.set_xlabel("Structure Loss: L_geom + L_depth", fontsize=12)
    ax.set_ylabel("Scale Loss: L_scale", fontsize=12)
    ax.set_title("Figure 2: Structure Loss vs Scale Loss — Gauge Decoupling Diagnostic\nPaper Appendix Eq.23: ∂L_geom/∂s = 0", fontweight="bold", fontsize=13)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save(fig, "02_结构Loss与尺度Loss散点图.png")

# ═══════════════════════════════════════════════════════════════
# Figure 3: trans_loss与trans_l2散点图（归一化爆炸，log x轴）
# ═══════════════════════════════════════════════════════════════
def fig3():
    fig, ax = plt.subplots(figsize=(10, 7))

    # separate normal scenes and Scene06 for clarity
    normal_scenes = [s for s in SCENE_ORDER if s != "Scene06/clone"]
    for seq in normal_scenes:
        sub = df_ckpt[df_ckpt["sequence"] == seq]
        xs = sub["trans_loss"].values
        ys = sub["trans_l2"].values
        ax.scatter(xs, np.clip(ys, 0, np.percentile(ys, 99.5)),
                   s=18, alpha=0.55, color=SCENE_COLORS[seq],
                   label=scene_label(seq), edgecolors="none")

    # Scene06 highlighted on top
    sub06 = df_ckpt[df_ckpt["sequence"] == "Scene06/clone"]
    ax.scatter(sub06["trans_loss"].values, sub06["trans_l2"].values,
               s=28, alpha=0.75, color=SCENE_COLORS["Scene06/clone"],
               label="Scene06", edgecolors="black", linewidth=0.4, zorder=5)

    # log scale for x-axis to show full range [0.5, 1412]
    ax.set_xscale("log")
    ax.set_xlabel("trans_loss (normalized L1, Eq.10) — log scale", fontsize=12)
    ax.set_ylabel("trans_l2 (Physical metric, m)", fontsize=12)
    ax.set_title("Figure 3: Normalized trans_loss vs Physical trans_l2 — Log Scale\nScene06: trans_loss explodes to 1412, but trans_l2 stays ≈ 1 m → pure denominator effect",
                 fontweight="bold", fontsize=13)
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(True, alpha=0.3, which="both")
    ax.set_xlim(0.5, 2000)

    # annotate the most extreme clip
    extreme = df_ckpt.nlargest(1, "trans_loss").iloc[0]
    ax.annotate(f"Scene06 clip {int(extreme['clip_index'])}\n"
                f"trans_loss={extreme['trans_loss']:.0f}\n"
                f"motion={extreme['gt_motion_norm_mean']:.3f}m\n"
                f"trans_l2={extreme['trans_l2']:.2f}m",
                xy=(extreme["trans_loss"], extreme["trans_l2"]),
                xytext=(extreme["trans_loss"] * 0.15, extreme["trans_l2"] + 2),
                arrowprops=dict(arrowstyle="->", color="red", lw=1.8),
                fontsize=8.5, color="red", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.92, edgecolor="red"))

    plt.tight_layout()
    save(fig, "03_trans_loss与trans_l2散点图.png")

# ═══════════════════════════════════════════════════════════════
# Figure 4: motion_norm双面板图
# ═══════════════════════════════════════════════════════════════
def fig4():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.5))

    for seq in SCENE_ORDER:
        sub = df_ckpt[df_ckpt["sequence"] == seq]
        motion = sub["gt_motion_norm_mean"].values
        # left: motion vs trans_loss (log y-axis for Scene06 extreme values)
        ax1.scatter(motion, np.maximum(sub["trans_loss"].values, 0.1), s=15, alpha=0.5,
                    color=SCENE_COLORS[seq], label=scene_label(seq), edgecolors="none")
        # right: motion vs trans_l2
        ax2.scatter(motion, sub["trans_l2"].values, s=15, alpha=0.5,
                    color=SCENE_COLORS[seq], edgecolors="none")

    # correlations
    all_motion = df_ckpt["gt_motion_norm_mean"].values
    all_loss = df_ckpt["trans_loss"].values
    all_l2 = df_ckpt["trans_l2"].values
    corr_loss = np.corrcoef(all_motion, all_loss)[0, 1]
    corr_l2 = np.corrcoef(all_motion, all_l2)[0, 1]

    ax1.set_yscale("log")
    ax1.set_xlabel("GT Motion Norm (m)", fontsize=12)
    ax1.set_ylabel("trans_loss (normalized) — log scale", fontsize=12)
    ax1.set_title(f"Motion vs trans_loss\ncorr = {corr_loss:.3f}", fontweight="bold", fontsize=12)
    ax1.legend(fontsize=8, loc="upper right")
    ax1.grid(True, alpha=0.3, which="both")
    ax1.set_ylim(0.1, 2000)

    # mark Scene06 top clip
    extreme = df_ckpt.nlargest(1, "trans_loss").iloc[0]
    ax1.annotate(f"Scene06\ntrans_loss={extreme['trans_loss']:.0f}\nmotion={extreme['gt_motion_norm_mean']:.3f}m",
                 (extreme["gt_motion_norm_mean"], extreme["trans_loss"] * 0.3),
                 textcoords="offset points", xytext=(20, 15),
                 arrowprops=dict(arrowstyle="->", color="red"), fontsize=8, color="red",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9))

    ax2.set_xlabel("GT Motion Norm (m)", fontsize=12)
    ax2.set_ylabel("trans_l2 (m)", fontsize=12)
    ax2.set_title(f"Motion vs trans_l2 (Physical)\ncorr = {corr_l2:.3f}", fontweight="bold", fontsize=12)
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Figure 4: Motion Norm vs Loss — Normalized (log) vs Physical Metric (VKITTI)",
                 fontweight="bold", fontsize=14)
    plt.tight_layout()
    save(fig, "04_motion_norm双面板图.png")

# ═══════════════════════════════════════════════════════════════
# Figure 5: pred_scale与s_gt散点图（Scale Mismatch）
# ═══════════════════════════════════════════════════════════════
def fig5():
    fig, ax = plt.subplots(figsize=(10, 7))
    for seq in SCENE_ORDER:
        sub = df_ckpt[df_ckpt["sequence"] == seq]
        ax.scatter(sub["s_gt"].values, sub["pred_scale"].values, s=25, alpha=0.6,
                   color=SCENE_COLORS[seq], label=scene_label(seq), edgecolors="none")

    pred_mean = df_ckpt["pred_scale"].mean()
    ax.axhline(y=pred_mean, linestyle="--", color="gray", alpha=0.6, linewidth=1.5,
               label=f"pred_scale mean = {pred_mean:.2f}")
    # diagonal = ideal (pred_scale = s_gt)
    diag_max = max(df_ckpt["s_gt"].max(), 60)
    ax.plot([0, diag_max * 1.1], [0, diag_max * 1.1], linestyle=":", color="black",
            alpha=0.4, linewidth=1.5, label="ideal: pred = GT")

    ax.set_xlabel("s_gt = Norm(X_gt) (m) — GT scene scale", fontsize=12)
    ax.set_ylabel("pred_scale — model Scale Head output (Eq.7)", fontsize=12)
    ax.set_title("Figure 5: pred_scale vs s_gt — Scale Mismatch Quantification\nPaper Eq.7: s = exp(w⊤h_scale); Eq.12: L_scale = |log(ŝ) − log(s_gt)|",
                 fontweight="bold", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-5, max(df_ckpt["s_gt"].max() * 1.05, 100))
    ax.set_ylim(7, 13)
    plt.tight_layout()
    save(fig, "05_pred_scale与s_gt散点图.png")

# ═══════════════════════════════════════════════════════════════
# Figure 6: ATE_align与ATE_noalign散点图
# ═══════════════════════════════════════════════════════════════
def fig6():
    fig, ax = plt.subplots(figsize=(8, 7))
    for seq in SCENE_ORDER:
        sub = df_ckpt[df_ckpt["sequence"] == seq]
        ax.scatter(sub["ate_rmse_align"].values, sub["ate_rmse_noalign"].values,
                   s=20, alpha=0.6, color=SCENE_COLORS[seq],
                   label=scene_label(seq), edgecolors="none")

    mx = max(df_ckpt["ate_rmse_align"].max(), df_ckpt["ate_rmse_noalign"].max()) * 1.1
    ax.plot([0, mx], [0, mx], "k--", linewidth=1, alpha=0.5, label="y = x (no scale error)")

    ax.set_xlabel("ATE_align (m) — Sim(3) with scale", fontsize=12)
    ax.set_ylabel("ATE_noalign (m) — Sim(3) without scale", fontsize=12)
    ax.set_title("Figure 6: ATE_align vs ATE_noalign — Scale Problem Quantification\nPoints above diagonal = scale alignment saved error",
                 fontweight="bold", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")
    plt.tight_layout()
    save(fig, "06_ATE_align与ATE_noalign散点图.png")

# ═══════════════════════════════════════════════════════════════
# Figure 7: pred_scale与sim3_scale分布直方图
# ═══════════════════════════════════════════════════════════════
def fig7():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    # left: pred_scale histogram
    for seq in SCENE_ORDER:
        vals = df_ckpt[df_ckpt["sequence"] == seq]["pred_scale"].values
        ax1.hist(vals, bins=20, alpha=0.5, label=scene_label(seq), color=SCENE_COLORS[seq],
                 edgecolor="white")
    ax1.axvline(df_ckpt["pred_scale"].mean(), color="red", linestyle="--", linewidth=1.5,
                label=f"mean = {df_ckpt['pred_scale'].mean():.2f}")
    ax1.set_xlabel("pred_scale (model output, Eq.7)", fontsize=12)
    ax1.set_ylabel("Clip Count", fontsize=12)
    ax1.set_title(f"pred_scale Distribution\nmean={df_ckpt['pred_scale'].mean():.2f}, std={df_ckpt['pred_scale'].std():.2f}", fontweight="bold", fontsize=12)
    ax1.legend(fontsize=8)

    # right: sim3_scale histogram
    for seq in SCENE_ORDER:
        vals = df_ckpt[df_ckpt["sequence"] == seq]["sim3_scale"].values
        ax2.hist(vals, bins=np.linspace(0, max(1.25, df_ckpt["sim3_scale"].max() * 1.05), 24),
                 alpha=0.5, label=scene_label(seq),
                 color=SCENE_COLORS[seq], edgecolor="white")
    ax2.axvline(df_ckpt["sim3_scale"].mean(), color="red", linestyle="--", linewidth=1.5,
                label=f"mean = {df_ckpt['sim3_scale'].mean():.2f}")
    ax2.set_xlabel("sim3_scale (Umeyama optimal s, metrics.py)", fontsize=12)
    ax2.set_ylabel("Clip Count", fontsize=12)
    ax2.set_title(f"sim3_scale Distribution\nmean={df_ckpt['sim3_scale'].mean():.2f}, std={df_ckpt['sim3_scale'].std():.2f}, range=[{df_ckpt['sim3_scale'].min():.3f}, {df_ckpt['sim3_scale'].max():.3f}]",
                  fontweight="bold", fontsize=12)
    ax2.legend(fontsize=8)

    fig.suptitle("Figure 7: pred_scale (fixed prior) vs sim3_scale (data-driven correction)",
                 fontweight="bold", fontsize=14)
    plt.tight_layout()
    save(fig, "07_pred_scale与sim3_scale分布直方图.png")

# ═══════════════════════════════════════════════════════════════
# Figure 8: L_depth与深度物理误差散点图
# ═══════════════════════════════════════════════════════════════
def fig8():
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for seq in SCENE_ORDER:
        sub = df_ckpt[df_ckpt["sequence"] == seq]
        ax.scatter(sub["loss_depth"].values, sub["depth_error_mean"].values,
                   s=20, alpha=0.6, color=SCENE_COLORS[seq],
                   label=scene_label(seq), edgecolors="none")

    ax.set_xlabel("L_depth (SI-Log std, scale-invariant)", fontsize=12)
    ax.set_ylabel("depth_error_mean = |z_pred − z_gt| (m)", fontsize=12)
    ax.set_title("Figure 8: SI-Log Depth Loss vs Physical Depth Error\nSI-Log filters out scale offset — same L_depth can mean 5m~80m physical error",
                 fontweight="bold", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save(fig, "08_L_depth与深度物理误差散点图.png")

# ═══════════════════════════════════════════════════════════════
# Figure 9: DryRun与Checkpoint对比柱状图
# ═══════════════════════════════════════════════════════════════
def fig9():
    dry_seq = {}
    with open(DRYRUN_JSON, encoding="utf-8") as f:
        dr_sum = json.load(f)
    for s in dr_sum["sequences"]:
        dry_seq[s["scene"]] = s["summary"]

    loss_keys = ["loss_geom_formula", "loss_depth", "loss_pose_fov_abs", "loss_scale"]
    loss_labels = ["L_geom", "L_depth", "L_pose", "L_scale"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, (lk, ll) in enumerate(zip(loss_keys, loss_labels)):
        ax = axes[idx]
        x = np.arange(len(SCENE_ORDER))
        width = 0.35
        dry_vals_raw = [dry_seq[s][lk] for s in SCENE_ORDER]
        ckpt_vals_raw = [seq_summaries[s][lk] for s in SCENE_ORDER]
        eps = 1e-8
        dry_vals = [max(v, eps) for v in dry_vals_raw]
        ckpt_vals = [max(v, eps) for v in ckpt_vals_raw]

        bars1 = ax.bar(x - width / 2, dry_vals, width, label="Dry-Run (GT as pred)",
                       color="#98df8a", edgecolor="white")
        bars2 = ax.bar(x + width / 2, ckpt_vals, width, label="Checkpoint Zero-Shot",
                       color="#ff9896", edgecolor="white")

        # annotate
        for bar, raw in zip(bars1, dry_vals_raw):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.8,
                    f"{raw:.1e}", ha="center", fontsize=7, rotation=90, color="#1b7f1b")
        for bar, raw in zip(bars2, ckpt_vals_raw):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() * 1.15,
                    f"{raw:.1f}", ha="center", fontsize=8, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels([s.replace("/clone", "") for s in SCENE_ORDER], fontsize=9)
        ax.set_ylabel(ll, fontsize=11)
        ax.set_title(f"{ll} — Dry-Run vs Checkpoint", fontweight="bold", fontsize=12)
        ax.set_yscale("log")
        ax.set_ylim(eps / 2, max(ckpt_vals) * 2.5)
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.3, which="both")

    fig.suptitle("Figure 9: Dry-Run vs Checkpoint Zero-Shot — All Four Losses (log y-axis)\nGreen near 1e-8/1e-6 confirms code self-consistency; Red = zero-shot gap",
                 fontweight="bold", fontsize=14)
    plt.tight_layout()
    save(fig, "09_DryRun与Checkpoint对比柱状图.png")

# ═══════════════════════════════════════════════════════════════
# Figure 10: 梯度验证汇总图
# ═══════════════════════════════════════════════════════════════
def fig10():
    if not grads:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.text(0.5, 0.5, "Gradient test data not available\n(only present in dry-run full run)",
                transform=ax.transAxes, ha="center", va="center", fontsize=14, color="gray")
        ax.set_title("Figure 10: Gradient Verification (Data Unavailable)")
        plt.tight_layout()
        save(fig, "10_梯度验证汇总图.png")
        return

    test_names = ["∂L_geom/∂s", "∂L_scale/∂X", "∂L_depth/∂s"]
    test_vals = [
        grads.get("test1_dL_geom_ds", {}).get("grad_max", 0),
        grads.get("test2_dL_scale_dX", {}).get("grad_X_raw", 0),
        grads.get("test3_dL_depth_ds", {}).get("grad_max", 0),
    ]
    thresholds = [1e-6, 1e-12, 1e-3]
    passes = [abs(v) < t for v, t in zip(test_vals, thresholds)]

    fig, ax = plt.subplots(figsize=(9, 6))
    colors_bar = ["#2ca02c" if p else "#d62728" for p in passes]
    bars = ax.bar(test_names, [max(abs(v), 1e-16) for v in test_vals],
                  color=colors_bar, edgecolor="white", width=0.5)

    ax.set_yscale("log")
    ax.axhline(y=1e-6, linestyle="--", color="orange", alpha=0.6, linewidth=1.2,
               label="threshold = 1×10⁻⁶ (Test 1)")
    ax.axhline(y=1e-3, linestyle=":", color="red", alpha=0.6, linewidth=1.2,
               label="threshold = 1×10⁻³ (Test 3)")

    for bar, v, p in zip(bars, test_vals, passes):
        status = "✓ PASS" if p else "✗ FAIL"
        ax.text(bar.get_x() + bar.get_width() / 2, max(abs(v), 1e-15) * 3,
                f"{v:.2e}\n{status}", ha="center", fontsize=10, fontweight="bold",
                color="#2ca02c" if p else "#d62728")

    ax.set_ylabel("Absolute Gradient Value (log scale)", fontsize=12)
    ax.set_title("Figure 10: Gradient Verification — Gauge Decoupling Proof\nPaper Appendix Eq.23: ∂L_geom/∂s = 0; SI-Log scale invariance",
                 fontweight="bold", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    save(fig, "10_梯度验证汇总图.png")

# ═══════════════════════════════════════════════════════════════
# Figure 11: Motion分桶分析图
# ═══════════════════════════════════════════════════════════════
def fig11():
    bin_edges = [0, 0.5, 2, 5, 20]
    bin_labels = ["[0, 0.5)", "[0.5, 2)", "[2, 5)", "[5, 20)"]
    x = np.arange(len(bin_labels))
    width = 0.15

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5.5))
    n_scenes = len(SCENE_ORDER)

    for idx, seq in enumerate(SCENE_ORDER):
        sub = df_ckpt[df_ckpt["sequence"] == seq]
        motion = sub["gt_motion_norm_mean"].values
        trans_loss_bins = []
        trans_l2_bins = []
        count_pcts = []
        for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
            mask = (motion >= lo) & (motion < hi)
            trans_loss_bins.append(sub.loc[mask, "trans_loss"].mean() if mask.sum() else np.nan)
            trans_l2_bins.append(sub.loc[mask, "trans_l2"].mean() if mask.sum() else 0)
            count_pcts.append(mask.sum() / max(len(sub), 1) * 100.0)
        trans_loss_plot = [max(v, 1e-2) if np.isfinite(v) else np.nan for v in trans_loss_bins]
        offset = (idx - n_scenes / 2 + 0.5) * width
        ax1.bar(x + offset, trans_loss_plot, width, label=scene_label(seq),
                color=SCENE_COLORS[seq], alpha=0.8, edgecolor="white")
        ax2.bar(x + offset, trans_l2_bins, width, color=SCENE_COLORS[seq],
                alpha=0.8, edgecolor="white")
        ax3.bar(x + offset, count_pcts, width, color=SCENE_COLORS[seq],
                alpha=0.8, edgecolor="white")

    ax1.set_xticks(x)
    ax1.set_xticklabels(bin_labels)
    ax1.set_ylabel("Mean trans_loss", fontsize=11)
    ax1.set_yscale("log")
    ax1.set_title("trans_loss by Motion Bin (log y)", fontweight="bold")
    ax1.legend(fontsize=7, ncol=2)
    ax1.grid(axis="y", alpha=0.3, which="both")
    ax1.set_ylim(0.05, 2000)

    # annotate Scene06 small-motion bucket, the key phenomenon
    seq = "Scene06/clone"
    sub = df_ckpt[df_ckpt["sequence"] == seq]
    mask = (sub["gt_motion_norm_mean"] >= bin_edges[0]) & (sub["gt_motion_norm_mean"] < bin_edges[1])
    if mask.sum():
        val = sub.loc[mask, "trans_loss"].mean()
        idx06 = SCENE_ORDER.index(seq)
        offset06 = (idx06 - n_scenes / 2 + 0.5) * width
        ax1.annotate(f"Scene06\nmean={val:.0f}",
                     xy=(x[0] + offset06, val), xytext=(x[0] + 0.45, min(val, 500)),
                     arrowprops=dict(arrowstyle="->", color="red", lw=1.4),
                     fontsize=8.5, color="red", fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="red", alpha=0.9))

    ax2.set_xticks(x)
    ax2.set_xticklabels(bin_labels)
    ax2.set_xlabel("GT Motion Norm (m)", fontsize=11)
    ax2.set_ylabel("Mean trans_l2 (m)", fontsize=11)
    ax2.set_title("trans_l2 (Physical) by Motion Bin", fontweight="bold")
    ax2.grid(axis="y", alpha=0.3)

    ax3.set_xticks(x)
    ax3.set_xticklabels(bin_labels)
    ax3.set_ylabel("Clip Share within Scene (%)", fontsize=11)
    ax3.set_title("Clip Share by Motion Bin", fontweight="bold")
    ax3.grid(axis="y", alpha=0.3)

    fig.suptitle("Figure 11: Motion-Stratified Analysis — VKITTI\nPaper Eq.10 ℓ_t normalized translation: small motion → denominator explosion",
                 fontweight="bold", fontsize=14)
    plt.tight_layout()
    save(fig, "11_Motion分桶分析图.png")

# ═══════════════════════════════════════════════════════════════
# Figure 12: Per-Scene汇总热力图
# ═══════════════════════════════════════════════════════════════
def fig12():
    metrics = ["loss_geom_formula", "loss_depth", "loss_pose_trans_rot",
               "loss_scale", "trans_l2", "rpe_rot_deg",
               "ate_rmse_align", "pred_scale", "s_gt", "depth_error_mean",
               "gt_motion_norm_mean"]
    metric_labels = ["L_geom", "L_depth", "L_pose\n(trans+rot)", "L_scale",
                     "trans_l2\n(m)", "Rot_deg\n(°)", "ATE_align\n(m)",
                     "pred_scale", "s_gt\n(m)", "Depth_Err\n(m)", "Motion\n(m)"]

    data = np.zeros((len(SCENE_ORDER), len(metrics)))
    for i, seq in enumerate(SCENE_ORDER):
        for j, m in enumerate(metrics):
            data[i, j] = seq_summaries[seq][m]

    # normalize per column to [0,1] for colormap
    data_norm = np.zeros_like(data)
    for j in range(len(metrics)):
        col = data[:, j]
        mn, mx = col.min(), col.max()
        if mx - mn < 1e-9:
            data_norm[:, j] = 0.5
        else:
            data_norm[:, j] = (col - mn) / (mx - mn)

    fig, ax = plt.subplots(figsize=(16, 5))
    im = ax.imshow(data_norm, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metric_labels, fontsize=8)
    ax.set_yticks(range(len(SCENE_ORDER)))
    ax.set_yticklabels([s.replace("/clone", "") for s in SCENE_ORDER], fontsize=10)

    # annotate each cell with actual value
    for i in range(len(SCENE_ORDER)):
        for j in range(len(metrics)):
            val = data[i, j]
            if abs(val) < 0.01:
                txt = f"{val:.1e}"
            elif abs(val) < 100:
                txt = f"{val:.2f}"
            else:
                txt = f"{val:.1f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                    fontweight="bold" if data_norm[i, j] > 0.8 else "normal")

    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label("Per-Column Normalized [0=Best, 1=Worst]", fontsize=9)
    ax.set_title("Figure 12: Per-Scene Metrics Heatmap — VKITTI Checkpoint Zero-Shot\nGreen = lower (better), Red = higher (worse) per column",
                 fontweight="bold", fontsize=13)
    plt.tight_layout()
    save(fig, "12_Per-Scene汇总热力图.png")

# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print(f"Output directory: {OUT_DIR}")
    print(f"Checkpoint clips: {len(df_ckpt)}")
    print(f"Dry-run clips:    {len(df_dry)}")
    print(f"Scenes:           {[scene_label(s) for s in SCENE_ORDER]}")
    print()
    print("Generating figures...")
    fig1()
    fig1_eps01_lpose()
    fig1_part8_lpose(
        "loss_t_metric_global_vec",
        "L_pose metric-global",
        "Figure 1c: Four-Loss Stack with Part8 L_t_metric_global",
        "01c_四Loss逐场景堆叠柱状图_Lpose_metric_global.png",
    )
    fig1_part8_lpose(
        "loss_t_raw_norm_vec",
        "L_pose raw-norm",
        "Figure 1d: Four-Loss Stack with Part8 L_t_raw_norm",
        "01d_四Loss逐场景堆叠柱状图_Lpose_raw_norm.png",
    )
    fig2()
    fig3()
    fig4()
    fig5()
    fig6()
    fig7()
    fig8()
    fig9()
    fig10()
    fig11()
    fig12()
    print(f"\nDone! 13 figures saved to {OUT_DIR}")
