import argparse
import csv
import json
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
from longstream.losses.relative_pose import RelativePoseLoss, compute_ate, compute_rpe


SUMMARY_KEYS = [
    "loss",
    "trans_loss",
    "rot_loss",
    "focal_loss",
    "trans_l2",
    "rot_angle_rad",
    "rpe_trans_mean",
    "rpe_rot_deg_mean",
    "ate_rmse",
]


# 创建输出目录；如果 path 为空则跳过。
def _ensure_dir(path: str):
    if path:
        os.makedirs(path, exist_ok=True)


# 将 "00,02,05" 这样的命令行字符串解析成序列列表。
def _seq_list(text: str) -> List[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


# 将输入图像 pad 到 patch_size 的整数倍，满足 LongStream backbone 的 patch 划分要求。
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


# 构造 LongStreamModel 的配置。
# 这里打开 rel_pose_head，关闭 point/depth/camera 等当前 loss 评估不需要的 head。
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


# 根据参数构建模型；dry-run 时不加载模型，直接返回 None。
def _build_model(args, device: torch.device) -> Optional[LongStreamModel]:
    if args.dry_run:
        return None
    if not args.checkpoint or args.checkpoint.lower() == "none":
        raise ValueError("--checkpoint is required unless --dry-run is used")
    model = LongStreamModel(_model_cfg(args)).to(device)
    model.longstream.point_head = None
    model.longstream.depth_head = None
    model.longstream.camera_head = None
    model.eval()
    return model


# 将 batch 中的 tensor 移动到评估设备。
def _tensor(batch: Dict, key: str, device: torch.device) -> torch.Tensor:
    return batch[key].to(device, non_blocking=True)


# 生成 relative pose prediction。
# dry-run: pred = GT target，用来验证 target/loss/metric 自洽；
# checkpoint: 用官方 LongStream checkpoint 前向输出 rel_pose_enc。
@torch.no_grad()
def _predict_relpose(model: Optional[LongStreamModel], batch: Dict, args, device: torch.device):
    target = _tensor(batch, "rel_pose_enc", device)
    if model is None:
        return target.clone()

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
        },
        is_keyframe=is_keyframe,
    )
    if "rel_pose_enc" not in outputs:
        raise RuntimeError("Model did not return rel_pose_enc")
    return outputs["rel_pose_enc"]


# 将 torch tensor 指标转成 Python 标量，便于写入 JSON/CSV。
def _metrics_to_scalars(metrics: Dict[str, torch.Tensor]) -> Dict[str, float]:
    return {
        "loss": float(metrics["loss"].detach().cpu()),
        "trans_loss": float(metrics["trans_loss"].detach().cpu()),
        "rot_loss": float(metrics["rot_loss"].detach().cpu()),
        "focal_loss": float(metrics["focal_loss"].detach().cpu()),
        "trans_l2": float(metrics["trans_l2"].detach().cpu()),
        "rot_angle_rad": float(metrics["rot_angle_rad"].detach().cpu()),
        "num_valid": int(metrics["num_valid"].detach().cpu()),
    }


# 对一个 batch 计算 loss、RPE 和 ATE。
# loss 直接比较 [t,q,f]；
# RPE 解释每帧相对位姿物理误差；
# ATE 先组合局部轨迹，再比较 camera center 轨迹。
def _batch_metrics(
    pred: torch.Tensor,
    batch: Dict,
    loss_fn: RelativePoseLoss,
    device: torch.device,
    align_scale: bool,
) -> Dict:
    target = _tensor(batch, "rel_pose_enc", device)
    valid = _tensor(batch, "valid", device)
    keyframe_indices = _tensor(batch, "keyframe_indices", device)
    loss_metrics = _metrics_to_scalars(loss_fn(pred, target, valid=valid))
    rpe = compute_rpe(pred, target, valid=valid)
    rpe_valid = rpe["valid"]
    loss_metrics["rpe_trans_mean"] = float(rpe["rpe_trans"][rpe_valid].mean().detach().cpu())
    loss_metrics["rpe_rot_deg_mean"] = float(rpe["rpe_rot_deg"][rpe_valid].mean().detach().cpu())
    ate = compute_ate(pred, target, keyframe_indices, valid=valid, align_scale=align_scale)
    loss_metrics["ate_rmse"] = float(ate["ate_rmse"])
    loss_metrics["ate_num_pose_pairs"] = int(ate["num_pose_pairs"])
    return loss_metrics


# 根据 per-clip 指标按有效帧数加权，生成 sequence/global summary。
def _weighted_summary(per_clip: List[Dict]) -> Dict:
    if not per_clip:
        return {}
    total_valid = sum(int(item.get("num_valid", 0)) for item in per_clip)
    denom = float(max(total_valid, 1))
    out = {}
    for key in SUMMARY_KEYS:
        out[key] = sum(
            float(item.get(key, 0.0)) * int(item.get("num_valid", 0))
            for item in per_clip
        ) / denom
    out["num_clips"] = len(per_clip)
    out["num_valid"] = total_valid
    return out


# 评估单个 KITTI sequence。
# Dataset 负责生成 GT target，model/dry-run 负责生成 prediction。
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
    loss_fn = RelativePoseLoss(focal_weight=args.focal_weight)
    per_clip = []
    for clip_idx, batch in enumerate(loader):
        if args.max_clips is not None and clip_idx >= args.max_clips:
            break
        pred = _predict_relpose(model, batch, args, device)
        metrics = _batch_metrics(pred, batch, loss_fn, device, args.align_scale)
        metrics["clip_index"] = clip_idx
        per_clip.append(metrics)
        if args.log_every and clip_idx % args.log_every == 0:
            print(json.dumps({"sequence": seq, **metrics}, ensure_ascii=False), flush=True)
    return {
        "sequence": seq,
        "camera": args.camera,
        "status": "ok",
        "dataset_len": len(dataset),
        "evaluated_clips": len(per_clip),
        "summary": _weighted_summary(per_clip),
        "per_clip": per_clip,
    }


# 合并所有 sequence 的 per-clip 指标，计算全局 summary。
def _global_summary(sequences: List[Dict]) -> Dict:
    clips = []
    for seq_result in sequences:
        clips.extend(seq_result.get("per_clip", []))
    return _weighted_summary(clips)


# 将各序列 summary 和 GLOBAL summary 写入 CSV。
def _write_csv(path: str, sequences: List[Dict], global_summary: Dict):
    _ensure_dir(os.path.dirname(os.path.abspath(path)))
    fieldnames = ["sequence", "status", "evaluated_clips", "num_valid", *SUMMARY_KEYS]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in sequences:
            summary = item.get("summary", {})
            row = {
                "sequence": item.get("sequence"),
                "status": item.get("status"),
                "evaluated_clips": item.get("evaluated_clips", 0),
                "num_valid": summary.get("num_valid", 0),
            }
            row.update({key: summary.get(key, "") for key in SUMMARY_KEYS})
            writer.writerow(row)
        row = {
            "sequence": "GLOBAL",
            "status": "ok",
            "evaluated_clips": global_summary.get("num_clips", 0),
            "num_valid": global_summary.get("num_valid", 0),
        }
        row.update({key: global_summary.get(key, "") for key in SUMMARY_KEYS})
        writer.writerow(row)


# 绘制按 sequence 的基础 summary 图，方便快速比较 loss/translation/rotation。
def _write_summary_plot(path: str, sequences: List[Dict]):
    if not path:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ok = [item for item in sequences if item.get("status") == "ok"]
    if not ok:
        return
    labels = [item["sequence"] for item in ok]
    losses = [item["summary"].get("loss", 0.0) for item in ok]
    trans = [item["summary"].get("trans_l2", 0.0) for item in ok]
    rot = [item["summary"].get("rpe_rot_deg_mean", 0.0) for item in ok]
    x = torch.arange(len(ok)).numpy()

    _ensure_dir(os.path.dirname(os.path.abspath(path)))
    fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True)
    axes[0].bar(x, losses, color="#4c78a8")
    axes[0].set_ylabel("loss")
    axes[0].set_title("KITTI RelPose evaluation by sequence")
    axes[1].bar(x, trans, color="#f58518")
    axes[1].set_ylabel("trans L2")
    axes[2].bar(x, rot, color="#54a24b")
    axes[2].set_ylabel("rot deg")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels)
    axes[2].set_xlabel("sequence")
    for ax in axes:
        ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


# 命令行入口：解析参数、构建模型/数据集、运行评估并保存 JSON/CSV/PNG。
def main():
    parser = argparse.ArgumentParser(
        description="Evaluate KITTI keyframe-relative LongStream pose loss without training."
    )
    parser.add_argument("--data-root", required=True, help="Converted generalizable KITTI meta root")
    parser.add_argument("--seq-list", default="00,02,05,06,07,08,09,10")
    parser.add_argument("--camera", default="00", help="Use 00/01 for KITTI gray, 02/03 for KITTI color")
    parser.add_argument("--dry-run", action="store_true", help="Use GT as prediction; validates target/loss")
    parser.add_argument("--checkpoint", default="none", help="Official LongStream checkpoint for model eval")
    parser.add_argument("--clip-len", type=int, default=8)
    parser.add_argument("--clip-stride", type=int, default=None)
    parser.add_argument("--keyframe-stride", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=112)
    parser.add_argument("--model-img-size", type=int, default=518)
    parser.add_argument("--patch-size", type=int, default=14)
    parser.add_argument("--rel-trunk-depth", type=int, default=4)
    parser.add_argument("--num-iterations", type=int, default=4)
    parser.add_argument("--disable-scale-token", action="store_true")
    parser.add_argument("--focal-weight", type=float, default=0.0)
    parser.add_argument("--align-scale", action="store_true", default=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=0)
    parser.add_argument("--out-dir", default="outputs/kitti_relpose_eval_baseline")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        args.device = "cpu"
    device = torch.device(args.device)
    _ensure_dir(args.out_dir)

    model = _build_model(args, device)
    started = time.time()
    sequences = [
        _evaluate_sequence(model, args, seq, device)
        for seq in _seq_list(args.seq_list)
    ]
    global_summary = _global_summary(sequences)
    result = {
        "purpose": "KITTI keyframe-relative LongStream pose loss evaluation",
        "paper_basis": "RelPoseHead predicts keyframe-relative p_i<-k=[t,q,f]; no training is performed by this script.",
        "data_boundary": {
            "no_training_performed": bool(args.dry_run or args.checkpoint.lower() != "none"),
            "evaluation_sequences": _seq_list(args.seq_list),
            "note": "KITTI odometry sequences 00-10 have GT poses; 11-21 are not used for loss because GT poses are unavailable.",
        },
        "settings": vars(args),
        "global_summary": global_summary,
        "sequences": sequences,
        "elapsed_sec": time.time() - started,
    }
    json_path = os.path.join(args.out_dir, "summary.json")
    csv_path = os.path.join(args.out_dir, "summary.csv")
    plot_path = os.path.join(args.out_dir, "summary_by_sequence.png")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    _write_csv(csv_path, sequences, global_summary)
    _write_summary_plot(plot_path, sequences)
    print(json.dumps({"summary_json": json_path, "summary_csv": csv_path, "summary_plot": plot_path, "global": global_summary}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
