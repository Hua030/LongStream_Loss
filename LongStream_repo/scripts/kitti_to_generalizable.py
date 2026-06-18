import argparse
import os
import shutil
from glob import glob

import cv2
import numpy as np


# 读取一行一个条目的列表文件，例如 data_roots.txt。
def _read_list(path: str):
    with open(path, "r") as f:
        return [
            ln.strip()
            for ln in f.readlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]


# 写出一行一个条目的列表文件，例如转换后的 data_roots.txt。
def _write_list(path: str, lines):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for ln in lines:
            f.write(f"{ln}\n")


# 确保目录存在。
def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


# 根据参数选择复制文件或创建符号链接，避免重复整理图像逻辑。
def _link_or_copy(src: str, dst: str, copy: bool):
    if os.path.exists(dst):
        return
    if copy:
        shutil.copy2(src, dst)
    else:
        os.symlink(src, dst)


# 将某个 KITTI camera 图像目录复制/链接到 generalizable images/<camera>/。
def _link_tree(src_dir: str, dst_dir: str, copy: bool):
    _ensure_dir(dst_dir)
    files = sorted(glob(os.path.join(src_dir, "*")))
    for p in files:
        if os.path.isdir(p):
            continue
        _link_or_copy(p, os.path.join(dst_dir, os.path.basename(p)), copy=copy)


# 读取 KITTI sequences/<seq>/calib.txt。
# 返回 P0/P1/P2/P3 等投影矩阵的一维数组表示。
def _read_kitti_calib(path: str):
    calib = {}
    if not os.path.exists(path):
        return calib
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or ":" not in line:
                continue
            key, value = line.split(":", 1)
            vals = [float(x) for x in value.split()]
            calib[key] = np.asarray(vals, dtype=np.float64)
    return calib


# 读取 KITTI poses/<seq>.txt。
# 每行 12 个数先还原成 3x4，再补成 4x4 齐次矩阵。
def _read_kitti_poses(path: str):
    poses = []
    if not os.path.exists(path):
        return poses
    with open(path, "r") as f:
        for line in f:
            vals = [float(x) for x in line.strip().split()]
            if len(vals) != 12:
                continue
            mat = np.eye(4, dtype=np.float64)
            mat[:3, :4] = np.asarray(vals, dtype=np.float64).reshape(3, 4)
            poses.append(mat)
    return poses


# 将 camera id 映射成 KITTI calib 中的 P key，例如 "02" -> "P2"。
def _camera_key(camera_id: str) -> str:
    digits = "".join(ch for ch in str(camera_id) if ch.isdigit())
    if not digits:
        raise ValueError(f"Invalid KITTI camera id: {camera_id}")
    return f"P{int(digits)}"


# 从 KITTI 投影矩阵 P 中取左上角 3x3，作为相机内参 K。
def _intrinsic_from_projection(calib, camera_id: str):
    key = _camera_key(camera_id)
    if key not in calib:
        return None
    proj = calib[key].reshape(3, 4)
    return proj[:3, :3].copy()


# 读取第一张图像，得到图像高度和宽度，用于写 intri.yml。
def _image_size(image_dir: str):
    files = sorted(glob(os.path.join(image_dir, "*.png")))
    if not files:
        files = sorted(glob(os.path.join(image_dir, "*.jpg")))
    if not files:
        files = sorted(glob(os.path.join(image_dir, "*.jpeg")))
    if not files:
        return None
    img = cv2.imread(files[0], cv2.IMREAD_COLOR)
    if img is None:
        return None
    return int(img.shape[0]), int(img.shape[1])


# 向 OpenCV FileStorage 写矩阵，统一转成 float64。
def _write_matrix(fs, name: str, mat):
    fs.write(name, np.asarray(mat, dtype=np.float64))


# 写 LongStream generalizable 格式的 extri.yml 和 intri.yml。
# extri.yml 保存每帧 w2c 的 Rot/T；
# intri.yml 保存每帧 K/H/W。
def _write_camera_yml(camera_dir: str, frame_names, w2c_list, K, image_hw=None):
    _ensure_dir(camera_dir)
    extri_path = os.path.join(camera_dir, "extri.yml")
    intri_path = os.path.join(camera_dir, "intri.yml")

    fs = cv2.FileStorage(extri_path, cv2.FILE_STORAGE_WRITE)
    fs.startWriteStruct("names", cv2.FileNode_SEQ)
    for name in frame_names:
        fs.write("", str(name))
    fs.endWriteStruct()
    for name, w2c in zip(frame_names, w2c_list):
        _write_matrix(fs, f"Rot_{name}", w2c[:3, :3])
        _write_matrix(fs, f"T_{name}", w2c[:3, 3].reshape(3, 1))
    fs.release()

    fs = cv2.FileStorage(intri_path, cv2.FILE_STORAGE_WRITE)
    for name in frame_names:
        _write_matrix(fs, f"K_{name}", K)
        if image_hw is not None:
            h, w = image_hw
            fs.write(f"H_{name}", int(h))
            fs.write(f"W_{name}", int(w))
    fs.release()


# 如果 KITTI pose/calib/images 都存在，就为指定 sequence/camera 写相机 GT 文件。
# KITTI odometry pose 通常按 c2w 理解，默认会 inverse 成本实验使用的 w2c。
def _write_kitti_camera_if_available(
    src_root: str,
    seq_dir: str,
    dst_scene: str,
    seq: str,
    image_dir: str,
    camera_id: str,
    pose_root: str | None,
    pose_convention: str,
):
    pose_root = _resolve_pose_root(src_root, pose_root)
    pose_path = os.path.join(pose_root, f"{seq}.txt")
    calib_path = os.path.join(seq_dir, "calib.txt")

    poses = _read_kitti_poses(pose_path)
    calib = _read_kitti_calib(calib_path)
    K = _intrinsic_from_projection(calib, camera_id)
    if not poses or K is None:
        return False

    image_paths = sorted(glob(os.path.join(image_dir, "*.png")))
    if not image_paths:
        image_paths = sorted(glob(os.path.join(image_dir, "*.jpg")))
    if not image_paths:
        image_paths = sorted(glob(os.path.join(image_dir, "*.jpeg")))
    if not image_paths:
        return False

    n = min(len(image_paths), len(poses))
    frame_names = [os.path.splitext(os.path.basename(p))[0] for p in image_paths[:n]]
    if pose_convention == "c2w":
        w2c_list = [np.linalg.inv(p) for p in poses[:n]]
    elif pose_convention == "w2c":
        w2c_list = poses[:n]
    else:
        raise ValueError("--pose-convention must be c2w or w2c")

    camera_dir = os.path.join(dst_scene, "cameras", camera_id)
    _write_camera_yml(
        camera_dir,
        frame_names=frame_names,
        w2c_list=w2c_list,
        K=K,
        image_hw=_image_size(image_dir),
    )
    return True


# 判断输入是否已经是 generalizable meta root。
def _is_generalizable_meta_root(path: str) -> bool:
    return os.path.isdir(path) and os.path.isdir(os.path.join(path, "00", "images"))


# 判断输入是否是 KITTI odometry sequences root。
def _is_kitti_sequences_root(path: str) -> bool:
    if not os.path.isdir(path):
        return False

    if os.path.isdir(os.path.join(path, "sequences")):
        return True
    return os.path.isdir(os.path.join(path, "00")) and (
        os.path.isdir(os.path.join(path, "00", "image_2"))
        or os.path.isdir(os.path.join(path, "00", "image_02"))
    )


# 兼容 <root>/sequences/<seq> 和 <root>/<seq> 两种 KITTI 目录结构。
def _resolve_kitti_seq_dir(sequences_root: str, seq: str) -> str:
    if os.path.isdir(os.path.join(sequences_root, "sequences")):
        return os.path.join(sequences_root, "sequences", seq)
    return os.path.join(sequences_root, seq)


# 自动寻找 poses 目录；默认优先 <src>/poses，其次 <src parent>/poses。
def _resolve_pose_root(src_root: str, pose_root: str | None):
    if pose_root:
        return pose_root
    candidates = [
        os.path.join(src_root, "poses"),
        os.path.join(os.path.dirname(src_root), "poses"),
    ]
    for candidate in candidates:
        if os.path.isdir(candidate):
            return candidate
    return candidates[0]


# 扫描某个 sequence 中实际存在的 KITTI camera 图像目录。
# 同时兼容 image_2/image_02、image_0/image_00 等命名。
def _available_image_cameras(seq_dir: str):
    candidates = [
        ("02", ["image_2", "image_02"]),
        ("03", ["image_3", "image_03"]),
        ("00", ["image_0", "image_00"]),
        ("01", ["image_1", "image_01"]),
    ]
    found = []
    for camera_id, names in candidates:
        for name in names:
            image_dir = os.path.join(seq_dir, name)
            if os.path.isdir(image_dir):
                found.append((camera_id, image_dir))
                break
    return found


# 命令行入口：支持 generalizable->generalizable 子集复制，
# 也支持 KITTI odometry 官方格式 -> LongStream generalizable 格式转换。
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--src",
        required=True,
        help="KITTI source: generalizable meta_root OR KITTI odometry sequences root.",
    )
    parser.add_argument(
        "--out", required=True, help="Output meta_root in GeneralizableDataset format."
    )
    parser.add_argument(
        "--seqs",
        default=None,
        help="Comma-separated seq ids (e.g. 00,01,02). Default: use data_roots.txt or scan dirs.",
    )
    parser.add_argument(
        "--copy", action="store_true", help="Copy files instead of symlinking."
    )
    parser.add_argument(
        "--pose-root",
        default=None,
        help="KITTI odometry pose directory. Default: <src>/poses.",
    )
    parser.add_argument(
        "--pose-convention",
        default="c2w",
        choices=["c2w", "w2c"],
        help="Convention of KITTI pose txt rows. Odometry poses are normally c2w.",
    )
    parser.add_argument(
        "--camera-id",
        default=None,
        help="Camera id used for GT camera files. Default: first available camera.",
    )
    parser.add_argument(
        "--no-cameras",
        action="store_true",
        help="Only organize images; do not write intri.yml/extri.yml.",
    )
    parser.add_argument(
        "--only-selected-camera-images",
        action="store_true",
        help="Only organize images for --camera-id instead of all available KITTI cameras.",
    )
    args = parser.parse_args()

    src = os.path.abspath(args.src)
    out = os.path.abspath(args.out)
    copy = bool(args.copy)

    if not os.path.isdir(src):
        raise FileNotFoundError(src)
    _ensure_dir(out)

    if _is_generalizable_meta_root(src):
        roots_file = os.path.join(src, "data_roots.txt")
        seqs = (
            _read_list(roots_file)
            if os.path.exists(roots_file)
            else sorted(
                [
                    d
                    for d in os.listdir(src)
                    if os.path.isdir(os.path.join(src, d, "images"))
                ]
            )
        )
        if args.seqs:
            seqs = [s for s in args.seqs.split(",") if s]
        for seq in seqs:
            src_scene = os.path.join(src, seq)
            dst_scene = os.path.join(out, seq)
            _ensure_dir(dst_scene)
            for sub in ["images", "cameras", "depths", "masks", "vis_depths"]:
                sp = os.path.join(src_scene, sub)
                if not os.path.exists(sp):
                    continue
                dp = os.path.join(dst_scene, sub)
                if os.path.isdir(sp):
                    if copy:
                        shutil.copytree(sp, dp, dirs_exist_ok=True)
                    else:
                        if not os.path.exists(dp):
                            os.symlink(sp, dp)
                else:
                    _link_or_copy(sp, dp, copy=copy)
        _write_list(os.path.join(out, "data_roots.txt"), seqs)
        return

    if not _is_kitti_sequences_root(src):
        raise RuntimeError("Unsupported KITTI source layout.")

    if args.seqs:
        seqs = [s for s in args.seqs.split(",") if s]
    else:
        sequences_root = (
            os.path.join(src, "sequences")
            if os.path.isdir(os.path.join(src, "sequences"))
            else src
        )
        seqs = sorted(
            [
                d
                for d in os.listdir(sequences_root)
                if os.path.isdir(os.path.join(sequences_root, d))
            ]
        )

    for seq in seqs:
        seq_dir = _resolve_kitti_seq_dir(src, seq)
        if not os.path.isdir(seq_dir):
            continue

        image_cameras = _available_image_cameras(seq_dir)

        dst_scene = os.path.join(out, seq)
        target_camera = args.camera_id
        if target_camera is None and image_cameras:
            target_camera = image_cameras[0][0]
        target_image_dir = None
        for camera_id, image_dir in image_cameras:
            if camera_id == target_camera:
                target_image_dir = image_dir
                break

        cameras_to_write = image_cameras
        if args.only_selected_camera_images and target_camera is not None:
            cameras_to_write = [
                (camera_id, image_dir)
                for camera_id, image_dir in image_cameras
                if camera_id == target_camera
            ]
        for camera_id, image_dir in cameras_to_write:
            _link_tree(image_dir, os.path.join(dst_scene, "images", camera_id), copy=copy)

        if not args.no_cameras and target_camera is not None and target_image_dir:
            wrote = _write_kitti_camera_if_available(
                src_root=src,
                seq_dir=seq_dir,
                dst_scene=dst_scene,
                seq=seq,
                image_dir=target_image_dir,
                camera_id=target_camera,
                pose_root=args.pose_root,
                pose_convention=args.pose_convention,
            )
            if not wrote:
                print(
                    f"[kitti_to_generalizable] camera GT skipped for {seq}: "
                    "missing poses/calib/images",
                    flush=True,
                )

    _write_list(os.path.join(out, "data_roots.txt"), seqs)


if __name__ == "__main__":
    main()
