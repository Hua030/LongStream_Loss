import os
import re
from glob import glob
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from longstream.utils.vendor.models.components.utils.rotation import mat_to_quat


_IMAGE_EXTS = ("*.png", "*.jpg", "*.jpeg")


# 读取一行一个条目的文本列表，例如 data_roots.txt 中的序列名。
def read_list_file(path: str) -> List[str]:
    with open(path, "r") as f:
        return [
            line.strip()
            for line in f.readlines()
            if line.strip() and not line.strip().startswith("#")
        ]


# 列出图像目录下的 png/jpg/jpeg 文件，并按文件名排序。
def direct_image_files(image_dir: str) -> List[str]:
    files: List[str] = []
    for pattern in _IMAGE_EXTS:
        files.extend(glob(os.path.join(image_dir, pattern)))
    return sorted(files)


# 根据固定 keyframe 间隔生成 keyframe mask 和每帧引用的 keyframe index。
# 例如 clip_len=8、stride=4 时，0 和 4 是 keyframe，
# 1-4 引用 0，5-7 引用 4。
def make_fixed_keyframes(
    sequence_length: int, stride: int, device: Optional[torch.device] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    stride = max(int(stride), 1)
    device = device or torch.device("cpu")
    is_keyframe = torch.zeros(sequence_length, dtype=torch.bool, device=device)
    keyframe_indices = torch.zeros(sequence_length, dtype=torch.long, device=device)
    is_keyframe[0] = True

    last_keyframe = 0
    for idx in range(1, sequence_length):
        keyframe_indices[idx] = last_keyframe
        if idx - last_keyframe >= stride:
            is_keyframe[idx] = True
            last_keyframe = idx
    return is_keyframe, keyframe_indices


# 从每帧 absolute world-to-camera pose 生成 keyframe-relative pose 矩阵。
# abs_w2c 中的 T_i 表示第 i 帧绝对 world-to-camera；
# keyframe_indices[i] 给出第 i 帧参考的 keyframe k；
# target 使用 LongStream keyframe-relative 形式：T_i<-k = T_i * inverse(T_k)。
def relative_w2c_from_abs(
    abs_w2c: torch.Tensor, keyframe_indices: torch.Tensor
) -> torch.Tensor:
    squeeze_batch = False
    if abs_w2c.ndim == 3:
        abs_w2c = abs_w2c.unsqueeze(0)
        squeeze_batch = True
    if keyframe_indices.ndim == 1:
        keyframe_indices = keyframe_indices.unsqueeze(0)
    if abs_w2c.ndim != 4 or abs_w2c.shape[-2:] != (4, 4):
        raise ValueError(f"Expected abs_w2c [...,4,4], got {tuple(abs_w2c.shape)}")
    if keyframe_indices.ndim != 2:
        raise ValueError(
            f"Expected keyframe_indices [B,S] or [S], got {tuple(keyframe_indices.shape)}"
        )

    B, S = abs_w2c.shape[:2]
    if keyframe_indices.shape != (B, S):
        raise ValueError(
            f"Pose/keyframe shape mismatch: {tuple(abs_w2c.shape)} vs "
            f"{tuple(keyframe_indices.shape)}"
        )

    batch_ids = torch.arange(B, device=abs_w2c.device)[:, None].expand(B, S)
    ref_w2c = abs_w2c[batch_ids, keyframe_indices.clamp(0, S - 1)]
    rel = abs_w2c @ torch.linalg.inv(ref_w2c)
    return rel[0] if squeeze_batch else rel


# 将 relative w2c 矩阵编码成 LongStream RelPoseHead 对齐的 9 维向量。
# 这里发生 rotation matrix -> quaternion 的转换：
# [R_rel, t_rel] -> [tx, ty, tz, qx, qy, qz, qw, fov_h, fov_w]。
def pose_enc_from_w2c(rel_w2c: torch.Tensor, focal_values=None) -> torch.Tensor:
    squeeze_batch = False
    if rel_w2c.ndim == 3:
        rel_w2c = rel_w2c.unsqueeze(0)
        squeeze_batch = True
    rel_t = rel_w2c[..., :3, 3]
    rel_q = mat_to_quat(rel_w2c[..., :3, :3].reshape(-1, 3, 3)).reshape(
        rel_w2c.shape[:-2] + (4,)
    )
    if focal_values is None:
        focal_values = torch.zeros(
            rel_t.shape[:-1] + (2,), dtype=rel_t.dtype, device=rel_t.device
        )
    else:
        focal_values = focal_values.to(dtype=rel_t.dtype, device=rel_t.device)
        if focal_values.ndim == rel_t.ndim - 1:
            focal_values = focal_values.unsqueeze(0)
    pose_enc = torch.cat([rel_t, rel_q, focal_values], dim=-1)
    return pose_enc[0] if squeeze_batch else pose_enc


# 根据 absolute w2c 和 keyframe_indices 一次性生成所有 relative pose targets。
# 返回矩阵形式 rel_w2c，也返回 loss/model 使用的 9 维 rel_pose_enc。
def relpose_targets_from_abs(
    abs_w2c: torch.Tensor, keyframe_indices: torch.Tensor, focal_values=None
) -> Dict[str, torch.Tensor]:
    rel_w2c = relative_w2c_from_abs(abs_w2c, keyframe_indices)
    rel_pose_enc = pose_enc_from_w2c(rel_w2c, focal_values=focal_values)
    return {
        "rel_w2c": rel_w2c,
        "rel_pose_enc": rel_pose_enc,
        "rel_t": rel_pose_enc[..., :3],
        "rel_q": rel_pose_enc[..., 3:7],
        "rel_f": rel_pose_enc[..., 7:9],
    }


def fov_from_intrinsics(
    intrinsics: torch.Tensor, image_sizes: Optional[torch.Tensor] = None
) -> torch.Tensor:
    if intrinsics.ndim != 3 or intrinsics.shape[-2:] != (3, 3):
        raise ValueError(f"Expected intrinsics [S,3,3], got {tuple(intrinsics.shape)}")
    if image_sizes is None:
        h = intrinsics[..., 1, 2] * 2.0
        w = intrinsics[..., 0, 2] * 2.0
    else:
        image_sizes = image_sizes.to(dtype=intrinsics.dtype, device=intrinsics.device)
        h = image_sizes[..., 0]
        w = image_sizes[..., 1]
    fy = intrinsics[..., 1, 1].clamp_min(1e-12)
    fx = intrinsics[..., 0, 0].clamp_min(1e-12)
    fov_h = 2.0 * torch.atan((h / 2.0) / fy)
    fov_w = 2.0 * torch.atan((w / 2.0) / fx)
    return torch.stack([fov_h, fov_w], dim=-1)


# 读取图像并转成 [3,H,W] float tensor；灰度/RGB 都统一成 RGB 三通道。
def _load_image(path: str, image_size: Optional[int]) -> torch.Tensor:
    img = Image.open(path).convert("RGB")
    if image_size is not None:
        w, h = img.size
        scale = float(image_size) / float(max(h, w))
        new_w = max(int(round(w * scale)), 1)
        new_h = max(int(round(h * scale)), 1)
        img = img.resize((new_w, new_h), Image.BILINEAR)
    data = torch.from_numpy(np.asarray(img, dtype=np.uint8).copy())
    return data.permute(2, 0, 1).float() / 255.0


# 从 OpenCV YAML 文本中解析 names 列表。
def _read_names_from_opencv_yml(text: str) -> List[str]:
    return re.findall(r'^\s*-\s+"([^"]+)"\s*$', text, flags=re.MULTILINE)


# 从 OpenCV YAML 文本中解析指定 key 对应的矩阵。
# 这里提供纯文本解析 fallback，避免只做几何测试时强依赖 cv2。
def _read_opencv_matrix_from_text(text: str, key: str) -> Optional[np.ndarray]:
    pattern = rf"^{re.escape(key)}:\s*!!opencv-matrix\s*\n(.*?)(?=^\S|\Z)"
    match = re.search(pattern, text, flags=re.MULTILINE | re.DOTALL)
    if match is None:
        return None
    block = match.group(1)
    rows_match = re.search(r"rows:\s*(\d+)", block)
    cols_match = re.search(r"cols:\s*(\d+)", block)
    data_match = re.search(r"data:\s*\[(.*?)\]", block, flags=re.DOTALL)
    if rows_match is None or cols_match is None or data_match is None:
        return None

    rows = int(rows_match.group(1))
    cols = int(cols_match.group(1))
    data_text = re.sub(r"([eE][+-])\s+", r"\1", data_match.group(1))
    values = [float(item.strip()) for item in data_text.split(",") if item.strip()]
    if len(values) != rows * cols:
        raise ValueError(
            f"OpenCV YAML matrix {key} expects {rows * cols} values, got {len(values)}"
        )
    return np.asarray(values, dtype=np.float64).reshape(rows, cols)


# 从 OpenCV YAML 文本中解析图像高度/宽度等整数标量。
def _read_scalar_from_text(text: str, key: str) -> Optional[int]:
    match = re.search(rf"^{re.escape(key)}:\s*([0-9]+)\s*$", text, flags=re.MULTILINE)
    return None if match is None else int(match.group(1))


# 读取 extri.yml/intri.yml，返回每帧外参、内参和图像尺寸。
# 优先使用原仓库的 read_opencv_camera_yml；如果环境缺 cv2，则使用纯文本 fallback。
def _read_opencv_camera_yml_pure(extri_path: str, intri_path: Optional[str] = None):
    if not os.path.exists(extri_path):
        return {}, {}, {}
    with open(extri_path, "r") as f:
        extri_text = f.read()
    names = _read_names_from_opencv_yml(extri_text)

    extri = {}
    for name in names:
        rot = _read_opencv_matrix_from_text(extri_text, f"Rot_{name}")
        t = _read_opencv_matrix_from_text(extri_text, f"T_{name}")
        if rot is None or t is None:
            continue
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = rot
        mat[:3, 3] = t.reshape(3)
        extri[name] = mat

    intri = {}
    image_sizes = {}
    if intri_path is not None and os.path.exists(intri_path):
        with open(intri_path, "r") as f:
            intri_text = f.read()
        for name in names:
            K = _read_opencv_matrix_from_text(intri_text, f"K_{name}")
            if K is None:
                continue
            intri[name] = K
            h = _read_scalar_from_text(intri_text, f"H_{name}")
            w = _read_scalar_from_text(intri_text, f"W_{name}")
            if h is not None and w is not None:
                image_sizes[name] = (h, w)

    return extri, intri, image_sizes


# 读取某个 scene/camera 的相机文件，并缓存给 Dataset 使用。
def _read_scene_camera(scene_root: str, camera: str):
    cam_dir = os.path.join(scene_root, "cameras", camera)
    extri_path = os.path.join(cam_dir, "extri.yml")
    intri_path = os.path.join(cam_dir, "intri.yml")
    try:
        from longstream.eval.io import read_opencv_camera_yml

        extri, intri, image_sizes = read_opencv_camera_yml(extri_path, intri_path)
    except ModuleNotFoundError as exc:
        if exc.name != "cv2":
            raise
        extri, intri, image_sizes = _read_opencv_camera_yml_pure(
            extri_path, intri_path
        )
    if not extri:
        raise FileNotFoundError(f"Missing camera extrinsics: {extri_path}")
    return extri, intri, image_sizes


# KITTI relative pose 数据集。
# 它读取已经转换成 LongStream generalizable 格式的 KITTI 数据，
# 按 clip 切分序列，并为每个 clip 生成 keyframe-relative pose target。
class KITTIRelPoseDataset(Dataset):
    # 初始化数据集路径、序列列表、相机、clip 参数和 keyframe 参数。
    def __init__(
        self,
        meta_root: str,
        seq_list: Optional[List[str]] = None,
        camera: str = "02",
        keyframe_stride: int = 8,
        clip_len: Optional[int] = None,
        clip_stride: Optional[int] = None,
        image_size: Optional[int] = 518,
        load_images: bool = True,
    ):
        self.meta_root = os.path.abspath(meta_root)
        self.camera = str(camera)
        self.keyframe_stride = int(keyframe_stride)
        self.clip_len = clip_len if clip_len is None else int(clip_len)
        self.clip_stride = int(clip_stride or clip_len or 1)
        self.image_size = image_size if image_size is None else int(image_size)
        self.load_images = bool(load_images)
        self._camera_cache = {}

        if seq_list is None:
            roots_file = os.path.join(self.meta_root, "data_roots.txt")
            if os.path.exists(roots_file):
                seq_list = read_list_file(roots_file)
            else:
                seq_list = sorted(
                    name
                    for name in os.listdir(self.meta_root)
                    if os.path.isdir(os.path.join(self.meta_root, name, "images"))
                )
        self.seq_list = list(seq_list)
        self.index = self._build_index()

    # 返回某个 sequence/camera 的图像目录。
    def _image_dir(self, seq: str) -> str:
        return os.path.join(self.meta_root, seq, "images", self.camera)

    # 建立 clip 索引表；每个元素是 (sequence, start_frame, end_frame)。
    # 如果 clip_len=None，则一个 sequence 作为一个长 clip；
    # 否则按 clip_stride 滑窗切成多个固定长度 clips。
    def _build_index(self):
        index = []
        for seq in self.seq_list:
            image_paths = direct_image_files(self._image_dir(seq))
            if not image_paths:
                continue
            if self.clip_len is None:
                index.append((seq, 0, len(image_paths)))
                continue
            if len(image_paths) < self.clip_len:
                continue
            for start in range(0, len(image_paths) - self.clip_len + 1, self.clip_stride):
                index.append((seq, start, start + self.clip_len))
        return index

    # 返回可评估 clips 的数量。
    def __len__(self):
        return len(self.index)

    # 读取一个 clip，返回图像、absolute pose、intrinsics、keyframe 信息和 relative targets。
    # 这是 loss 评估的主要数据入口。
    def __getitem__(self, idx: int):
        seq, start, end = self.index[idx]
        scene_root = os.path.join(self.meta_root, seq)
        image_paths = direct_image_files(self._image_dir(seq))[start:end]
        stems = [os.path.splitext(os.path.basename(p))[0] for p in image_paths]

        cache_key = (scene_root, self.camera)
        if cache_key not in self._camera_cache:
            self._camera_cache[cache_key] = _read_scene_camera(scene_root, self.camera)
        extri, intri, image_sizes = self._camera_cache[cache_key]
        missing = [stem for stem in stems if stem not in extri]
        if missing:
            raise KeyError(f"Missing extrinsics for {seq}/{self.camera}: {missing[:3]}")

        abs_w2c = torch.stack(
            [
                torch.from_numpy(extri[stem]).to(dtype=torch.float32)
                for stem in stems
            ],
            dim=0,
        )
        intrinsics = torch.stack(
            [
                torch.from_numpy(intri[stem]).to(dtype=torch.float32)
                if stem in intri
                else torch.eye(3, dtype=torch.float32)
                for stem in stems
            ],
            dim=0,
        )
        sizes = []
        for stem, path in zip(stems, image_paths):
            if stem in image_sizes:
                sizes.append(image_sizes[stem])
            else:
                with Image.open(path) as img:
                    w, h = img.size
                sizes.append((h, w))
        image_sizes_tensor = torch.tensor(sizes, dtype=torch.float32)

        is_keyframe, keyframe_indices = make_fixed_keyframes(
            len(image_paths), self.keyframe_stride
        )
        # Focal/FoV targets: absolute FoV from intrinsics (official pose_enc.py convention).
        # The released checkpoint outputs pred_fov ≈ 0; official decode has a near-zero
        # FoV fallback in pose_encoding_to_extri_intri. focal_loss is diagnostic-only
        # (focal_weight=0); it records |pred_fov=0 - target_abs_fov| ≈ 1.94, which
        # reflects checkpoint behaviour, not model error.
        focal_values = fov_from_intrinsics(intrinsics, image_sizes_tensor)
        targets = relpose_targets_from_abs(
            abs_w2c, keyframe_indices, focal_values=focal_values
        )
        valid = torch.ones(len(image_paths), dtype=torch.bool)
        valid[0] = False

        sample = {
            "sequence": seq,
            "camera": self.camera,
            "image_paths": image_paths,
            "frame_names": stems,
            "abs_w2c": abs_w2c,
            "intrinsics": intrinsics,
            "image_sizes": image_sizes_tensor,
            "is_keyframe": is_keyframe,
            "keyframe_indices": keyframe_indices,
            "valid": valid,
        }
        sample.update(targets)
        if self.load_images:
            sample["images"] = torch.stack(
                [_load_image(path, self.image_size) for path in image_paths], dim=0
            )
        return sample
