"""VKITTI dense relative-pose Dataset with depth loading.

Extends KITTIRelPoseDataset logic:
  - VKITTI extrinsic is already w2c (no c2w→w2c inversion needed)
  - Loads dense GT depth from EXR (float32 m, sentinel=inf)
  - Applies nearest resize to match model input resolution
  - Returns depth_gt, valid_depth_mask, w2c_matrices per clip
"""
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from longstream.data.relpose import (
    KITTIRelPoseDataset,
    _load_image,
    _read_scene_camera,
    direct_image_files,
    fov_from_intrinsics,
    make_fixed_keyframes,
    relpose_targets_from_abs,
    read_list_file,
)


class VKITTIDenseRelPoseDataset(Dataset):
    """VKITTI dataset outputting RGB + dense GT depth + keyframe-relative pose targets.

    Output per clip:
        images:            [S, 3, H_in, W_in]
        rel_pose_enc:      [S, 9]   keyframe-relative target [t,q,fov_h,fov_w]
        depth_gt:           [S, H_in, W_in]  float32 m (sentinel=inf)
        valid_depth_mask:   [S, H_in, W_in]  bool (isfinite & >0)
        intrinsics:         [3, 3]   K matrix (adjusted for input resolution)
        w2c_matrices:       [S, 4, 4]  GT w2c extrinsics (for camera→world transform)
        keyframe_indices:   [S]
        is_keyframe:        [S]  bool
        frame_names:        [S]  str
    """

    def __init__(
        self,
        meta_root: str,
        seq_list: Optional[List[str]] = None,
        camera: str = "00",
        keyframe_stride: int = 10,
        clip_len: int = 20,
        clip_stride: Optional[int] = None,
        image_size: int = 112,
        load_images: bool = True,
    ):
        self.meta_root = os.path.abspath(meta_root)
        self.camera = str(camera)
        self.keyframe_stride = int(keyframe_stride)
        self.clip_len = int(clip_len)
        self.clip_stride = int(clip_stride or clip_len)
        self.image_size = int(image_size)
        self.load_images = bool(load_images)

        # Resolve scenes
        if seq_list:
            scenes = [str(s) for s in seq_list]
        else:
            roots_path = os.path.join(meta_root, "data_roots.txt")
            if os.path.exists(roots_path):
                scenes = read_list_file(roots_path)
            else:
                scenes = sorted(
                    d for d in os.listdir(meta_root)
                    if os.path.isdir(os.path.join(meta_root, d))
                )
        self.scenes = scenes

        # Pre-scan frames & cameras
        self._clip_meta: List[Dict] = []
        for scene in scenes:
            scene_root = os.path.join(meta_root, scene)
            img_dir = os.path.join(scene_root, "images", camera)
            dpt_dir = os.path.join(scene_root, "depths", camera)
            if not os.path.isdir(img_dir):
                print(f"[VKITTIDataset] SKIP {scene}: missing images/{camera}")
                continue
            has_depth = os.path.isdir(dpt_dir)

            # Load camera params
            try:
                extri, intri, img_sizes = _read_scene_camera(scene_root, camera)
            except Exception as e:
                print(f"[VKITTIDataset] SKIP {scene}: camera read error: {e}")
                continue

            frames = direct_image_files(img_dir)
            if not frames:
                print(f"[VKITTIDataset] SKIP {scene}: no images")
                continue

            # Build frame name → index map
            frame_stems = sorted(
                os.path.splitext(os.path.basename(f))[0] for f in frames
            )
            stem_to_idx = {s: i for i, s in enumerate(frame_stems)}
            S = len(frame_stems)

            # Compute clips
            clip_start = 0
            while clip_start + self.clip_len <= S:
                clip_end = clip_start + self.clip_len
                stems = frame_stems[clip_start:clip_end]

                # Check GT depth availability
                dpt_available = True
                if has_depth:
                    for s in stems:
                        if not os.path.exists(
                            os.path.join(dpt_dir, f"{s}.exr")
                        ):
                            dpt_available = False
                            break

                # Check GT pose availability
                cam_ok = all(s in extri for s in stems)
                if not cam_ok:
                    clip_start += self.clip_stride
                    continue

                self._clip_meta.append({
                    "scene": scene,
                    "scene_root": scene_root,
                    "clip_start": clip_start,
                    "stems": stems,
                    "has_depth": has_depth and dpt_available,
                    "extri": extri,
                    "intri": intri,
                    "img_sizes": img_sizes,
                })
                clip_start += self.clip_stride

        print(
            f"[VKITTIDataset] {len(self._clip_meta)} clips from "
            f"{len(self.scenes)} scene(s), camera={camera}"
        )

    def __len__(self):
        return len(self._clip_meta)

    def __getitem__(self, idx: int):
        meta = self._clip_meta[idx]
        stems = meta["stems"]
        S = len(stems)
        extri_dict = meta["extri"]
        intri_dict = meta["intri"]
        has_depth = meta["has_depth"]
        scene_root = meta["scene_root"]
        camera = self.camera

        # Load images
        images = None
        if self.load_images:
            img_dir = os.path.join(scene_root, "images", camera)
            imgs = []
            for s in stems:
                path = os.path.join(img_dir, f"{s}.jpg")
                if not os.path.exists(path):
                    path = os.path.join(img_dir, f"{s}.png")
                imgs.append(_load_image(path, self.image_size))
            images = torch.stack(imgs, dim=0)  # [S, 3, H_img, W_img]

        # Camera intrinsics (all frames share same K for VKITTI)
        K_ref = None
        for s in stems:
            if s in intri_dict:
                K_ref = intri_dict[s]
                break
        if K_ref is None:
            raise RuntimeError(f"No intrinsics for clip {idx}")

        # Build w2c poses [S, 4, 4] — VKITTI extri is already w2c
        w2c_list = []
        for s in stems:
            w2c_list.append(torch.from_numpy(extri_dict[s]).float())
        abs_w2c = torch.stack(w2c_list, dim=0)  # [S, 4, 4]

        # Keyframe assignment
        is_keyframe, keyframe_indices = make_fixed_keyframes(
            S, self.keyframe_stride
        )

        # Focal/FoV targets: absolute FoV from intrinsics (official pose_enc.py convention).
        # The released checkpoint outputs pred_fov ≈ 0; official decode has a near-zero
        # FoV fallback. focal_loss is diagnostic-only (focal_weight=0).
        intrinsics_t = torch.from_numpy(K_ref).float()  # [3,3]
        H_ref = float(meta["img_sizes"].get(stems[0], (375, 1242))[0])
        W_ref = float(meta["img_sizes"].get(stems[0], (375, 1242))[1])
        image_sizes_t = torch.tensor([[H_ref, W_ref]] * S, dtype=torch.float32)
        focal_values = fov_from_intrinsics(
            intrinsics_t.unsqueeze(0).repeat(S, 1, 1), image_sizes_t
        )  # [S, 2]

        # Relative pose target
        targets = relpose_targets_from_abs(abs_w2c, keyframe_indices, focal_values)
        rel_pose_enc = targets["rel_pose_enc"]  # [S, 9]

        # Adjust intrinsics for image_size resize
        if self.load_images and images is not None:
            H_img, W_img = images.shape[-2], images.shape[-1]
        else:
            H_img, W_img = int(H_ref), int(W_ref)
        scale_h = H_img / max(H_ref, 1e-12)
        scale_w = W_img / max(W_ref, 1e-12)
        K_out = K_ref.copy()
        K_out[0, 0] *= scale_w  # fx
        K_out[1, 1] *= scale_h  # fy
        K_out[0, 2] *= scale_w  # cx
        K_out[1, 2] *= scale_h  # cy
        K_out_t = torch.from_numpy(K_out).float()

        # Load depth GT
        depth_gt = None
        valid_mask = None
        if has_depth:
            dpt_dir = os.path.join(scene_root, "depths", camera)
            dpt_list = []
            mask_list = []
            for s in stems:
                dpt = self._load_depth_exr(
                    os.path.join(dpt_dir, f"{s}.exr"),
                    target_h=H_img if self.load_images else int(H_ref),
                    target_w=W_img if self.load_images else int(W_ref),
                )
                dpt_list.append(dpt)
                valid = torch.isfinite(dpt) & (dpt > 0.0)
                mask_list.append(valid)
            depth_gt = torch.stack(dpt_list, dim=0)  # [S, H, W]
            valid_mask = torch.stack(mask_list, dim=0)  # [S, H, W]

        return {
            "images": images,
            "rel_pose_enc": rel_pose_enc,
            "depth_gt": depth_gt,
            "valid_depth_mask": valid_mask,
            "intrinsics": K_out_t,
            "w2c_matrices": abs_w2c,
            "keyframe_indices": keyframe_indices,
            "is_keyframe": is_keyframe,
            "frame_names": stems,
            "has_depth": has_depth,
        }

    @staticmethod
    def _load_depth_exr(path: str, target_h: int, target_w: int) -> torch.Tensor:
        """Load EXR depth [H,W], nearest-resize to target resolution."""
        import cv2
        dpt = cv2.imread(
            path, cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH
        )
        if dpt is None:
            raise FileNotFoundError(f"Cannot read depth: {path}")
        dpt_t = torch.from_numpy(dpt.astype(np.float32))
        if dpt_t.ndim == 2:
            dpt_t = dpt_t.unsqueeze(0).unsqueeze(0)  # [1,1,H,W]
        elif dpt_t.ndim == 3:
            dpt_t = dpt_t.unsqueeze(0)
        h, w = dpt_t.shape[-2], dpt_t.shape[-1]
        if h != target_h or w != target_w:
            dpt_t = torch.nn.functional.interpolate(
                dpt_t,
                size=(target_h, target_w),
                mode="nearest",
            )
        return dpt_t.squeeze(0).squeeze(0)  # [H,W]
