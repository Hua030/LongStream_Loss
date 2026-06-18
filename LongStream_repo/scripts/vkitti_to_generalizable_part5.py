"""
Part 5: VKITTI 2.0.3 → LongStream generalizable format conversion.

Adapted from official vkitti2_to_generalizable.py.
Changes from official:
  1. Three separate roots (--rgb_root, --depth_root, --textgt_root)
  2. ln -sfn → shutil.copy2 (Windows, no admin for symlink)
  3. --variants filter (default: clone only)
  4. Sentinel depth → inf (depth_png >= 65500 → np.inf)
  5. sequential=True when num_workers <= 1
  6. Writes data_roots.txt

All camera parsing (w2c from extrinsic.txt, K from intrinsic.txt)
and output format (EXR depth, YML cameras) are identical to official.
"""
import os
os.environ['OPENCV_IO_ENABLE_OPENEXR'] = '1'  # enable EXR codec on Windows
import shutil
import argparse
import numpy as np
from tqdm import tqdm

from easyvolcap.utils.console_utils import *
from easyvolcap.utils.base_utils import dotdict
from easyvolcap.utils.data_utils import save_image
from easyvolcap.utils.parallel_utils import parallel_execution
from easyvolcap.utils.easy_utils import write_camera

# Patterns relative to {rgb_root}/{scene}/ and {depth_root}/{scene}/
IMG_PATTERN_0 = 'frames/rgb/Camera_0/rgb_{frame:05d}.jpg'
IMG_PATTERN_1 = 'frames/rgb/Camera_1/rgb_{frame:05d}.jpg'
DPT_PATTERN_0 = 'frames/depth/Camera_0/depth_{frame:05d}.png'
DPT_PATTERN_1 = 'frames/depth/Camera_1/depth_{frame:05d}.png'

IMG_DIR = 'images'
DPT_DIR = 'depths'
CAM_DIR = 'cameras'


def main():
    parser = argparse.ArgumentParser(
        description="Part5: Convert VKITTI 2.0.3 to LongStream generalizable format"
    )
    parser.add_argument("--rgb_root", required=True,
                        help="Path to vkitti_2.0.3_rgb")
    parser.add_argument("--depth_root", required=True,
                        help="Path to vkitti_2.0.3_depth")
    parser.add_argument("--textgt_root", required=True,
                        help="Path to vkitti_2.0.3_textgt")
    parser.add_argument("--easyvolcap_root", default="data/vkitti_longstream",
                        help="Output root for generalizable format")
    parser.add_argument("--scenes", nargs='+', default=[],
                        help="Scene names (e.g. Scene01 Scene02)")
    parser.add_argument("--variants", nargs='+', default=["clone"],
                        help="Variant names to include (default: clone)")
    parser.add_argument("--num_workers", type=int, default=1,
                        help="Number of parallel workers")
    args = parser.parse_args()

    rgb_root = args.rgb_root
    depth_root = args.depth_root
    textgt_root = args.textgt_root
    out_root = args.easyvolcap_root
    variants = set(args.variants)

    # Discover scenes
    if args.scenes:
        scene_names = args.scenes
    else:
        scene_names = sorted([
            f for f in os.listdir(rgb_root)
            if os.path.isdir(os.path.join(rgb_root, f))
        ])

    # Discover sub-scenes (scene/variant), filtered by --variants
    subscenes = []
    for sc in scene_names:
        sc_path = os.path.join(rgb_root, sc)
        if not os.path.isdir(sc_path):
            log(red(f"Scene directory not found: {sc_path}"))
            continue
        for var in sorted(os.listdir(sc_path)):
            var_path = os.path.join(sc_path, var)
            if os.path.isdir(var_path) and var in variants:
                subscenes.append(os.path.join(sc, var))

    if not subscenes:
        log(red("No matching scenes/variants found. Check --scenes, --variants, and --rgb_root."))
        return

    log(yellow(f"Found {len(subscenes)} sub-scene(s): {subscenes}"))

    def process_scene(scene):
        """scene is like 'Scene01/clone'"""
        rgb_src = os.path.join(rgb_root, scene)
        depth_src = os.path.join(depth_root, scene)
        textgt_src = os.path.join(textgt_root, scene)
        tar_root = os.path.join(out_root, scene)

        # Verify required files exist
        intri_path = os.path.join(textgt_src, 'intrinsic.txt')
        extri_path = os.path.join(textgt_src, 'extrinsic.txt')
        img_dir_0 = os.path.join(rgb_src, os.path.dirname(IMG_PATTERN_0))
        img_dir_1 = os.path.join(rgb_src, os.path.dirname(IMG_PATTERN_1))
        dpt_dir_0 = os.path.join(depth_src, os.path.dirname(DPT_PATTERN_0))
        dpt_dir_1 = os.path.join(depth_src, os.path.dirname(DPT_PATTERN_1))

        for p, label in [(intri_path, 'intrinsic.txt'),
                         (extri_path, 'extrinsic.txt'),
                         (img_dir_0, 'rgb/Camera_0'),
                         (img_dir_1, 'rgb/Camera_1'),
                         (dpt_dir_0, 'depth/Camera_0'),
                         (dpt_dir_1, 'depth/Camera_1')]:
            if not os.path.exists(p):
                log(red(f"Missing {label} in {scene}: {p}"))
                return

        # Load GT text data
        ixts = np.loadtxt(intri_path, skiprows=1)
        exts = np.loadtxt(extri_path, skiprows=1)

        # Verify frame consistency
        n_img0 = len([f for f in os.listdir(img_dir_0) if f.endswith('.jpg')])
        n_img1 = len([f for f in os.listdir(img_dir_1) if f.endswith('.jpg')])
        n_dpt0 = len([f for f in os.listdir(dpt_dir_0) if f.endswith('.png')])
        n_dpt1 = len([f for f in os.listdir(dpt_dir_1) if f.endswith('.png')])

        if not (len(ixts) // 2 == len(exts) // 2 == n_img0 == n_img1 == n_dpt0 == n_dpt1):
            log(red(f"Frame count mismatch in {scene}: "
                    f"ixt={len(ixts)//2} ext={len(exts)//2} "
                    f"img0={n_img0} img1={n_img1} dpt0={n_dpt0} dpt1={n_dpt1}"))
            return

        n_frames = n_img0
        camera0 = dotdict()
        camera1 = dotdict()
        sentinel_count = 0
        total_pixels = 0

        def process_view(sidx, tidx):
            nonlocal sentinel_count, total_pixels

            # Intrinsics
            K0 = np.eye(3)
            K0[0, 0], K0[1, 1], K0[0, 2], K0[1, 2] = ixts[tidx * 2 + 0][2:]
            K1 = np.eye(3)
            K1[0, 0], K1[1, 1], K1[0, 2], K1[1, 2] = ixts[tidx * 2 + 1][2:]

            # Extrinsics (w2c, confirmed by official code)
            w2c0 = exts[tidx * 2 + 0][2:].reshape(4, 4)
            w2c1 = exts[tidx * 2 + 1][2:].reshape(4, 4)

            # Depth (PNG uint16 cm → float32 m, sentinel → inf)
            dpt0_png = cv2.imread(
                os.path.join(depth_src, DPT_PATTERN_0.format(frame=sidx)),
                cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH
            )
            dpt1_png = cv2.imread(
                os.path.join(depth_src, DPT_PATTERN_1.format(frame=sidx)),
                cv2.IMREAD_ANYCOLOR | cv2.IMREAD_ANYDEPTH
            )

            # Sentinel handling: uint16 >= 65500 → inf after division
            sentinel_count += int((dpt0_png >= 65500).sum())
            sentinel_count += int((dpt1_png >= 65500).sum())
            total_pixels += dpt0_png.size + dpt1_png.size

            dpt0 = dpt0_png.astype(np.float32) / 100.0
            dpt1 = dpt1_png.astype(np.float32) / 100.0
            dpt0[dpt0_png >= 65500] = np.inf
            dpt1[dpt1_png >= 65500] = np.inf

            # Camera params
            cam0 = dotdict()
            cam0.H, cam0.W = dpt0.shape[0], dpt0.shape[1]
            cam0.K = K0
            cam0.R = w2c0[:3, :3]
            cam0.T = w2c0[:3, 3:]
            cam0.D = np.zeros((1, 5), dtype=np.float32)
            camera0[f'{tidx:05d}'] = cam0

            cam1 = dotdict()
            cam1.H, cam1.W = dpt1.shape[0], dpt1.shape[1]
            cam1.K = K1
            cam1.R = w2c1[:3, :3]
            cam1.T = w2c1[:3, 3:]
            cam1.D = np.zeros((1, 5), dtype=np.float32)
            camera1[f'{tidx:05d}'] = cam1

            # RGB: copy (not symlink — Windows)
            img0_dst = os.path.join(tar_root, IMG_DIR, '00', f'{tidx:05d}.jpg')
            if not os.path.exists(img0_dst):
                os.makedirs(os.path.dirname(img0_dst), exist_ok=True)
                shutil.copy2(
                    os.path.join(rgb_src, IMG_PATTERN_0.format(frame=sidx)),
                    img0_dst
                )
            img1_dst = os.path.join(tar_root, IMG_DIR, '01', f'{tidx:05d}.jpg')
            if not os.path.exists(img1_dst):
                os.makedirs(os.path.dirname(img1_dst), exist_ok=True)
                shutil.copy2(
                    os.path.join(rgb_src, IMG_PATTERN_1.format(frame=sidx)),
                    img1_dst
                )

            # Depth EXR
            dpt0_dst = os.path.join(tar_root, DPT_DIR, '00', f'{tidx:05d}.exr')
            if not os.path.exists(dpt0_dst):
                os.makedirs(os.path.dirname(dpt0_dst), exist_ok=True)
                save_image(dpt0_dst, dpt0)
            dpt1_dst = os.path.join(tar_root, DPT_DIR, '01', f'{tidx:05d}.exr')
            if not os.path.exists(dpt1_dst):
                os.makedirs(os.path.dirname(dpt1_dst), exist_ok=True)
                save_image(dpt1_dst, dpt1)

        # Find frame indices
        inds = [
            int(f[-9:-4]) for f in sorted(os.listdir(img_dir_0))
            if f.endswith('.jpg')
        ]

        # Process frames
        parallel_execution(
            inds,
            list(range(len(inds))),
            action=process_view,
            sequential=(args.num_workers <= 1),
            num_workers=args.num_workers,
            print_progress=True,
        )

        # Write camera YMLs
        write_camera(camera0, os.path.join(tar_root, CAM_DIR, '00'))
        write_camera(camera1, os.path.join(tar_root, CAM_DIR, '01'))

        # Log
        sentinel_pct = 100 * sentinel_count / max(total_pixels, 1)
        log(green(
            f"Done {cyan(scene)}: {n_frames:04d} frames, "
            f"sentinel={sentinel_pct:.1f}% pixels → inf"
        ))

    # Process all sub-scenes
    for subscene in subscenes:
        process_scene(subscene)

    # Write data_roots.txt
    roots_path = os.path.join(out_root, 'data_roots.txt')
    with open(roots_path, 'w', encoding='utf-8') as f:
        for s in subscenes:
            f.write(f"{s}\n")
    log(green(f"Wrote {len(subscenes)} entries to {roots_path}"))

    log(green("Part 5 conversion complete."))


if __name__ == "__main__":
    import cv2
    main()
