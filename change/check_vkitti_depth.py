"""临时脚本：检查 VKITTI depth 格式、pose 格式、数据规模"""
import numpy as np
from PIL import Image
import os

# === depth 格式 ===
depth_path = r'E:\Study\LongStream\data\vkitti\vkitti_2.0.3_depth\Scene01\clone\frames\depth\Camera_0\depth_00000.png'
depth = np.array(Image.open(depth_path))
print("=== DEPTH PNG ===")
print(f"Shape: {depth.shape}")
print(f"Dtype: {depth.dtype}")
print(f"Min: {depth.min()}, Max: {depth.max()}")
print(f"Mean: {depth.mean():.2f}")
# VKITTI depth PNG 是 uint16，实际深度 = pixel_value / 100.0（厘米 → 米）
print(f"If /100.0: min={depth.min()/100:.2f}m, max={depth.max()/100:.2f}m")

# === rgb 格式 ===
rgb_path = r'E:\Study\LongStream\data\vkitti\vkitti_2.0.3_rgb\Scene01\clone\frames\rgb\Camera_0\rgb_00000.jpg'
rgb = np.array(Image.open(rgb_path))
print(f"\n=== RGB JPG ===")
print(f"Shape: {rgb.shape}, Dtype: {rgb.dtype}")

# === 读 pose.txt: 每行 12 个数字 = 3x4 c2w matrix ===
pose_path = r'E:\Study\LongStream\data\vkitti\vkitti_2.0.3_textgt\Scene01\clone\pose.txt'
poses = []
with open(pose_path, 'r') as f:
    for line_no, line in enumerate(f):
        vals = [x for x in line.strip().split()]
        if len(vals) < 12:
            continue
        try:
            nums = [float(x) for x in vals[:12]]
        except ValueError:
            continue  # skip header lines like "frame cameraID r1,1 ..."
        mat = np.array(nums).reshape(3, 4)
        T = np.eye(4)
        T[:3, :4] = mat
        poses.append(T)
poses = np.array(poses)
print(f"\n=== POSE.TXT ===")
print(f"Frames: {len(poses)}, Shape: {poses.shape}")
print(f"Is c2w? First frame camera center: {-poses[0,:3,:3].T @ poses[0,:3,3]}")

# === 读 extrinsic.txt: frame cameraID r11 r12 r13 t1 r21 r22 r23 t2 r31 r32 r33 t3 ===
ext_path = r'E:\Study\LongStream\data\vkitti\vkitti_2.0.3_textgt\Scene01\clone\extrinsic.txt'
ext_data = {}
with open(ext_path, 'r') as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) < 14:
            continue
        if parts[0] == 'frame':
            continue
        frame = int(parts[0])
        cam = int(parts[1])
        vals = [float(x) for x in parts[2:]]
        mat = np.array(vals).reshape(4, 4)
        ext_data[(frame, cam)] = mat
print(f"\n=== EXTRINSIC.TXT ===")
print(f"Frame-Camera pairs: {len(ext_data)}")
print(f"Sample (frame=0, cam=0):")
print(ext_data.get((0,0))[:3,:])

# === intrinsic.txt: frame cameraID K[0,0] K[1,1] K[0,2] K[1,2] ===
int_path = r'E:\Study\LongStream\data\vkitti\vkitti_2.0.3_textgt\Scene01\clone\intrinsic.txt'
int_data = {}
with open(int_path, 'r') as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) < 6:
            continue
        if parts[0] == 'frame':
            continue
        frame = int(parts[0])
        cam = int(parts[1])
        fx, fy, cx, cy = [float(x) for x in parts[2:6]]
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        int_data[(frame, cam)] = K
print(f"\n=== INTRINSIC.TXT ===")
print(f"Total: {len(int_data)}")
print(f"Camera 0: fx={int_data[(0,0)][0,0]:.1f}, fy={int_data[(0,0)][1,1]:.1f}")
print(f"Camera 1: fx={int_data[(0,1)][0,0]:.1f}, fy={int_data[(0,1)][1,1]:.1f}")

# === 数据规模统计 ===
print(f"\n=== 数据规模估算 ===")
scene_count = 0
total_rgb = 0
total_depth = 0
rgb_root = r'E:\Study\LongStream\data\vkitti\vkitti_2.0.3_rgb'
depth_root = r'E:\Study\LongStream\data\vkitti\vkitti_2.0.3_depth'
for scene in os.listdir(rgb_root):
    scene_rgb_dir = os.path.join(rgb_root, scene)
    scene_depth_dir = os.path.join(depth_root, scene)
    if not os.path.isdir(scene_rgb_dir):
        continue
    scene_count += 1
    for variant in os.listdir(scene_rgb_dir):
        if variant.startswith('.'):
            continue
        cam0_rgb = os.path.join(scene_rgb_dir, variant, 'frames', 'rgb', 'Camera_0')
        cam0_depth = os.path.join(scene_depth_dir, variant, 'frames', 'depth', 'Camera_0')
        if os.path.isdir(cam0_rgb):
            n = len([f for f in os.listdir(cam0_rgb) if f.endswith('.jpg')])
            total_rgb += n
        if os.path.isdir(cam0_depth):
            n = len([f for f in os.listdir(cam0_depth) if f.endswith('.png')])
            total_depth += n

print(f"Scenes: {scene_count}")
print(f"Total RGB frames (Camera_0): {total_rgb}")
print(f"Total Depth frames (Camera_0): {total_depth}")
print(f"Variants per scene: ~10")
print(f"Estimated total Camera_0 frames: {total_rgb}")
