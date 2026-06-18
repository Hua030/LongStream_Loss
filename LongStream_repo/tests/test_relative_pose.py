import os

import numpy as np
import torch

from longstream.data.relpose import (
    make_fixed_keyframes,
    pose_enc_from_w2c,
    relative_w2c_from_abs,
    relpose_targets_from_abs,
)
from longstream.losses.relative_pose import RelativePoseLoss
from longstream.losses.relative_pose import (
    camera_centers_from_w2c,
    compute_ate,
    compute_rpe,
    pose_enc_to_w2c,
    scale_log_l1_loss,
)
from longstream.utils.camera import compose_abs_from_rel


def _make_w2c(tx=0.0, ty=0.0, tz=0.0):
    mat = torch.eye(4, dtype=torch.float32)
    mat[:3, 3] = torch.tensor([tx, ty, tz], dtype=torch.float32)
    return mat


def _make_w2c_zrot(tx=0.0, ty=0.0, tz=0.0, angle_rad=0.0):
    c = float(np.cos(angle_rad))
    s = float(np.sin(angle_rad))
    mat = _make_w2c(tx, ty, tz)
    mat[:3, :3] = torch.tensor(
        [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32
    )
    return mat


def test_make_fixed_keyframes_matches_longstream_style():
    is_keyframe, refs = make_fixed_keyframes(10, stride=4)
    assert is_keyframe.tolist() == [
        True,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        True,
        False,
    ]
    assert refs.tolist() == [0, 0, 0, 0, 0, 4, 4, 4, 4, 8]


def test_relative_w2c_formula():
    abs_w2c = torch.stack([_make_w2c(0), _make_w2c(1), _make_w2c(3)], dim=0)
    refs = torch.tensor([0, 0, 1], dtype=torch.long)
    rel = relative_w2c_from_abs(abs_w2c, refs)
    expected = torch.stack(
        [
            abs_w2c[0] @ torch.linalg.inv(abs_w2c[0]),
            abs_w2c[1] @ torch.linalg.inv(abs_w2c[0]),
            abs_w2c[2] @ torch.linalg.inv(abs_w2c[1]),
        ],
        dim=0,
    )
    assert torch.allclose(rel, expected, atol=1e-6)
    assert torch.allclose(rel[2, :3, 3], torch.tensor([2.0, 0.0, 0.0]))


def test_relative_pose_is_se3_gauge_invariant():
    abs_w2c = torch.stack([_make_w2c(0), _make_w2c(1), _make_w2c(3)], dim=0)
    refs = torch.tensor([0, 0, 1], dtype=torch.long)
    gauge = _make_w2c(5.0, -2.0, 1.0)
    transformed = abs_w2c @ torch.linalg.inv(gauge)
    rel = relative_w2c_from_abs(abs_w2c, refs)
    rel_transformed = relative_w2c_from_abs(transformed, refs)
    assert torch.allclose(rel, rel_transformed, atol=1e-6)


def test_relative_pose_loss_perfect_and_quaternion_sign():
    abs_w2c = torch.stack([_make_w2c(0), _make_w2c(1), _make_w2c(3)], dim=0)
    refs = torch.tensor([0, 0, 1], dtype=torch.long)
    target = relpose_targets_from_abs(abs_w2c, refs)["rel_pose_enc"]
    valid = torch.tensor([False, True, True])
    loss_fn = RelativePoseLoss()

    perfect = loss_fn(target, target, valid=valid)
    assert float(perfect["loss"]) < 1e-6

    sign_flipped = target.clone()
    sign_flipped[..., 3:7] *= -1.0
    flipped = loss_fn(sign_flipped, target, valid=valid)
    assert float(flipped["rot_loss"]) < 1e-6

    noisy = target.clone()
    noisy[..., :3] += 0.25
    noisy_metrics = loss_fn(noisy, target, valid=valid)
    assert float(noisy_metrics["loss"]) > float(perfect["loss"])


def test_relative_pose_loss_increases_with_perturbation():
    abs_w2c = torch.stack(
        [_make_w2c(0), _make_w2c(1), _make_w2c(3), _make_w2c(6)], dim=0
    )
    refs = torch.tensor([0, 0, 1, 2], dtype=torch.long)
    target = relpose_targets_from_abs(abs_w2c, refs)["rel_pose_enc"]
    valid = torch.tensor([False, True, True, True])
    loss_fn = RelativePoseLoss()

    small = target.clone()
    large = target.clone()
    small[..., :3] += 0.01
    large[..., :3] += 0.10
    small_metrics = loss_fn(small, target, valid=valid)
    large_metrics = loss_fn(large, target, valid=valid)
    assert float(large_metrics["loss"]) > float(small_metrics["loss"])


def test_relative_pose_loss_uses_focal_weight():
    abs_w2c = torch.stack([_make_w2c(0), _make_w2c(1), _make_w2c(3)], dim=0)
    refs = torch.tensor([0, 0, 1], dtype=torch.long)
    target = relpose_targets_from_abs(abs_w2c, refs)["rel_pose_enc"]
    valid = torch.tensor([False, True, True])
    pred = target.clone()
    pred[..., 7:9] += 0.05

    no_focal = RelativePoseLoss(focal_weight=0.0)(pred, target, valid=valid)
    with_focal = RelativePoseLoss(focal_weight=1.0)(pred, target, valid=valid)

    assert float(no_focal["focal_loss"]) > 0.0
    assert float(no_focal["loss"]) < 1e-6
    assert torch.isclose(with_focal["loss"], with_focal["focal_loss"], atol=1e-6)


def test_scale_log_l1_loss_matches_log_ratio():
    pred = torch.tensor([2.0, 0.5, 4.0])
    target = torch.tensor([1.0, 1.0, 2.0])
    valid = torch.tensor([True, True, False])

    loss = scale_log_l1_loss(pred, target, valid=valid)

    expected = torch.tensor(np.log(2.0), dtype=loss.dtype)
    assert torch.isclose(loss, expected, atol=1e-6)


def test_compose_abs_from_rel_recovers_local_gauge_trajectory():
    abs_w2c = torch.stack(
        [
            _make_w2c_zrot(0.0, 0.0, 0.0, 0.0),
            _make_w2c_zrot(1.0, 0.0, 0.0, 0.1),
            _make_w2c_zrot(2.0, 0.0, 0.0, 0.2),
            _make_w2c_zrot(4.0, 0.0, 0.0, 0.3),
        ],
        dim=0,
    )
    refs = torch.tensor([0, 0, 1, 2], dtype=torch.long)
    target = relpose_targets_from_abs(abs_w2c, refs)["rel_pose_enc"]
    local_abs = pose_enc_to_w2c(compose_abs_from_rel(target, refs))
    expected = abs_w2c @ torch.linalg.inv(abs_w2c[0])
    assert torch.allclose(local_abs, expected, atol=1e-5)


def test_camera_centers_use_c2w_not_raw_w2c_translation():
    w2c = torch.stack(
        [
            _make_w2c_zrot(1.0, 2.0, 3.0, np.pi / 2),
            _make_w2c_zrot(-2.0, 0.5, 4.0, -np.pi / 4),
        ],
        dim=0,
    )
    centers = camera_centers_from_w2c(w2c)
    expected = torch.linalg.inv(w2c)[:, :3, 3]
    assert torch.allclose(centers, expected, atol=1e-6)
    assert not torch.allclose(centers, w2c[:, :3, 3], atol=1e-6)


def test_compute_ate_zero_for_identical_relative_trajectory():
    abs_w2c = torch.stack(
        [
            _make_w2c_zrot(0.0, 0.0, 0.0, 0.0),
            _make_w2c_zrot(1.0, 0.5, 0.0, 0.2),
            _make_w2c_zrot(2.0, 1.0, 0.0, 0.4),
            _make_w2c_zrot(3.0, 1.5, 0.0, 0.6),
        ],
        dim=0,
    )
    refs = torch.tensor([0, 0, 1, 2], dtype=torch.long)
    target = relpose_targets_from_abs(abs_w2c, refs)["rel_pose_enc"]
    valid = torch.tensor([False, True, True, True])
    ate = compute_ate(target, target, refs, valid=valid)
    assert ate["num_pose_pairs"] == 3
    assert ate["ate_rmse"] < 1e-8


def test_compute_rpe_reports_translation_and_rotation_errors():
    abs_w2c = torch.stack([_make_w2c(0), _make_w2c(1), _make_w2c(3)], dim=0)
    refs = torch.tensor([0, 0, 1], dtype=torch.long)
    target = relpose_targets_from_abs(abs_w2c, refs)["rel_pose_enc"]
    pred = target.clone()
    pred[1, :3] += torch.tensor([0.3, 0.4, 0.0])
    rpe = compute_rpe(pred, target, valid=torch.tensor([False, True, True]))
    assert torch.isclose(rpe["rpe_trans"][0, 1], torch.tensor(0.5), atol=1e-6)
    assert bool(rpe["valid"][0, 1])
    assert not bool(rpe["valid"][0, 0])


def test_keyframe_indices_are_causal_and_reference_keyframes():
    for length in [1, 5, 10]:
        is_keyframe, refs = make_fixed_keyframes(length, stride=4)
        assert torch.all(refs <= torch.arange(length))
        assert bool(is_keyframe[0])
        assert int(refs[0]) == 0
        for idx in range(length):
            assert bool(is_keyframe[int(refs[idx])])


def test_kitti_camera_yaml_roundtrip(tmp_path):
    import cv2

    from longstream.eval.io import read_opencv_camera_yml
    from scripts.kitti_to_generalizable import _write_kitti_camera_if_available

    src = tmp_path / "kitti"
    seq_dir = src / "sequences" / "00"
    img_dir = seq_dir / "image_2"
    pose_dir = src / "poses"
    out_scene = tmp_path / "meta" / "00"
    img_dir.mkdir(parents=True)
    pose_dir.mkdir(parents=True)
    out_scene.mkdir(parents=True)

    image = np.zeros((4, 6, 3), dtype=np.uint8)
    cv2.imwrite(str(img_dir / "000000.png"), image)
    cv2.imwrite(str(img_dir / "000001.png"), image)
    (seq_dir / "calib.txt").write_text(
        "P2: 700 0 3 0 0 700 2 0 0 0 1 0\n",
        encoding="utf-8",
    )
    (pose_dir / "00.txt").write_text(
        "1 0 0 0 0 1 0 0 0 0 1 0\n"
        "1 0 0 1 0 1 0 0 0 0 1 0\n",
        encoding="utf-8",
    )

    wrote = _write_kitti_camera_if_available(
        src_root=str(src),
        seq_dir=str(seq_dir),
        dst_scene=str(out_scene),
        seq="00",
        image_dir=str(img_dir),
        camera_id="02",
        pose_root=str(pose_dir),
        pose_convention="c2w",
    )
    assert wrote

    extri, intri, image_sizes = read_opencv_camera_yml(
        str(out_scene / "cameras" / "02" / "extri.yml"),
        str(out_scene / "cameras" / "02" / "intri.yml"),
    )
    assert sorted(extri.keys()) == ["000000", "000001"]
    assert np.allclose(intri["000000"], np.array([[700, 0, 3], [0, 700, 2], [0, 0, 1]]))
    assert image_sizes["000000"] == (4, 6)
    assert np.allclose(extri["000001"][:3, 3], np.array([-1.0, 0.0, 0.0]))
