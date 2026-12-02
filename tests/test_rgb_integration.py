import numpy as np
import pytest

from src.vggt.base import VGGTResult
from src.vggt.adapter import VGGTExportAdapter
from src.fusion.point_cloud import PointCloud


def make_export():

    points = np.arange(
        48, dtype=np.float32
    ).reshape(1, 4, 4, 3)

    rgb = np.arange(
        48, dtype=np.uint8
    ).reshape(1, 4, 4, 3)

    return {
        "image_filenames": ["test.jpg"],
        "pred_cameras": np.eye(4)[None, :3, :],
        "world_points": points,
        "world_points_conf": np.full(
            (1, 4, 4), 3.0
        ),
        "rgb": rgb
    }


def test_rgb_adapter():

    raw = make_export()
    result = VGGTExportAdapter.adapt_dict(raw)

    assert result.has_rgb
    assert result.rgb.shape == result.world_points.shape

    np.testing.assert_allclose(
        result.rgb,
        raw["rgb"] / 255.0
    )


def test_rgb_stride_sampling():

    raw = make_export()
    result = VGGTExportAdapter.adapt_dict(raw)

    cloud = PointCloud.from_vggt(
        result, subsample_stride=2
    )

    expected_points = raw["world_points"][
        :, ::2, ::2, :
    ].reshape(-1, 3)

    expected_rgb = raw["rgb"][
        :, ::2, ::2, :
    ].reshape(-1, 3) / 255.0

    assert cloud.has_colors
    assert cloud.num_points == 4

    np.testing.assert_allclose(
        cloud.points, expected_points
    )

    np.testing.assert_allclose(
        cloud.colors, expected_rgb
    )


def test_missing_rgb_backward_compatibility():

    raw = make_export()
    raw.pop("rgb")

    result = VGGTExportAdapter.adapt_dict(raw)

    assert not result.has_rgb

    cloud = PointCloud.from_vggt(result)

    assert not cloud.has_colors
    assert cloud.num_points == 16


def test_invalid_rgb_shape():

    raw = make_export()
    raw["rgb"] = np.zeros(
        (1, 2, 2, 3), dtype=np.uint8
    )

    with pytest.raises(ValueError):
        VGGTExportAdapter.adapt_dict(raw)


def test_rgb_nonfinite_point_filtering():

    raw = make_export()

    result = VGGTResult(**raw)

    result.world_points[0, 0, 0] = np.nan

    cloud = PointCloud.from_vggt(result)

    assert cloud.num_points == 15

    np.testing.assert_allclose(
        cloud.colors,
        raw["rgb"].reshape(-1, 3)[1:] / 255.0
    )


def test_dark_uint8_rgb_normalization():

    raw = make_export()
    raw["rgb"] = np.ones(
        (1, 4, 4, 3), dtype=np.uint8
    )

    result = VGGTResult(**raw)
    cloud = PointCloud.from_vggt(result)

    np.testing.assert_allclose(
        cloud.colors, 1.0 / 255.0
    )
