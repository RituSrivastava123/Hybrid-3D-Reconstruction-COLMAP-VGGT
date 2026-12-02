import numpy as np
import pytest

from src.vggt.adapter import (
    VGGTExportAdapter,
    create_vggt_export_package
)

from src.vggt.loader import (
    save_vggt_output,
    load_vggt_output
)


def make_export(with_rgb=True):

    raw = {
        "image_filenames": ["test.jpg"],
        "pred_cameras": np.eye(4)[None, :3, :],
        "world_points": np.arange(
            48, dtype=np.float32
        ).reshape(1, 4, 4, 3),
        "world_points_conf": np.full(
            (1, 4, 4), 3.0
        )
    }

    if with_rgb:
        raw["rgb"] = np.arange(
            48, dtype=np.uint8
        ).reshape(1, 4, 4, 3)

    return raw


@pytest.mark.parametrize("extension", [".npz", ".pt"])
@pytest.mark.parametrize("with_rgb", [True, False])
def test_rgb_roundtrip(tmp_path, extension, with_rgb):

    result = VGGTExportAdapter.adapt_dict(
        make_export(with_rgb)
    )

    path = tmp_path / ("export" + extension)

    save_vggt_output(result, path)

    loaded = load_vggt_output(path)

    assert loaded.has_rgb == with_rgb

    np.testing.assert_array_equal(
        result.world_points,
        loaded.world_points
    )

    np.testing.assert_array_equal(
        result.world_points_conf,
        loaded.world_points_conf
    )

    if with_rgb:
        np.testing.assert_array_equal(
            result.rgb, loaded.rgb
        )


@pytest.mark.parametrize("extension", [".npz", ".pt"])
def test_rgb_export_helper(tmp_path, extension):

    raw = make_export()

    path = tmp_path / ("helper" + extension)

    create_vggt_export_package(
        pred_cameras=raw["pred_cameras"],
        world_points=raw["world_points"],
        world_points_conf=raw["world_points_conf"],
        image_filenames=raw["image_filenames"],
        output_path=path,
        rgb=raw["rgb"]
    )

    loaded = VGGTExportAdapter.adapt_file(path)

    assert loaded.has_rgb

    np.testing.assert_allclose(
        loaded.rgb,
        raw["rgb"] / 255.0,
        atol=1e-7
    )
