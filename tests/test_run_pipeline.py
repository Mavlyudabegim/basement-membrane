"""Input handling of scripts/run_pipeline.py (no model weights needed): files in, grey uint8 + pixel size out."""
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import run_pipeline as R  # noqa: E402


def test_png_needs_pixel_size(tmp_path):
    f = tmp_path / "x.png"; Image.fromarray(np.zeros((64, 64), np.uint8)).save(f)
    with pytest.raises(SystemExit):
        R.load_input(str(f), None)
    name, img, px, ds = R.load_input(str(f), 5.0)
    assert (name, img.shape, img.dtype, px, ds) == ("x", (64, 64), np.uint8, 5.0, None)


def test_rgb_is_made_grey_and_unchanged_for_grey_rgb(tmp_path):
    g = np.random.default_rng(0).integers(40, 200, (32, 48), dtype=np.uint8)     # not full range: must not be stretched
    f = tmp_path / "rgb.png"; Image.fromarray(np.stack([g] * 3, -1)).save(f)
    _, img, _, _ = R.load_input(str(f), 4.0)
    assert img.dtype == np.uint8 and np.array_equal(img, g)


def test_16bit_scaled_to_8bit(tmp_path):
    import tifffile
    a = np.linspace(1000, 3000, 64 * 64).reshape(64, 64).astype(np.uint16)
    f = tmp_path / "a.tif"; tifffile.imwrite(f, a)
    _, img, _, _ = R.load_input(str(f), 4.0)
    assert img.dtype == np.uint8 and img.min() == 0 and img.max() == 255


def test_tem_data_bar_cropped(tmp_path):
    import tifffile
    f = tmp_path / "t.tif"; tifffile.imwrite(f, np.zeros((2099, 2048), np.uint8))
    _, img, _, _ = R.load_input(str(f), 4.0)
    assert img.shape == (2048, 2048)


def test_file_pixel_size_wins_over_px_nm(tmp_path):
    import tifffile
    ome = '<OME><Image><Pixels PhysicalSizeX="3.3797" PhysicalSizeY="3.3797"/></Image></OME>'
    f = tmp_path / "ome.tif"; tifffile.imwrite(f, np.zeros((64, 64), np.uint8), description=ome, metadata=None)
    assert R.load_input(str(f), 15.0)[2] == pytest.approx(3.3797)
    assert R.load_input(str(f), None)[2] == pytest.approx(3.3797)
