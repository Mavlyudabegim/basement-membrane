"""Tests on synthetic data (no real images needed):  python -m pytest -q"""
import numpy as np
import pytest
import tifffile

from prep import dataset, splits, targets, tiles

OME = ('<?xml version="1.0"?><OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06"><Image ID="Image:0">'
       '<Pixels ID="Pixels:0" DimensionOrder="XYCZT" Type="uint8" SizeX="2048" SizeY="2048" SizeC="1" SizeZ="1" '
       'SizeT="1" PhysicalSizeX="{px}"><TiffData/></Pixels></Image></OME>')


def paint(img, rows, cols):
    """RGB copy of a grey image with full red paint in the given box (like the organizers' files)."""
    rgb = np.repeat(img[..., None], 3, axis=2).copy()
    rgb[rows, cols] = (255, 40, 40)
    return rgb


@pytest.fixture
def data(tmp_path, monkeypatch):
    """Fake data folder: image 05 (annotated by organizers) and 20 (blind group), teammate paint on both."""
    rng = np.random.default_rng(0)
    (tmp_path / "TEM_TIF_files").mkdir()
    (tmp_path / "labels_manual").mkdir()
    imgs = {}
    for name, px in (("Os80_IIb_05", 15.61), ("Os80_IIb_20", 5.51)):
        img = rng.integers(60, 200, (2099, 2048), dtype=np.uint8)
        tifffile.imwrite(tmp_path / "TEM_TIF_files" / f"{name}.TIF", img, description=OME.format(px=px), metadata=None)
        imgs[name] = img
    tifffile.imwrite(tmp_path / "TEM_TIF_files" / "Os80_IIb_05_Basallamina.tif", paint(imgs["Os80_IIb_05"], slice(100, 106), slice(0, 800)))
    tifffile.imwrite(tmp_path / "labels_manual" / "Os80_IIb_05_Basallamina.tif", paint(imgs["Os80_IIb_05"], slice(500, 506), slice(0, 800)))
    tifffile.imwrite(tmp_path / "labels_manual" / "Os80_IIb_20_Basallamina.tif", paint(imgs["Os80_IIb_20"][:2048], slice(1000, 1020), slice(100, 1900)))
    monkeypatch.setenv("BM_DATA_DIR", str(tmp_path))
    return tmp_path, imgs


def test_load_crops_and_reads_pixel_size(data):
    _, imgs = data
    img, mask, px = dataset.load("Os80_IIb_05")
    assert img.shape == mask.shape == (2048, 2048) and img.dtype == np.uint8
    assert np.array_equal(img, imgs["Os80_IIb_05"][:2048])          # the original, data bar removed
    assert px == pytest.approx(15.61)
    f, _, _ = dataset.load("Os80_IIb_05", normalize=True)
    assert f.dtype == np.float32 and f.min() >= 0 and f.max() <= 1 and np.allclose(f * 255, img)
    s, _, _ = dataset.load("Os80_IIb_05", stretch=True)
    assert s.min() == 0 and s.max() == 1


def test_mask_merges_organizer_and_teammate_paint(data):
    mask = dataset.load_mask("Os80_IIb_05")
    assert set(np.unique(mask)) == {0, 1}
    assert mask[100:106, :800].all() and mask[500:506, :800].all()      # organizer + teammate
    assert mask.sum() == 2 * 6 * 800
    assert dataset.load_mask("Os80_IIb_20")[1000:1020, 100:1900].all()   # 2048-row file works too
    assert not dataset.has_labels("Os80_IIb_02") and dataset.has_labels("Os80_IIb_20")


@pytest.mark.parametrize("px", [2.5, 5.0])
def test_target_sizes_are_in_nm(px):
    band_nm, size = 100, 400
    mask = np.zeros((size, size), np.uint8)
    half = int(round(band_nm / 2 / px))
    mask[200 - half:200 + half + 1, 50:350] = 1
    t = targets.make_target(mask, px)
    col = t[:, 200]
    pos_rows = np.flatnonzero(col == targets.POS)
    assert abs((pos_rows.max() - pos_rows.min()) * px - 30) <= 2 * px     # ~30 nm wide core
    neg_rows = np.flatnonzero(col == targets.NEG)
    d = np.abs(neg_rows - 200) * px                                        # nm from the centreline
    assert d.min() >= band_nm / 2 + 10 - px and d.max() <= band_nm / 2 + 200 + px
    assert t[5, 5] == targets.IGNORE and t[200, 200 - 1] == targets.POS
    assert set(np.unique(t)) <= {0, 1, 255}


def test_target_empty_mask_is_all_ignore():
    assert (targets.make_target(np.zeros((50, 50)), 5.0) == 255).all()


def test_tile_grid_and_stitch_reproduce_the_image():
    rng = np.random.default_rng(1)
    a = rng.random((1000, 1300)).astype(np.float32)
    grid = tiles.tile_grid(a.shape, size=512, overlap=64)
    covered = np.zeros(a.shape, bool)
    for y, x in grid:
        covered[y:y + 512, x:x + 512] = True
    assert covered.all()
    back = tiles.stitch([tiles.crop(a, c, 512) for c in grid], grid, a.shape, size=512, overlap=64)
    assert np.allclose(back, a, atol=1e-5)


def test_random_crops_stay_inside_and_find_membrane():
    t = np.full((2048, 2048), 255, np.uint8)
    t[1500:1505, 1500:1600] = 1
    corners = tiles.random_crops(t, n=200, size=512, positive_fraction=0.5, rng=0)
    assert all(0 <= y <= 2048 - 512 and 0 <= x <= 2048 - 512 for y, x in corners)
    hits = np.mean([(tiles.crop(t, c, 512) == 1).any() for c in corners])
    assert hits > 0.4


def test_splits_keep_groups_together(data):
    df = splits.make_splits()
    tem = df[df.modality == "TEM"]
    assert len(tem) == 46
    assert (tem.groupby("overlap_group").fold.nunique() == 1).all()      # a group never spans two folds
    fold_of = dict(zip(df.name, df.fold))
    assert [fold_of[f"Os80_IIb_{n}"] for n in ("05", "11", "17", "38", "39", "44", "46", "26", "28")] == \
        ["G1", "G1", "G1", "G2", "G2", "G3", "G3", "G4", "G5"]
    assert fold_of["Os80_IIb_08"] == "G1"                                  # same field as 05/11/17
    assert {fold_of[f"Os80_IIb_{n}"] for n in ("19", "20", "23", "27", "29", "31")} == {"blind"}
    train, ev = splits.train_eval_names(df, "G1")
    assert "Os80_IIb_05" in ev and not set(train) & set(ev)
    assert "Os80_IIb_20" not in train                                      # blind images never train


def test_validate_labels_catches_bad_files(data):
    import validate_labels as V
    tmp, imgs = data
    d = tmp / "labels_manual"
    assert V.validate(d / "Os80_IIb_20_Basallamina.tif")[0] == "PASS"
    tifffile.imwrite(d / "Os80_IIb_21_Basallamina.tif", np.zeros((1024, 1024, 3), np.uint8))
    assert V.validate(d / "Os80_IIb_21_Basallamina.tif")[0] == "FAIL"       # resized
    tifffile.imwrite(d / "Os80_IIb_05_Basallamina.tif", np.repeat(imgs["Os80_IIb_05"][..., None], 3, 2))
    status, msg, _ = V.validate(d / "Os80_IIb_05_Basallamina.tif")
    assert status == "FAIL" and "no red paint" in msg
    other = paint(imgs["Os80_IIb_20"], slice(0, 5), slice(0, 50))       # paint on the WRONG image
    tifffile.imwrite(d / "Os80_IIb_05_Basallamina.tif", other)
    assert V.validate(d / "Os80_IIb_05_Basallamina.tif")[0] == "FAIL"
    (d / "notes_Basallamina.tif").write_bytes(b"x")
    assert V.validate(d / "notes_Basallamina.tif")[0] == "FAIL"
