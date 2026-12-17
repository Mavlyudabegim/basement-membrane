"""Tests on synthetic data (no real images needed):  python -m pytest -q"""
import json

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


def make_tile(folder, split, nn, y0, x0, px, bm_rows=None, notbm_rows=None, size=1024):
    """Write a teammate tile like the real ones: a horizontal BM stroke and a block of not-BM."""
    bm = np.zeros((size, size), bool); sk = np.zeros_like(bm); nb = np.zeros_like(bm)
    if bm_rows is not None:
        bm[bm_rows[0] - 3:bm_rows[0] + 4, 100:900] = True
        sk[bm_rows[0], 103:897] = True
    if notbm_rows is not None:
        nb[notbm_rows[0]:notbm_rows[1], 100:900] = True
    meta = dict(split=split, image=f"Os80_IIb_{nn}", y0=y0, x0=x0, size=size, pixel_nm=px, buffer_nm=80)
    np.savez_compressed(folder / f"{split}_{nn}_y{y0}_x{x0}.npz", bm=bm, bm_skel=sk, notbm=nb, notbm_raw=nb,
                        meta=np.array(json.dumps(meta)))


@pytest.fixture
def data(tmp_path, monkeypatch):
    """Fake data: images 05 (organizer paint + ann tile), 08 (train tile, same group as 05), 20 (blind test tile)."""
    rng = np.random.default_rng(0)
    (tmp_path / "TEM_TIF_files").mkdir()
    labels = tmp_path / "manual_labels"
    labels.mkdir()
    imgs = {}
    for nn, px in (("05", 15.6100), ("08", 5.5103), ("20", 5.5103)):
        name = f"Os80_IIb_{nn}"
        img = rng.integers(60, 200, (2099, 2048), dtype=np.uint8)
        tifffile.imwrite(tmp_path / "TEM_TIF_files" / f"{name}.TIF", img, description=OME.format(px=px), metadata=None)
        imgs[name] = img
    tifffile.imwrite(tmp_path / "TEM_TIF_files" / "Os80_IIb_05_Basallamina.tif", paint(imgs["Os80_IIb_05"], slice(100, 106), slice(0, 800)))
    make_tile(labels, "ann", "05", 768, 896, 15.6100, bm_rows=(300,), notbm_rows=(600, 700))
    make_tile(labels, "train", "08", 0, 768, 5.5103, bm_rows=(500,), notbm_rows=(800, 900))
    make_tile(labels, "test", "20", 0, 768, 5.5103, bm_rows=(400,))
    monkeypatch.setenv("BM_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(dataset, "MANUAL_DIR", labels)
    return tmp_path, imgs


def test_load_crops_and_reads_pixel_size(data):
    _, imgs = data
    img, labels, px = dataset.load("Os80_IIb_05")
    assert img.shape == labels["organizer"].shape == (2048, 2048) and img.dtype == np.uint8
    assert np.array_equal(img, imgs["Os80_IIb_05"][:2048])          # the original, data bar removed
    assert px == pytest.approx(15.61, abs=1e-3)
    f, _, _ = dataset.load("Os80_IIb_05", normalize=True)
    assert f.dtype == np.float32 and f.min() >= 0 and f.max() <= 1 and np.allclose(f * 255, img)
    s, _, _ = dataset.load("Os80_IIb_05", stretch=True)
    assert s.min() == 0 and s.max() == 1


def test_tiles_are_pasted_at_their_position(data):
    lab = dataset.load_labels("Os80_IIb_05")
    assert lab["organizer"][100:106, :800].all() and lab["organizer"].sum() == 6 * 800
    assert lab["bm_skel"][768 + 300, 896 + 103:896 + 897].all() and lab["bm_skel"].sum() == 794
    assert lab["notbm"][768 + 600:768 + 700, 896 + 100:896 + 900].all()
    assert lab["tile_area"].sum() == 1024 * 1024
    assert dataset.has_labels("Os80_IIb_08") and not dataset.has_labels("Os80_IIb_02")


def test_blind_test_tiles_are_refused(data):
    assert dataset.test_images() == ["Os80_IIb_20"]
    with pytest.raises(PermissionError):
        dataset.load_labels("Os80_IIb_20")
    assert dataset.load_labels("Os80_IIb_20", allow_test=True)["bm_skel"].any()


def test_target_merges_organizer_and_teammate_labels(data):
    img, lab, px = dataset.load("Os80_IIb_05")
    t = targets.make_target(lab, px)
    assert (t[768 + 300, 896 + 103:896 + 897] == targets.POS).all()          # teammate centreline
    assert (t[768 + 600:768 + 700, 896 + 100:896 + 900] == targets.NEG).all()  # teammate not-BM
    assert (t[100:106, 10:790] == targets.POS).any(axis=0).all()             # organizer band centreline
    assert t[1900, 100] == targets.IGNORE                                   # unmarked = ignore


def test_negative_never_overrides_positive():
    lab = {"organizer": np.zeros((100, 100), bool), "bm_skel": np.zeros((100, 100), bool),
           "notbm": np.ones((100, 100), bool)}
    lab["bm_skel"][50, 10:90] = True
    t = targets.make_target(lab, 5.0)
    assert (t[50, 10:90] == targets.POS).all() and t[0, 0] == targets.NEG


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
    assert d.min() >= band_nm / 2 + 10 - px and d.max() <= band_nm / 2 + 80 + px      # ring 10-80 nm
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
    t[1400:1450, 1500:1600] = 0
    corners = tiles.random_crops(t, n=200, size=512, positive_fraction=0.5, rng=0)
    assert all(0 <= y <= 2048 - 512 and 0 <= x <= 2048 - 512 for y, x in corners)
    hits = np.mean([(tiles.crop(t, c, 512) == 1).any() for c in corners])
    assert hits > 0.4
    assert all((tiles.crop(t, c, 512) != 255).any() for c in corners)       # never an all-ignore crop


def test_splits_keep_groups_together(data):
    df = splits.make_splits()
    tem = df[df.modality == "TEM"]
    assert len(tem) == 46
    assert (tem.groupby("overlap_group").fold.nunique() == 1).all()      # a group never spans two folds
    fold_of = dict(zip(df.name, df.fold))
    assert [fold_of[f"Os80_IIb_{n}"] for n in ("05", "11", "17", "38", "39", "44", "46", "26", "28")] == \
        ["G1", "G1", "G1", "G2", "G2", "G3", "G3", "G4", "G5"]
    assert fold_of["Os80_IIb_08"] == "G1"                                  # same field as 05/11/17
    assert {fold_of[f"Os80_IIb_{n}"] for n in ("19", "20", "22", "23", "27", "29", "30", "31")} == {"blind"}
    train, ev = splits.train_eval_names(df, "G1")
    assert "Os80_IIb_05" in ev and "Os80_IIb_08" in ev and not set(train) & set(ev)
    for f in ("G1", "G2", "G3", "G4", "G5"):
        assert "Os80_IIb_20" not in splits.train_eval_names(df, f)[0]       # blind test never trains


def test_validate_labels(data):
    import validate_labels as V
    folder = dataset.MANUAL_DIR
    for p in folder.glob("*.npz"):
        assert V.validate(p)[0] == "PASS", (p.name, V.validate(p))
    make_tile(folder, "ann", "11", 0, 0, 15.61, bm_rows=(300,))             # wrong pixel size for image 11
    assert V.validate(folder / "ann_11_y0_x0.npz")[0] == "FAIL"
    make_tile(folder, "ann", "17", 0, 1500, 3.377, bm_rows=(300,))          # tile reaches past the image
    assert V.validate(folder / "ann_17_y0_x1500.npz")[0] == "FAIL"
    make_tile(folder, "train", "14", 0, 0, 5.5103, bm_rows=(300,), notbm_rows=(295, 305))   # BM and not-BM overlap
    assert V.validate(folder / "train_14_y0_x0.npz")[0] == "FAIL"
    (folder / "ann_11_y0_x0.npz").rename(folder / "ann_12_y0_x0.npz")       # name and meta disagree
    assert V.validate(folder / "ann_12_y0_x0.npz")[0] == "FAIL"


def _band(shape=(300, 400), rows=(140, 161), cols=(100, 300)):
    m = np.zeros(shape, bool)
    m[rows[0]:rows[1], cols[0]:cols[1]] = True
    return m


def test_ring_does_not_cap_stroke_ends():
    t = targets.make_target(_band(), 5.0)                   # stroke ends at columns 100 and 300
    assert (t[:, 120:280] == targets.NEG).any()               # ring along the sides
    assert not (t[130:171, 300:330] == targets.NEG).any()     # nothing beyond the right end
    assert not (t[130:171, 70:100] == targets.NEG).any()      # nothing beyond the left end


def test_ring_width_is_configurable():
    narrow = targets.make_target(_band(), 5.0)
    wide = targets.make_target(_band(), 5.0, ring_out_nm=200)
    assert (wide == targets.NEG).sum() > 2 * (narrow == targets.NEG).sum()


def test_hollow_stroke_gives_one_centreline():
    m = _band(rows=(130, 171))
    m[136:165, 110:290] = False                               # outline only: two parallel edges, joined at the ends
    skel = targets.organizer_centreline(m, 5.0)
    rows = np.flatnonzero(skel[:, 200])
    assert len(rows) == 1 and abs(rows[0] - 150) <= 2


def test_short_spurs_are_pruned():
    m = _band()
    m[161:166, 200:203] = True                                # 25 nm bump on the side
    skel = targets.organizer_centreline(m, 5.0)
    assert not skel[155:, :].any()                            # no branch running into the bump
    assert skel[150, 120:280].all()


def test_organizer_line_dropped_where_teammate_marked_same_membrane():
    band = _band()
    team = np.zeros(band.shape, bool)
    team[155, 100:300] = True                                 # teammate line 25 nm off the organizer centre
    t = targets.make_target({"organizer": band, "bm_skel": team}, 5.0)
    rows = np.flatnonzero(t[:, 200] == targets.POS)
    assert rows.min() >= 155 - 3 and rows.max() <= 155 + 3   # one line, the teammate's


def test_long_branches_are_kept():
    m = _band()
    m[161:230, 195:206] = True                                # 350 nm branch going down from the stroke
    skel = targets.organizer_centreline(m, 5.0)
    assert skel[200:225, 195:206].any()


def test_dihedral_gives_8_distinct_exact_copies():
    a = np.arange(16, dtype=np.uint8).reshape(4, 4)
    outs = [tiles.dihedral(a, k) for k in range(8)]
    assert len({o.tobytes() for o in outs}) == 8                         # all 8 different
    assert all(np.array_equal(np.sort(o.ravel()), np.sort(a.ravel())) for o in outs)  # pixels moved, not changed
    assert np.array_equal(outs[0], a)


def test_augment_moves_image_and_target_together():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (64, 64)).astype(np.uint8)
    t = np.full((64, 64), 255, np.uint8)
    t[10:12, 5:40] = 1
    t[20:30, 40:50] = 0
    seen = set()
    for seed in range(40):
        ai, at = tiles.augment(img, t, rng=seed)
        k = next(k for k in range(8) if np.array_equal(tiles.dihedral(img, k), ai))
        seen.add(k)
        assert np.array_equal(tiles.dihedral(t, k), at)                  # same transform on both
        assert set(np.unique(at)) == {0, 1, 255}                          # target codes untouched
        assert at.dtype == t.dtype and ai.dtype == img.dtype
    assert seen == set(range(8))                                          # every transform is used


def _zoom_data():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (1200, 1200)).astype(np.uint8)
    t = np.full(img.shape, 255, np.uint8)
    t[595:600, 100:1100] = 1                       # thin band (5 px) through the middle
    t[560:590, 100:1100] = 0
    t[605:635, 100:1100] = 0
    return img, t


def test_zoom_off_is_a_plain_crop():
    img, t = _zoom_data()
    c = (344, 344)
    a, b, px = tiles.zoom_crop(img, t, c, 512, 5.5, p=0.0, rng=0)
    assert np.array_equal(a, tiles.crop(img, c, 512)) and np.array_equal(b, tiles.crop(t, c, 512)) and px == 5.5
    assert tiles.random_scale(rng=0, p=0.0) == 1.0


@pytest.mark.parametrize("scale", [0.7, 1.5, 2.0, 3.0])
def test_zoom_pixel_size_shapes_and_codes(scale):
    img, t = _zoom_data()
    a, b, px = tiles.zoom_crop(img, t, (344, 344), 512, 5.5, scale=scale)
    assert a.shape == b.shape == (512, 512) and a.dtype == img.dtype and b.dtype == t.dtype
    n = min(int(round(512 * scale)), 1200)                         # region is capped at the image size
    assert px == pytest.approx(5.5 * n / 512)                       # nm/px follows the zoom
    assert set(np.unique(b)) <= {0, 1, 255}                          # target codes stay valid
    assert (b == 1).any()                                            # the thin band survives zoom-out
    rows = np.flatnonzero((b == 1).any(axis=1))                      # and stays in the middle, about 5/scale px thick
    assert abs(rows.mean() - 255.5) < 4 and len(rows) <= int(np.ceil(5 / scale)) + 2


def test_zoom_region_is_clipped_to_the_image():
    img, t = _zoom_data()
    a, b, px = tiles.zoom_crop(img, t, (0, 0), 512, 3.38, scale=3.0)   # 1536 px wanted, image is 1200
    assert a.shape == (512, 512) and px == pytest.approx(3.38 * 1200 / 512)


def test_random_scale_range_and_rate():
    s = np.array([tiles.random_scale(rng=i, p=0.5) for i in range(2000)])
    zoomed = s[s != 1.0]
    assert 0.4 < len(zoomed) / len(s) < 0.6
    assert zoomed.min() >= 0.7 and zoomed.max() <= 3.0
    assert np.mean(zoomed > 1) > 0.7                                 # mostly zoom-out, as in the U-Net
