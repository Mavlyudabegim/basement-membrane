"""Centreline tests on synthetic probability maps (no real images needed):  python -m pytest -q tests/test_centreline.py"""
import numpy as np
import pytest
from scipy import ndimage as ndi
from skimage.draw import line

from quant.centreline import Params, ends_and_junctions, extract, prune_spurs


def band(prob, r0, c0, r1, c1, half=3, value=0.9):
    """Paint a straight membrane band (2*half+1 px wide) into a probability map."""
    rr, cc = line(r0, c0, r1, c1)
    centre = np.zeros(prob.shape, bool)
    centre[rr, cc] = True
    near = ndi.distance_transform_edt(~centre) <= half
    prob[near] = value


def blank(n=600):
    return np.zeros((n, n), np.float32)


def test_straight_line_length_in_nm_for_any_pixel_size():
    """A line across the whole image measures its true length, whatever the pixel size (sizes are defined in nm)."""
    for px in (2.5, 5.0, 26.0):
        prob = blank()
        band(prob, 300, 0, 300, 599, half=max(3, round(40 / px)))      # an ~80 nm wide membrane
        s = extract(prob, px, Params()).summary()
        true_um = 600 * px / 1000
        assert s["n_segments"] == 1
        # a skeleton stops about half a membrane width (and a pixel or two) short of each end
        assert s["total_length_um"] == pytest.approx(true_um, abs=0.1 + 4 * px / 1000)
        assert s["gaps_before"] == 0 and s["edge_ends"] == 2      # it leaves the image at both sides: not a gap


def test_diagonal_length_not_inflated_by_staircase():
    prob = blank()
    band(prob, 0, 0, 599, 599, half=4)
    s = extract(prob, 5.0, Params()).summary()
    assert s["total_length_um"] == pytest.approx(599 * np.sqrt(2) * 5 / 1000, rel=0.03)


def test_short_gap_with_support_is_bridged():
    prob = blank()
    band(prob, 300, 0, 300, 280)
    band(prob, 300, 300, 300, 599)                 # 20 px = 100 nm gap at 5 nm/px
    band(prob, 300, 281, 300, 299, value=0.35)     # faint membrane in the gap (probability 0.35 >= 0.25)
    res = extract(prob, 5.0, Params(thr=0.5))
    s = res.summary()
    assert s["n_bridges"] == 1
    assert s["gaps_before"] == 1 and s["gaps_after"] == 0
    assert s["n_pieces_before"] == 2 and s["n_chains_after"] == 1
    assert s["continuity_after"] == pytest.approx(1.0)
    assert s["continuity_before"] < 0.7
    b = res.bridges[0]
    assert 90 <= b.length_nm <= 200 and b.angle_a < 10 and b.angle_b < 10
    assert {seg.end_type for seg in res.segments} | {seg.start_type for seg in res.segments} >= {"bridged", "edge"}


def test_real_break_without_support_is_not_bridged():
    """Same gap but the network sees nothing there (probability 0): it stays a break and is counted."""
    prob = blank()
    band(prob, 300, 0, 300, 280)
    band(prob, 300, 300, 300, 599)
    s = extract(prob, 5.0, Params(thr=0.5)).summary()
    assert s["n_bridges"] == 0
    assert s["gaps_before"] == 1 and s["gaps_after"] == 1
    assert s["gaps_per_10um_after"] == pytest.approx(10 / s["total_length_um"], rel=1e-6)


def test_gap_longer_than_limit_is_not_bridged():
    prob = blank()
    band(prob, 300, 0, 300, 250)
    band(prob, 300, 320, 300, 599)                 # 70 px = 350 nm > 200 nm
    band(prob, 300, 251, 300, 319, value=0.4)
    s = extract(prob, 5.0, Params()).summary()
    assert s["n_bridges"] == 0 and s["gaps_after"] == 1


def test_gap_limit_is_in_nm_not_pixels():
    """The same 20 px gap is 100 nm at 5 nm/px (bridged) but 400 nm at 20 nm/px (not bridged)."""
    prob = blank()
    band(prob, 300, 0, 300, 280, half=2)
    band(prob, 300, 300, 300, 599, half=2)
    band(prob, 300, 281, 300, 299, half=2, value=0.4)
    assert extract(prob, 5.0, Params()).summary()["n_bridges"] == 1
    assert extract(prob, 20.0, Params()).summary()["n_bridges"] == 0


def test_ends_that_do_not_face_each_other_are_not_bridged():
    """Two parallel lines whose ends are close but side by side (offset 30 px): not the same membrane."""
    prob = blank()
    band(prob, 280, 0, 280, 300)
    band(prob, 310, 300, 310, 599)
    prob[280:311, 295:306] = np.maximum(prob[280:311, 295:306], 0.4)
    s = extract(prob, 5.0, Params()).summary()
    assert s["n_bridges"] == 0


def test_spur_is_pruned_but_real_branch_kept():
    """A 30 nm twig is cut; a 600 nm side branch stays and makes a junction (3 segments)."""
    px = 5.0
    sk = np.zeros((200, 400), bool)
    sk[100, 10:390] = True
    sk[94:100, 200] = True                         # 6 px = 30 nm spur
    sk[101:221, 100] = False
    out = prune_spurs(sk, 50 / px)
    assert not out[94:99, 200].any()
    assert out[100, 15:385].all()                  # the main line keeps its length
    prob = blank()
    band(prob, 300, 0, 300, 599)
    band(prob, 300, 200, 420, 200, half=3)         # 120 px = 600 nm branch going down
    res = extract(prob, px, Params())
    assert res.summary()["n_segments"] == 3
    _, junc = ends_and_junctions(res.skeleton)
    assert junc.any()
    assert {s.start_type for s in res.segments} | {s.end_type for s in res.segments} >= {"junction"}


def test_short_noise_is_dropped():
    prob = blank()
    band(prob, 300, 0, 300, 599)
    band(prob, 100, 100, 100, 130)                 # 30 px = 150 nm crumb < 300 nm
    s = extract(prob, 5.0, Params()).summary()
    assert s["n_pieces_before"] == 1 and s["gaps_before"] == 0


def test_points_have_unit_directions_along_the_line_for_thickness():
    prob = blank()
    band(prob, 0, 0, 599, 599, half=4)
    seg = extract(prob, 5.0, Params()).segments[0]
    assert len(seg.xy) == len(seg.tangent) == len(seg.arc_nm)
    assert np.allclose(np.linalg.norm(seg.tangent, axis=1), 1, atol=1e-6)
    mid = seg.tangent[len(seg.tangent) // 4: 3 * len(seg.tangent) // 4]
    assert np.allclose(np.abs(mid), np.sqrt(0.5), atol=0.05)          # 45 degrees
    assert np.allclose(np.abs((seg.normal * seg.tangent).sum(1)), 0, atol=1e-6)
    assert seg.arc_nm[-1] == pytest.approx(seg.length_nm, rel=1e-6)


def test_ring_is_one_closed_segment():
    yy, xx = np.mgrid[:600, :600]
    r = np.hypot(yy - 300, xx - 300)
    prob = np.where(np.abs(r - 100) <= 3.5, 0.9, 0.0).astype(np.float32)
    res = extract(prob, 5.0, Params())
    s = res.summary()
    assert s["n_segments"] == 1 and res.segments[0].closed
    assert s["total_length_um"] == pytest.approx(2 * np.pi * 100 * 5 / 1000, rel=0.05)
    assert s["gaps_before"] == 0


def test_empty_map():
    s = extract(blank(100), 5.0, Params()).summary()
    assert s["total_length_um"] == 0 and s["n_segments"] == 0 and np.isnan(s["gaps_per_10um_before"])
