"""Training targets from all labels of one image. All sizes in nm, converted with the image's own pixel size.

    1   positive: BM centrelines widened to ~30 nm (radius 15 nm). Centrelines = the teammate's bm_skel, plus the
        centreline of the organizers' red band wherever no teammate line runs within 100 nm (so one membrane
        never gets two parallel lines).
    0   negative: (a) a narrow ring 10-80 nm OUTSIDE the organizers' band, along its sides only: never around the
        stroke ends, because the membrane goes on where the annotator stopped; (b) the teammate's notbm.
        A negative never overrides a positive.
    255 ignore: everything else. Unmarked does not mean "not BM": the organizers marked only part of the BM.

The organizers' strokes are cleaned before taking the centreline: small gaps closed and holes filled (a hollow or
wide stroke gives one line, not two), and side branches that stick out less than 50 nm past the stroke edge removed.
At coarse pixel sizes (image 05: 15.6 nm/px) a 15 nm radius is less than a pixel, so the target is the 1-px line.
Caveat: a second BM running closer than ~80 nm to a marked one can still fall in the ring. Check the overlays.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import disk, skeletonize

POS, NEG, IGNORE = 1, 0, 255
CORE_RADIUS_NM = 15.0
RING_GAP_NM, RING_OUT_NM, RING_MIN_FROM_CENTRE_NM = 10.0, 80.0, 60.0
CLOSE_NM = 20.0        # closes small gaps/holes in organizer strokes before skeletonising
SPUR_NM = 50.0         # side branches shorter than this are removed
SAME_LINE_NM = 100.0   # organizer centreline this close to a teammate centreline = same membrane, drop it

_EIGHT = np.ones((3, 3), int)


def _neighbours(skel):
    return ndi.convolve(skel.astype(np.uint8), _EIGHT, mode="constant") - skel.astype(np.uint8)


def endpoints(skel):
    """Pixels of a 1-px skeleton with exactly one neighbour."""
    return skel & (_neighbours(skel) == 1)


def prune_spurs(skel, max_len_px, half_width=None):
    """Remove branches that end freely and hang off a junction, if shorter than max_len_px plus the stroke's
    half-width there (half_width: distance map of the stroke, in px; a spur first has to cross the stroke)."""
    skel = skel.copy()
    for _ in range(2):                                          # twice: pruning can expose a new short spur
        junction = skel & (_neighbours(skel) >= 3)
        if not junction.any():
            break
        near_junction = ndi.binary_dilation(junction, structure=_EIGHT.astype(bool))
        branches, n = ndi.label(skel & ~near_junction, structure=_EIGHT)
        ends = endpoints(skel)
        touches = ndi.binary_dilation(near_junction, structure=_EIGHT.astype(bool))
        for i in range(1, n + 1):
            b = branches == i
            limit = max_len_px + (half_width[b].max() if half_width is not None else 0)
            if b.sum() < limit and (b & ends).any() and (b & touches).any():
                skel &= ~b
        skel = skeletonize(skel)                                # clean the junction stubs left behind
    return skel


def organizer_centreline(band, pixel_nm):
    """One clean centreline per organizer stroke: close + fill holes, skeletonise, prune short spurs."""
    if not band.any():
        return np.zeros(band.shape, bool)
    r = max(1, int(round(CLOSE_NM / pixel_nm)))
    solid = ndi.binary_fill_holes(ndi.binary_closing(band, structure=disk(r), iterations=1) | band)
    return prune_spurs(skeletonize(solid), max(2, int(round(SPUR_NM / pixel_nm))), ndi.distance_transform_edt(solid))


def side_ring(band, centre, pixel_nm, ring_gap_nm, ring_out_nm):
    """Ring outside the band, along its sides only. A ring pixel is dropped when its nearest centreline pixel is
    (next to) a free end of the line, i.e. it sits beyond the end of the stroke."""
    d_band = ndi.distance_transform_edt(~band) * pixel_nm
    ring = (~band) & (d_band > ring_gap_nm) & (d_band <= ring_out_nm)
    if not centre.any():
        return ring
    d_centre, (iy, ix) = ndi.distance_transform_edt(~centre, return_indices=True)
    ring &= d_centre * pixel_nm >= RING_MIN_FROM_CENTRE_NM
    end_zone = ndi.binary_dilation(endpoints(centre), structure=_EIGHT.astype(bool), iterations=2)
    ring &= ~end_zone[iy, ix]                                   # nearest centre pixel is an end -> it is a cap
    return ring


def make_target(labels, pixel_nm, core_radius_nm=CORE_RADIUS_NM, ring_gap_nm=RING_GAP_NM, ring_out_nm=RING_OUT_NM):
    """labels: dict from dataset.load_labels (organizer, bm_skel, notbm), or a single bool mask that is
    treated as an organizer band. Returns uint8 target with values 1 / 0 / 255."""
    if not isinstance(labels, dict):
        labels = {"organizer": np.asarray(labels) > 0}
    band = labels["organizer"]
    target = np.full(band.shape, IGNORE, np.uint8)
    org_centre = organizer_centreline(band, pixel_nm)
    team = labels.get("bm_skel", np.zeros(band.shape, bool))
    if team.any() and org_centre.any():                         # same membrane marked twice -> keep the teammate's
        org_centre &= ndi.distance_transform_edt(~team) * pixel_nm > SAME_LINE_NM
    centre = org_centre | team
    if band.any():
        ring = side_ring(band, organizer_centreline(band, pixel_nm), pixel_nm, ring_gap_nm, ring_out_nm)
        if team.any():                                          # and keep the ring away from teammate lines too
            ring &= ndi.distance_transform_edt(~team) * pixel_nm >= RING_MIN_FROM_CENTRE_NM
        target[ring] = NEG
    if "notbm" in labels:
        target[labels["notbm"]] = NEG
    if centre.any():                                            # positives last: they always win
        target[ndi.distance_transform_edt(~centre) * pixel_nm <= core_radius_nm] = POS
        target[centre] = POS
    return target


def overlay(image, target):
    """RGB picture: green = positive, magenta = negative ring, plain grey = ignored."""
    img = image if image.dtype == np.uint8 else (np.clip(image, 0, 1) * 255).astype(np.uint8)
    rgb = np.repeat(img[..., None], 3, axis=2).astype(np.float32)
    for value, colour in ((NEG, (255, 0, 255)), (POS, (0, 255, 0))):
        sel = target == value
        rgb[sel] = 0.5 * rgb[sel] + 0.5 * np.array(colour)
    return rgb.astype(np.uint8)
