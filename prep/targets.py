"""Training targets from all labels of one image. All sizes in nm, converted with the image's own pixel size.

    1   positive: BM centrelines widened to ~30 nm (radius 15 nm). Centrelines = skeleton of the organizers'
        red band + the teammate's bm_skel.
    0   negative: (a) a ring 10-200 nm OUTSIDE the organizers' band and >= 60 nm from any centreline (there sit the
        dark cell membranes that look like BM), and (b) the teammate's notbm. A negative never overrides a positive.
    255 ignore: everything else. Unmarked does not mean "not BM": the organizers marked only part of the BM.

At coarse pixel sizes (image 05: 15.6 nm/px) a 15 nm radius is less than a pixel, so the target is the 1-px
centreline itself. Caveat: where two BMs run in parallel (air side and blood side apart), the ring of a marked one
can cover an unmarked one. Check the overlays.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

POS, NEG, IGNORE = 1, 0, 255
CORE_RADIUS_NM = 15.0
RING_GAP_NM, RING_OUT_NM, RING_MIN_FROM_CENTRE_NM = 10.0, 200.0, 60.0


def make_target(labels, pixel_nm, core_radius_nm=CORE_RADIUS_NM, ring_gap_nm=RING_GAP_NM, ring_out_nm=RING_OUT_NM):
    """labels: dict from dataset.load_labels (organizer, bm_skel, notbm), or a single bool mask that is
    treated as an organizer band. Returns uint8 target with values 1 / 0 / 255."""
    if not isinstance(labels, dict):
        labels = {"organizer": np.asarray(labels) > 0}
    band = labels["organizer"]
    centre = skeletonize(band) if band.any() else np.zeros(band.shape, bool)
    if "bm_skel" in labels:
        centre = centre | labels["bm_skel"]
    target = np.full(band.shape, IGNORE, np.uint8)
    if not centre.any() and not labels.get("notbm", np.zeros(1, bool)).any():
        return target
    d_centre = ndi.distance_transform_edt(~centre) * pixel_nm if centre.any() else np.full(band.shape, np.inf)
    if band.any():
        d_band = ndi.distance_transform_edt(~band) * pixel_nm     # nm outside the painted band (0 inside)
        ring = (~band) & (d_band > ring_gap_nm) & (d_band <= ring_out_nm) & (d_centre >= RING_MIN_FROM_CENTRE_NM)
        target[ring] = NEG
    if "notbm" in labels:
        target[labels["notbm"]] = NEG
    target[d_centre <= max(core_radius_nm, 0)] = POS                   # positives last: they always win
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
