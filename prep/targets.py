"""Training targets from a (partial) BM mask. All sizes in nm, converted with the image's own pixel size.

    1   positive: the mask's centreline (skeleton), widened to ~30 nm (radius 15 nm)
    0   negative: a ring 10-200 nm OUTSIDE the painted band and >= 60 nm from the centreline
        (there sit the two dark cell membranes that look like BM: the main confusers)
    255 ignore: everything else, including the rest of the painted band and all unmarked tissue,
        because unmarked does not mean "not BM" (the organizers marked only part of the BM)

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


def make_target(mask, pixel_nm, core_radius_nm=CORE_RADIUS_NM, ring_gap_nm=RING_GAP_NM, ring_out_nm=RING_OUT_NM):
    """mask: 2-D array, nonzero = labelled BM. Returns uint8 target with values 1 / 0 / 255."""
    band = np.asarray(mask) > 0
    target = np.full(band.shape, IGNORE, np.uint8)
    if not band.any():
        return target
    centre = skeletonize(band)
    d_centre = ndi.distance_transform_edt(~centre) * pixel_nm     # nm to the nearest centreline pixel
    d_band = ndi.distance_transform_edt(~band) * pixel_nm         # nm outside the painted band (0 inside)
    ring = (~band) & (d_band > ring_gap_nm) & (d_band <= ring_out_nm) & (d_centre >= RING_MIN_FROM_CENTRE_NM)
    target[ring] = NEG
    target[centre | (band & (d_centre <= core_radius_nm))] = POS
    return target


def overlay(image, target):
    """RGB picture: green = positive, magenta = negative ring, plain grey = ignored."""
    img = image if image.dtype == np.uint8 else (np.clip(image, 0, 1) * 255).astype(np.uint8)
    rgb = np.repeat(img[..., None], 3, axis=2).astype(np.float32)
    for value, colour in ((NEG, (255, 0, 255)), (POS, (0, 255, 0))):
        sel = target == value
        rgb[sel] = 0.5 * rgb[sel] + 0.5 * np.array(colour)
    return rgb.astype(np.uint8)
