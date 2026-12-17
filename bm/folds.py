"""Overlap groups and the leave-one-group-out (LOGO) folds of the 9 organizer-annotated images.

Same field at several zooms = same overlap group; train/test must never split a group. The groups come from
scripts/expected_inventory.csv; the fold names G1-G5 are the five groups that contain an annotated image.
"""
from . import io as bio

TEM_ANN = ["05", "11", "17", "26", "28", "38", "39", "44", "46"]       # images with an organizer mask
FOLDS = {"G1": ["05", "11", "17"], "G2": ["38", "39"], "G3": ["44", "46"], "G4": ["26"], "G5": ["28"]}
TEST_IMAGES = ["20", "22", "27", "30"]                                  # blind test tiles (hand labels, never trained on)


def full_name(t):
    return t if t.startswith("Os80") else "Os80_IIb_" + t


def _groups():
    inv = bio.inventory()
    return {r.name[-2:]: str(r.overlap_group) for r in inv.itertuples()}


def group_of(t):
    """Overlap group id (string) of an image given as '05' or 'Os80_IIb_05'."""
    return _groups()[t[-2:]]


def fold_of(t):
    """Fold name G1..G5 of an annotated image, None otherwise."""
    return next((k for k, v in FOLDS.items() if t[-2:] in v), None)


def group_fold(t):
    """Fold name of ANY image whose overlap group contains an annotated image (e.g. 08 -> G1), else None."""
    g = group_of(t)
    return next((k for k, v in FOLDS.items() if group_of(v[0]) == g), None)


def _check():
    """FOLDS must be exactly the annotated images grouped by the inventory's overlap_group."""
    inv = bio.inventory(); ann = sorted(inv[inv.ann_file.notna()].name.str[-2:])
    assert ann == sorted(TEM_ANN), (ann, TEM_ANN)
    by_group = {}
    for t in TEM_ANN:
        by_group.setdefault(group_of(t), []).append(t)
    assert sorted(map(sorted, by_group.values())) == sorted(map(sorted, FOLDS.values())), (by_group, FOLDS)


_check()
