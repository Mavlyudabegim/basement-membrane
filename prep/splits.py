"""Train/test folds by overlap group.

The same tissue appears at several zooms, so images are grouped by overlap (scripts/expected_inventory.csv,
column overlap_group). A whole group always sits on ONE side of a split. The 5 leave-one-group-out folds are
the 5 groups that contain organizer-annotated images:

    G1: group 0 (images 01-18, annotated 05, 11, 17)     G4: group 4 (24-26, annotated 26)
    G2: group 1 (32-39, annotated 38, 39)                G5: group 7 (28)
    G3: group 2 (40-46, annotated 44, 46)

Groups 3 (19-23), 5 (29-31) and 6 (27) have no organizer labels: fold "blind". Keep them for a final check on
teammate labels only. SBF-SEM slices get fold "sbf".

Teammate tiles of split "test" (images 20, 22, 27, 30) are blind test: those images never train, whatever group.

splits.csv columns: name, modality, overlap_group, fold, labeled (organizer paint or a teammate tile),
blind_test_tile (image carries a teammate test tile).
To train for fold G2: train on rows with labeled, not blind_test_tile and fold not in {"G2", "blind", "sbf"};
score on fold == "G2". train_eval_names() does exactly that.
"""
import pandas as pd
from . import dataset

GROUP_TO_FOLD = {"0": "G1", "1": "G2", "2": "G3", "4": "G4", "7": "G5"}


def make_splits():
    inv = dataset.inventory()
    blind = set(dataset.test_images())
    rows = []
    for r in inv.itertuples():
        if r.modality == "SBF":
            fold = "sbf"
        else:
            fold = GROUP_TO_FOLD.get(r.overlap_group, "blind")
        rows.append(dict(name=r.name, modality=r.modality, overlap_group=r.overlap_group, fold=fold,
                         labeled=dataset.has_labels(r.name), blind_test_tile=r.name in blind))
    return pd.DataFrame(rows)


def train_eval_names(splits, fold):
    """(train names, eval names) for one leave-one-group-out fold, labelled images only."""
    lab = splits[splits.labeled & (splits.modality == "TEM")]
    train = lab[~lab.fold.isin([fold, "blind", "sbf"]) & ~lab.blind_test_tile].name.tolist()
    evaluate = lab[lab.fold == fold].name.tolist()
    return train, evaluate
