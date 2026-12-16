"""Write splits.csv (repo root): one row per image with its overlap group and fold. Commit the result.

    python scripts/make_splits.py

Re-run after teammates add labels (the 'labeled' column changes). See prep/splits.py for the fold rules.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from prep import splits   # noqa: E402

if __name__ == "__main__":
    df = splits.make_splits()
    df.to_csv(ROOT / "splits.csv", index=False)
    tem = df[df.modality == "TEM"]
    print(tem.groupby("fold").agg(images=("name", "size"), labeled=("labeled", "sum")).to_string())
    for fold in ["G1", "G2", "G3", "G4", "G5"]:
        tr, ev = splits.train_eval_names(df, fold)
        print(f"{fold}: train on {len(tr)} labelled images, score on {len(ev)}: {', '.join(n[-2:] for n in ev)}")
    print(f"-> {ROOT / 'splits.csv'}")
