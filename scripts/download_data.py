"""Download the challenge data from NOMAD into the data folder (config.toml: data_dir, default ./data).

    python scripts/download_data.py                 # TEM + SBF-SEM TIFs (~400 MB), what the code needs
    python scripts/download_data.py --nxs           # also the NeXus files (~340 MB more)
    python scripts/download_data.py --dest D:/bm_data --dry-run

Public data (CC BY 4.0), no login. Files that already exist with the right size are skipped, so you can
re-run it after an interruption. Only the Python standard library is used.
"""
import argparse, json, sys, time, urllib.parse, urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import data_dir   # noqa: E402

UPLOAD = "NE1mfyAZTMGXYMzBg_bhCQ"
BASES = ["https://nomad.physik.hu-berlin.de/nomad-oasis/api/v1",
         "https://nomad.physik.hu-berlin.de/backend/api/v1"]
TIF_DIRS = ["TEM_TIF_files", "SBFSEM TIF_Files"]
NXS_DIRS = ["TEM_nxs_files", "SEM_nxs_files"]


def _get(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "bm-hackathon-downloader"})
    return urllib.request.urlopen(req, timeout=timeout)


def pick_base():
    for b in BASES:
        try:
            with _get(f"{b}/uploads/{UPLOAD}/rawdir/?page_size=1", timeout=30) as r:
                json.load(r)
            return b
        except Exception as e:  # try the next mirror of the API
            print(f"  {b}: {e}")
    sys.exit("NOMAD API not reachable (check network / proxy).")


def list_dir(base, path):
    out, page = [], 1
    while True:
        q = urllib.parse.quote(path)
        with _get(f"{base}/uploads/{UPLOAD}/rawdir/{q}?include_entry_info=false&page_size=100&page={page}") as r:
            j = json.load(r)
        out += [(f"{path}/{c['name']}", c["size"]) for c in j["directory_metadata"]["content"] if c["is_file"]]
        if len(out) >= j["pagination"]["total"] or not j["directory_metadata"]["content"]:
            return out
        page += 1


def download(base, rel, size, dest, dry):
    f = dest / rel
    if f.exists() and f.stat().st_size == size:
        return "skip"
    if dry:
        return "would get"
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(f.suffix + ".part")
    for attempt in range(3):
        try:
            with _get(f"{base}/uploads/{UPLOAD}/raw/{urllib.parse.quote(rel)}", timeout=300) as r, open(tmp, "wb") as fh:
                while chunk := r.read(1 << 20):
                    fh.write(chunk)
            if tmp.stat().st_size != size:
                raise IOError(f"size {tmp.stat().st_size} != {size}")
            tmp.replace(f)
            return "ok"
        except Exception as e:
            print(f"    retry {attempt + 1}: {e}")
            time.sleep(3)
    return "FAILED"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", help="target folder (default: data_dir from config)")
    ap.add_argument("--nxs", action="store_true", help="also download the NeXus (.nxs) files")
    ap.add_argument("--no-tif", action="store_true", help="skip the TIF folders")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    dest = Path(a.dest).expanduser() if a.dest else data_dir()
    base = pick_base()
    dirs = ([] if a.no_tif else TIF_DIRS) + (NXS_DIRS if a.nxs else [])
    files = [(p, s) for d in dirs for p, s in list_dir(base, d)]
    print(f"{len(files)} files, {sum(s for _, s in files) / 1e6:.0f} MB -> {dest}")
    bad = []
    for i, (rel, size) in enumerate(files, 1):
        st = download(base, rel, size, dest, a.dry_run)
        print(f"[{i:3d}/{len(files)}] {st:9s} {rel}")
        if st == "FAILED":
            bad.append(rel)
    if bad:
        sys.exit(f"{len(bad)} downloads failed; re-run to retry: {bad}")
    print("done. Next: python scripts/check_data.py")


if __name__ == "__main__":
    main()
