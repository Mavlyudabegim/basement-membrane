"""Probability map -> BM centreline (threshold, close, skeletonize, prune spurs, drop short pieces). Used by the evaluation."""
from dataclasses import dataclass, field
import numpy as np, cv2, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
from scipy import ndimage as ndi
from skimage.morphology import skeletonize, remove_small_holes

PARAMS = dict(smooth_nm=15, close_nm=30, min_len_nm=400, spur_nm=150)   # evaluation defaults
K8 = np.ones((3, 3), np.uint8)
NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


@dataclass
class Segment:
    id: int
    xy: np.ndarray           # (n,2) ordered x,y pixel coordinates
    length_nm: float = 0.0


@dataclass
class Centreline:
    skeleton: np.ndarray                 # bool
    segments: list = field(default_factory=list)
    endpoints: np.ndarray = None         # (m,2) x,y of free ends of the (pruned) skeleton
    total_length_nm: float = 0.0


def _nbcount(sk):
    return ndi.convolve(sk.astype(np.uint8), K8, mode="constant") * sk - sk


def _step_len(p, q, px):
    return px * (1.4142 if (p[0] != q[0] and p[1] != q[1]) else 1.0)


def prune_spurs(sk, px, spur_nm, passes=2):
    sk = sk.copy(); H, W = sk.shape
    for _ in range(passes):
        nb = _nbcount(sk); ends = np.argwhere(sk & (nb == 1)); changed = False
        for y, x in ends:
            if not sk[y, x]:
                continue
            path = [(y, x)]; L = 0.0; prev = None; cur = (y, x); hit_junction = False
            while True:
                nxt = []
                for dy, dx in NB:
                    q = (cur[0] + dy, cur[1] + dx)
                    if 0 <= q[0] < H and 0 <= q[1] < W and sk[q] and q != prev and q not in path[-3:]:
                        nxt.append(q)
                if len(nxt) == 0:
                    break
                if len(nxt) > 1 or nb[nxt[0]] >= 3:
                    hit_junction = True; break
                L += _step_len(cur, nxt[0], px); prev = cur; cur = nxt[0]; path.append(cur)
                if L > spur_nm:
                    break
            if hit_junction and L < spur_nm:
                for p in path:
                    sk[p] = False
                changed = True
        if not changed:
            break
        sk = skeletonize(sk)
    return sk


def order_component(pts):
    """Order the pixels of a thin 8-connected component into a path (endpoint start if any)."""
    S = {tuple(p) for p in pts}
    def nbs(p): return [(p[0] + dy, p[1] + dx) for dy, dx in NB if (p[0] + dy, p[1] + dx) in S]
    start = next((p for p in S if len(nbs(p)) == 1), next(iter(S)))
    path = [start]; seen = {start}; cur = start
    while True:
        cand = [q for q in nbs(cur) if q not in seen]
        if not cand:
            break
        # prefer 4-neighbours (shorter step)
        cand.sort(key=lambda q: abs(q[0] - cur[0]) + abs(q[1] - cur[1]))
        cur = cand[0]; path.append(cur); seen.add(cur)
    return np.array([(x, y) for y, x in path], float)


def path_length_nm(xy, px):
    if len(xy) < 2:
        return 0.0
    d = np.diff(xy, axis=0)
    return float(np.hypot(d[:, 0], d[:, 1]).sum() * px)


def extract_centreline(prob, gate, safe_neg, px, thr, smooth_nm=15, close_nm=30, min_len_nm=400, spur_nm=150):
    s = max(smooth_nm / px, 2.0)    # at least 2 px so coarse images (15 nm/px) are not jagged
    ps = ndi.gaussian_filter(prob, s)
    m = (ps > thr) & gate & ~safe_neg
    k = max(int(round(close_nm / px)), 1)
    if k > 1:
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))).astype(bool) & gate
    m = remove_small_holes(m, max(int((100 / px) ** 2), 4))
    sk = skeletonize(m)
    sk = prune_spurs(sk, px, spur_nm)
    # remove short components (length by pixel count, diag-aware approximation)
    lab, n = ndi.label(sk, structure=np.ones((3, 3)))
    if n:
        cnt = ndi.sum(sk, lab, index=np.arange(1, n + 1)) * px * 1.1
        keep = np.zeros(n + 1, bool); keep[1:] = cnt >= min_len_nm
        sk = keep[lab]
    return build_segments(sk, px)


def build_segments(sk, px):
    nb = _nbcount(sk)
    junction = sk & (nb >= 3)
    jd = ndi.binary_dilation(junction, structure=np.ones((3, 3))) & sk       # drop junction neighbourhood so branches separate
    seg_mask = sk & ~jd
    lab, n = ndi.label(seg_mask, structure=np.ones((3, 3)))
    segs = []; sid = 0
    objs = ndi.find_objects(lab)
    for i, sl in enumerate(objs, start=1):
        yy, xx = np.nonzero(lab[sl] == i)
        if len(yy) < 3:
            continue
        pts = np.stack([yy + sl[0].start, xx + sl[1].start], 1)
        xy = order_component(pts)
        if len(xy) < 3:
            continue
        sid += 1; segs.append(Segment(sid, xy, path_length_nm(xy, px)))
    ends = np.argwhere(sk & (nb == 1))
    total = float(sk.sum() * px * 1.1)       # diag-aware approx
    total = sum(s.length_nm for s in segs) if segs else 0.0
    return Centreline(sk, segs, ends[:, ::-1].copy() if len(ends) else np.zeros((0, 2), int), total)
