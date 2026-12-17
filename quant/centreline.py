"""Probability map -> basement-membrane centrelines, measured in nm.

Steps (all sizes are given in nm and turned into pixels per image, nothing is resampled):
  1. smooth the probability map a little and threshold it (thr, about 0.5)
  2. thin the band to a 1-pixel centreline (skeleton)
  3. cut off spurs: side twigs shorter than spur_nm (about 50 nm)
  4. bridge short gaps: two loose ends closer than max_gap_nm (about 200 nm) that point at each other, with enough
     membrane probability on the straight line between them (median >= support_frac x thr, so 0.25 at thr 0.5).
     Bridges are kept apart so they can be shown and counted.
  5. cut the centreline into segments (pieces between junctions and ends) and drop chains shorter than min_len_nm
  6. count breaks before and after bridging, so real breaks are never hidden

Words used in the outputs
  segment   one unbranched stretch of centreline (between ends and junctions). Thickness will be measured along these.
  piece     one connected centreline BEFORE bridging (may contain junctions, so one piece can hold several segments)
  chain     one connected centreline AFTER bridging (pieces joined by bridges)
  open end  a loose end inside the image (not at the border). Every break makes two open ends, so gaps = open ends / 2.
            Ends within edge_nm of the image border are "edge" ends: the membrane just leaves the field, not a gap.

Use:
    from quant.centreline import Params, extract
    res = extract(prob, px_nm, Params(thr=0.5))
    res.segments[0].xy, .tangent, .arc_nm      # per-point coordinates and direction, ready for thickness
    res.summary()                              # dict of per-image numbers
"""
from dataclasses import dataclass, field, asdict

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.draw import line as draw_line
from skimage.morphology import remove_small_holes, skeletonize

K8 = np.ones((3, 3), bool)
# 8 neighbours in circular order (N, NE, E, SE, S, SW, W, NW) as (dy, dx)
RING = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
NB8 = RING


@dataclass
class Params:
    thr: float = 0.5              # probability threshold (the fold-chosen one is about 0.5)
    smooth_nm: float = 15.0       # Gaussian smoothing of the probability map before thresholding
    min_smooth_px: float = 1.0    # ... but at least this many pixels (coarse images)
    hole_nm: float = 100.0        # fill holes smaller than hole_nm x hole_nm inside the band (stops little loops)
    spur_nm: float = 50.0         # side twigs shorter than this are cut off
    min_len_nm: float = 300.0     # chains (after bridging) shorter than this are dropped as noise
    edge_nm: float = 50.0         # ends this close to the image border (and at least 3 px) are "edge" ends, not gaps
    max_gap_nm: float = 200.0     # longest gap that may be bridged
    max_angle_deg: float = 30.0   # each end must point at the other end within this angle
    dir_nm: float = 80.0          # length of centreline behind an end used to measure the end's direction
    support_frac: float = 0.5     # bridge only if the median raw probability on the gap >= support_frac * thr
    path_smooth_nm: float = 10.0  # smoothing of the pixel staircase before measuring length and direction

    def px(self, nm, px_nm, minimum=0.0):
        return max(nm / px_nm, minimum)


@dataclass
class Segment:
    id: int
    piece: int                    # piece id (before bridging)
    chain: int = 0                # chain id (after bridging)
    pix: np.ndarray = None        # (n, 2) ordered pixel coordinates (x, y), integers
    xy: np.ndarray = None         # (n, 2) smoothed coordinates (x, y) in pixels, sub-pixel
    tangent: np.ndarray = None    # (n, 2) unit direction (dx, dy) along the segment at each point
    arc_nm: np.ndarray = None     # (n,) distance from the start of the segment in nm
    length_nm: float = 0.0
    closed: bool = False          # a ring with no ends
    start_type: str = ""          # free / edge / junction / bridged / ring
    end_type: str = ""
    mean_prob: float = float("nan")

    @property
    def normal(self):
        """Unit normal at each point (rotate the tangent by 90 degrees): the direction thickness is measured in."""
        return np.stack([-self.tangent[:, 1], self.tangent[:, 0]], 1)


@dataclass
class Bridge:
    a: tuple                      # (x, y) of the two ends that were joined
    b: tuple
    length_nm: float
    angle_a: float                # degrees between end a's direction and the gap
    angle_b: float
    support: float                # median raw probability on the gap (between the two ends)
    pix: np.ndarray = None        # (n, 2) x, y pixels of the drawn bridge


@dataclass
class Result:
    px_nm: float
    shape: tuple
    params: Params
    skeleton: np.ndarray = None           # bool, pruned centreline before bridging (dropped chains removed)
    bridge_mask: np.ndarray = None        # bool, bridge pixels
    segments: list = field(default_factory=list)
    bridges: list = field(default_factory=list)
    open_ends_before: np.ndarray = None   # (m, 2) x, y
    open_ends_after: np.ndarray = None
    edge_ends: np.ndarray = None
    piece_len_nm: dict = field(default_factory=dict)
    chain_len_nm: dict = field(default_factory=dict)   # detected + bridged length per chain

    def summary(self):
        det = sum(self.piece_len_nm.values())
        br = sum(b.length_nm for b in self.bridges)
        um = det / 1000.0
        per10 = (lambda n: 10.0 * n / um) if um > 0 else (lambda n: float("nan"))
        gb, ga = len(self.open_ends_before) / 2.0, len(self.open_ends_after) / 2.0
        return dict(
            px_nm=self.px_nm,
            thr=self.params.thr,
            total_length_um=um,                              # detected membrane only (bridges not included)
            bridged_length_um=br / 1000.0,
            n_segments=len(self.segments),
            n_pieces_before=len(self.piece_len_nm),
            n_chains_after=len(self.chain_len_nm),
            n_bridges=len(self.bridges),
            continuity_before=max(self.piece_len_nm.values()) / det if det else float("nan"),
            continuity_after=max(self.chain_len_nm.values()) / (det + br) if det else float("nan"),
            open_ends_before=len(self.open_ends_before),
            open_ends_after=len(self.open_ends_after),
            edge_ends=len(self.edge_ends),
            gaps_before=gb,
            gaps_after=ga,
            gaps_per_10um_before=per10(gb),
            gaps_per_10um_after=per10(ga),
        )


# ----------------------------------------------------------------------------------------------- skeleton helpers

def _codes(sk):
    """8-bit neighbour code per pixel (bit i = RING[i] neighbour is on)."""
    s = np.pad(sk, 1).astype(np.uint8)
    H, W = sk.shape
    code = np.zeros((H, W), np.uint8)
    for i, (dy, dx) in enumerate(RING):
        code |= s[1 + dy:1 + dy + H, 1 + dx:1 + dx + W] << i
    return code


_CN = np.array([sum(((c >> i) & 1) == 0 and ((c >> ((i + 1) % 8)) & 1) == 1 for i in range(8)) for c in range(256)], np.uint8)
_DEG = np.array([bin(c).count("1") for c in range(256)], np.uint8)


def ends_and_junctions(sk):
    """End pixels (one neighbour arm) and junction pixels (three or more arms), by the crossing number."""
    c = _codes(sk)
    cn, deg = _CN[c], _DEG[c]
    ends = sk & ((cn == 1) | (deg == 0))
    junc = sk & (cn >= 3)
    return ends, junc


def prune_spurs(sk, spur_px):
    """Cut twigs shorter than spur_px that hang off a junction. Classic pruning: eat ends spur_px times, then let the
    surviving ends grow back along the original skeleton the same number of steps (so real line ends keep their length).
    Short isolated bits (< 2 x spur_px) disappear too; they are noise at this scale."""
    k = int(np.ceil(spur_px))
    if k <= 0:
        return sk.copy()
    cur = sk.copy()
    for _ in range(k):
        e, _ = ends_and_junctions(cur)
        if not e.any():
            break
        cur &= ~e
    grow = ends_and_junctions(cur)[0]
    keep = cur.copy()
    for _ in range(k):
        grow = ndi.binary_dilation(grow, K8) & sk & ~keep
        if not grow.any():
            break
        keep |= grow
    return skeletonize(keep)


def _walk(sk, start, max_steps, banned=None):
    """Follow a thin line from `start` (y, x) for up to max_steps pixels; stop at a fork. Returns list of (y, x)."""
    H, W = sk.shape
    path = [start]
    seen = {start}
    cur = start
    for _ in range(max_steps):
        nxt = [(cur[0] + dy, cur[1] + dx) for dy, dx in NB8]
        nxt = [q for q in nxt if 0 <= q[0] < H and 0 <= q[1] < W and sk[q] and q not in seen
               and (banned is None or not banned[q])]
        if not nxt:
            break
        if len(nxt) > 1:
            # a step to a 4-neighbour and to the diagonal next to it is one arm; more than that is a fork
            four = [q for q in nxt if abs(q[0] - cur[0]) + abs(q[1] - cur[1]) == 1]
            if len(four) == 1 and all(max(abs(q[0] - four[0][0]), abs(q[1] - four[0][1])) <= 1 for q in nxt):
                nxt = four
            else:
                break
        cur = nxt[0]
        path.append(cur)
        seen.add(cur)
    return path


def end_direction(sk, end_yx, n_px):
    """Unit vector (x, y) pointing OUT of the line at an end, from the principal axis of the last n_px pixels.
    None if the line behind the end is shorter than 3 pixels."""
    path = _walk(sk, tuple(end_yx), max(int(round(n_px)), 3))
    if len(path) < 3:
        return None
    p = np.array([(x, y) for y, x in path], float)
    c = p.mean(0)
    _, _, vt = np.linalg.svd(p - c, full_matrices=False)
    d = vt[0]
    if np.dot(d, p[0] - c) < 0:
        d = -d
    return d / np.linalg.norm(d)


def order_pixels(mask_pts):
    """Order the (y, x) pixels of one thin unbranched component into a path. Returns (path (n,2) y,x ; closed)."""
    S = {tuple(p) for p in mask_pts}

    def nbs(p):
        return [(p[0] + dy, p[1] + dx) for dy, dx in NB8 if (p[0] + dy, p[1] + dx) in S]

    deg1 = [p for p in S if len(nbs(p)) <= 1]
    closed = not deg1
    start = min(deg1) if deg1 else min(S)
    path, seen, cur = [start], {start}, start
    while True:
        cand = [q for q in nbs(cur) if q not in seen]
        if not cand:
            break
        cand.sort(key=lambda q: abs(q[0] - cur[0]) + abs(q[1] - cur[1]))     # 4-neighbour first
        cur = cand[0]
        path.append(cur)
        seen.add(cur)
    closed = closed and len(path) > 3 and max(abs(path[0][0] - path[-1][0]), abs(path[0][1] - path[-1][1])) <= 1
    return np.array(path, int), closed


def smooth_path(xy, sigma_px, closed=False):
    """Smooth a pixel staircase; returns smoothed xy, unit tangents, cumulative arc length in pixels."""
    xy = xy.astype(float)
    if len(xy) >= 3 and sigma_px > 0:
        mode = "wrap" if closed else "nearest"
        s = np.stack([ndi.gaussian_filter1d(xy[:, i], sigma_px, mode=mode) for i in range(2)], 1)
    else:
        s = xy.copy()
    if len(s) >= 2:
        t = np.gradient(s, axis=0)
        n = np.linalg.norm(t, axis=1, keepdims=True)
        t = np.where(n > 0, t / np.maximum(n, 1e-9), np.array([[1.0, 0.0]]))
        steps = np.r_[0.0, np.hypot(*np.diff(s, axis=0).T)]
    else:
        t = np.array([[1.0, 0.0]] * len(s))
        steps = np.zeros(len(s))
    arc = np.cumsum(steps)
    if closed and len(s) >= 2:
        arc_total = arc[-1] + np.hypot(*(s[0] - s[-1]))
    else:
        arc_total = arc[-1] if len(arc) else 0.0
    return s, t, arc, arc_total


# ----------------------------------------------------------------------------------------------- union-find

class _UF:
    def __init__(self, ids):
        self.p = {i: i for i in ids}

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


# ----------------------------------------------------------------------------------------------- main steps

def threshold(prob, px_nm, p: Params):
    """Smoothed probability and the thresholded band (bool)."""
    ps = ndi.gaussian_filter(prob.astype(np.float32), p.px(p.smooth_nm, px_nm, p.min_smooth_px))
    band = ps > p.thr
    hole_px = int((p.hole_nm / px_nm) ** 2)
    if hole_px >= 1:
        band = remove_small_holes(band, max_size=hole_px) if _has_max_size() else remove_small_holes(band, hole_px)
    return ps, band


def _has_max_size():
    import inspect
    return "max_size" in inspect.signature(remove_small_holes).parameters


def find_bridges(sk, prob, piece_lab, open_ends, px_nm, p: Params):
    """Pick gaps to bridge. open_ends: (m, 2) y, x of loose ends inside the image. Returns list of Bridge."""
    if len(open_ends) < 2:
        return []
    dirs = [end_direction(sk, e, p.px(p.dir_nm, px_nm, 3)) for e in open_ends]
    xy = open_ends[:, ::-1].astype(float)
    pairs = cKDTree(xy).query_pairs(p.max_gap_nm / px_nm)
    cos_max = np.cos(np.deg2rad(p.max_angle_deg))
    need = p.support_frac * p.thr
    cands = []
    for i, j in pairs:
        if dirs[i] is None or dirs[j] is None:
            continue
        v = xy[j] - xy[i]
        d = float(np.hypot(*v))
        if d == 0:
            continue
        u = v / d
        ci, cj = float(np.dot(dirs[i], u)), float(np.dot(dirs[j], -u))
        if ci < cos_max or cj < cos_max:
            continue
        rr, cc = draw_line(int(open_ends[i][0]), int(open_ends[i][1]), int(open_ends[j][0]), int(open_ends[j][1]))
        inner = slice(1, -1) if len(rr) > 2 else slice(0, 0)
        sup = float(np.median(prob[rr[inner], cc[inner]])) if len(rr) > 2 else float(prob[rr, cc].min())
        if sup < need:
            continue
        ai, aj = np.degrees(np.arccos(np.clip(ci, -1, 1))), np.degrees(np.arccos(np.clip(cj, -1, 1)))
        score = d * (1.0 + (ai + aj) / (2 * p.max_angle_deg))
        cands.append((score, i, j, d, ai, aj, sup, np.stack([cc, rr], 1)))
    cands.sort(key=lambda c: c[0])
    uf = _UF(list(np.unique(piece_lab[open_ends[:, 0], open_ends[:, 1]])))
    used, out = set(), []
    for score, i, j, d, ai, aj, sup, pix in cands:
        if i in used or j in used:
            continue
        a, b = piece_lab[tuple(open_ends[i])], piece_lab[tuple(open_ends[j])]
        if uf.find(a) == uf.find(b):          # would close a loop: do not bridge
            continue
        uf.union(a, b)
        used.update((i, j))
        out.append(Bridge(tuple(int(v) for v in xy[i]), tuple(int(v) for v in xy[j]), d * px_nm, float(ai), float(aj), sup, pix))
    return out


def split_segments(sk, px_nm, p: Params, prob=None):
    """Cut a skeleton into unbranched segments. Junction pixels and their direct neighbours are cut out so that
    branches separate; their pixels are counted in the piece length but belong to no segment."""
    ends, junc = ends_and_junctions(sk)
    zone = ndi.binary_dilation(junc, K8) & sk
    seg_mask = sk & ~zone
    lab, n = ndi.label(seg_mask, K8)
    near_zone = ndi.binary_dilation(zone, K8)
    sig = p.px(p.path_smooth_nm, px_nm, 1.0)
    segs = []
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None:
            continue
        yy, xx = np.nonzero(lab[sl] == i)
        pts = np.stack([yy + sl[0].start, xx + sl[1].start], 1)
        path, closed = order_pixels(pts)
        pix = path[:, ::-1]
        s, t, arc, total = smooth_path(pix, sig, closed)
        seg = Segment(id=len(segs) + 1, piece=0, pix=pix, xy=s, tangent=t, arc_nm=arc * px_nm,
                      length_nm=float(total * px_nm) if len(pix) > 1 else px_nm, closed=closed)
        if prob is not None:
            seg.mean_prob = float(prob[path[:, 0], path[:, 1]].mean())
        if closed:
            seg.start_type = seg.end_type = "ring"
        else:
            seg.start_type = "junction" if near_zone[tuple(path[0])] else "free"
            seg.end_type = "junction" if near_zone[tuple(path[-1])] else "free"
        segs.append(seg)
    return segs, zone


def extract(prob, px_nm, params: Params = None):
    """Full pipeline for one image. prob: 2-D probability map (0-1) on the image grid; px_nm: nm per pixel."""
    p = params or Params()
    prob = np.asarray(prob, np.float32)
    H, W = prob.shape
    res = Result(px_nm=float(px_nm), shape=(H, W), params=p)

    # 1-3: threshold, skeleton, spurs
    ps, band = threshold(prob, px_nm, p)
    sk = skeletonize(band)
    sk = prune_spurs(sk, p.spur_nm / px_nm)
    # drop tiny crumbs (< 3 px) that cannot have a direction
    lab, n = ndi.label(sk, K8)
    if n:
        sizes = np.bincount(lab.ravel())
        sk &= sizes[lab] >= 3
    piece_lab, n_pieces = ndi.label(sk, K8)

    # loose ends: inside the image -> open; near the border -> edge
    ends, _ = ends_and_junctions(sk)
    e = np.argwhere(ends)
    m = max(int(np.ceil(p.edge_nm / px_nm)), 3)
    at_edge = (e[:, 0] < m) | (e[:, 1] < m) | (e[:, 0] >= H - m) | (e[:, 1] >= W - m) if len(e) else np.zeros(0, bool)
    open_e, edge_e = e[~at_edge], e[at_edge]

    # 4: bridges
    bridges = find_bridges(sk, prob, piece_lab, open_e, px_nm, p)

    # 5: segments, pieces, chains
    segs, zone = split_segments(sk, px_nm, p, prob)
    piece_len = {}
    for s in segs:
        s.piece = int(piece_lab[s.pix[0, 1], s.pix[0, 0]])
        piece_len[s.piece] = piece_len.get(s.piece, 0.0) + s.length_nm
    zl = piece_lab[zone]
    for k, c in zip(*np.unique(zl, return_counts=True)):
        piece_len[int(k)] = piece_len.get(int(k), 0.0) + c * px_nm
    uf = _UF(list(piece_len) + [int(piece_lab[b.a[1], b.a[0]]) for b in bridges] + [int(piece_lab[b.b[1], b.b[0]]) for b in bridges])
    for b in bridges:
        uf.union(int(piece_lab[b.a[1], b.a[0]]), int(piece_lab[b.b[1], b.b[0]]))
    chain_len = {}
    for k, L in piece_len.items():
        c = uf.find(k)
        chain_len[c] = chain_len.get(c, 0.0) + L
    for b in bridges:
        c = uf.find(int(piece_lab[b.a[1], b.a[0]]))
        chain_len[c] = chain_len.get(c, 0.0) + b.length_nm

    # drop short chains (judged on detected length plus bridges)
    keep_chain = {c for c, L in chain_len.items() if L >= p.min_len_nm}
    keep_piece = {k for k in piece_len if uf.find(k) in keep_chain}
    segs = [s for s in segs if s.piece in keep_piece]
    bridges = [b for b in bridges if uf.find(int(piece_lab[b.a[1], b.a[0]])) in keep_chain]
    piece_len = {k: v for k, v in piece_len.items() if k in keep_piece}
    chain_len = {c: v for c, v in chain_len.items() if c in keep_chain}

    # renumber pieces and chains 1..n in a stable order, mark bridged ends
    pmap = {k: i + 1 for i, k in enumerate(sorted(piece_len))}
    cmap = {c: i + 1 for i, c in enumerate(sorted(chain_len))}
    bridged_pts = {tuple(b.a) for b in bridges} | {tuple(b.b) for b in bridges}
    for i, s in enumerate(segs, start=1):
        s.id = i
        s.chain = cmap[uf.find(s.piece)]
        s.piece = pmap[s.piece]
        if not s.closed:
            for attr, q in (("start_type", s.pix[0]), ("end_type", s.pix[-1])):
                if getattr(s, attr) == "free":
                    t = tuple(int(v) for v in q)
                    if t in bridged_pts:
                        setattr(s, attr, "bridged")
                    elif q[1] < m or q[0] < m or q[1] >= H - m or q[0] >= W - m:
                        setattr(s, attr, "edge")

    kept = np.isin(piece_lab, [k for k in keep_piece]) if keep_piece else np.zeros_like(sk)
    def _kept(pts):
        return pts[kept[pts[:, 0], pts[:, 1]]] if len(pts) else pts.reshape(0, 2)
    open_k, edge_k = _kept(open_e), _kept(edge_e)
    bset = {(y, x) for (x, y) in bridged_pts}
    still_open = np.array([q for q in open_k if tuple(q) not in bset], int).reshape(-1, 2)

    bm = np.zeros_like(sk)
    for b in bridges:
        bm[b.pix[:, 1], b.pix[:, 0]] = True
    res.skeleton, res.bridge_mask = kept & sk, bm
    res.segments, res.bridges = segs, bridges
    res.open_ends_before, res.open_ends_after, res.edge_ends = open_k[:, ::-1], still_open[:, ::-1], edge_k[:, ::-1]
    res.piece_len_nm = {pmap[k]: v for k, v in piece_len.items()}
    res.chain_len_nm = {cmap[c]: v for c, v in chain_len.items()}
    return res


def params_dict(p: Params):
    return asdict(p)
