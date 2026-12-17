# Deteksi kartu + koreksi perspektif (metode klasik)

from __future__ import annotations

from dataclasses import dataclass, field, fields

import cv2
import numpy as np

MASKS = ["white", "white_strict", "white_open", "otsu", "otsu_inv", "otsu_open", "bgdiff", "bgdiff_open", "edges",
         "cardcolor", "cardcolor_loose", "cardcolor_open", "hough", "adapt", "adapt_open"]


@dataclass
class DetectorConfig:
    max_side: int = 512
    min_area_frac: float = 0.04
    max_area_frac: float = 0.985
    white_s_max: int = 70
    white_v_min: int = 140
    target_ratio: float = 0.714
    accept_score: float = 0.55
    min_ranker_iou: float = 0.30
    max_candidates: int = 20
    adapt_k: int = 3
    card_lab: tuple | None = None
    card_tau: float = 15.0
    card_size: tuple = (200, 300)

    @classmethod
    def from_dict(cls, d: dict | None, card_size=(200, 300)) -> "DetectorConfig":
        names = {f.name for f in fields(cls)}
        kw = {k: v for k, v in (d or {}).items() if k in names}
        kw["card_size"] = tuple(card_size)
        if kw.get("card_lab") is not None:
            kw["card_lab"] = tuple(float(v) for v in kw["card_lab"])
        return cls(**kw)


@dataclass
class Candidate:
    quad: np.ndarray
    feats: np.ndarray
    heur: float
    mask: np.ndarray | None = None
    methods: set = field(default_factory=set)


@dataclass
class Detection:
    found: bool
    quad: np.ndarray
    warped: np.ndarray
    method: str
    score: float
    mask: np.ndarray | None


class CandidateRanker:
    # Regresor IoU kandidat kontur (dilatih dari train set)

    def __init__(self, model):
        self.model = model

    def score(self, F: np.ndarray) -> np.ndarray:
        return self.model.predict(F)


def fit_ranker(F: np.ndarray, iou: np.ndarray, seed: int = 42) -> CandidateRanker:
    from sklearn.ensemble import HistGradientBoostingRegressor

    m = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.08, max_depth=5,
                                      min_samples_leaf=20, random_state=seed)
    return CandidateRanker(m.fit(F, np.clip(iou, 0, 1)))


def order_points(pts) -> np.ndarray:
    # Urutkan sudut searah jarum jam, mulai dari yang paling kiri-atas (aman pada rotasi 45 derajat)
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    c = pts.mean(0)
    pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]
    return np.roll(pts, -int(np.argmin(pts.sum(1))), axis=0)


def _to_portrait(q: np.ndarray) -> np.ndarray:
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    return np.roll(q, -1, axis=0) if w > h else q


def quad_bounds(quad: np.ndarray) -> tuple[float, float, float, float]:
    return float(quad[:, 0].min()), float(quad[:, 1].min()), float(quad[:, 0].max()), float(quad[:, 1].max())


def bbox_iou(a, b) -> float:
    ix0, iy0, ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _quad_from_hull(hull: np.ndarray) -> tuple[np.ndarray, bool]:
    peri = cv2.arcLength(hull, True)
    for eps in (0.02, 0.03, 0.04, 0.06, 0.08):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float32), True
    return cv2.boxPoints(cv2.minAreaRect(hull)).astype(np.float32), False


class _Ctx:
    # Citra kecil + peta turunan yang dipakai berulang

    def __init__(self, small: np.ndarray, cfg: DetectorConfig):
        self.small = small
        self.shape = small.shape[:2]
        self.hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        self.lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        self.gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(self.gray, (5, 5), 0)
        self.blur = blur
        self.edges = cv2.Canny(blur, 40, 120)
        self.edges2 = cv2.Canny(blur, 25, 75) # Lebih sensitif (kontras rendah)
        self.edges_d = cv2.dilate(self.edges2, np.ones((5, 5), np.uint8)) # Toleransi posisi untuk dukungan tepi
        self.ccdist = (np.linalg.norm(self.lab - np.array(cfg.card_lab, np.float32), axis=2)
                       if cfg.card_lab is not None else None)
        self.tau = cfg.card_tau
        self.white = cv2.inRange(self.hsv, (0, 0, cfg.white_v_min), (180, cfg.white_s_max, 255))
        m = max(self.shape)
        r = max(3, int(0.04 * m))
        self.k_ring = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
        self.k5 = np.ones((5, 5), np.uint8)
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(9, int(0.04 * m)) | 1,) * 2)


def _candidate_masks(ctx: _Ctx, cfg: DetectorConfig) -> dict[str, np.ndarray]:
    hsv, blur = ctx.hsv, ctx.blur
    raw: dict[str, np.ndarray] = {}
    raw["white"] = ctx.white
    raw["white_strict"] = cv2.inRange(hsv, (0, 0, 190), (180, 35, 255))
    _, o = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    raw["otsu"], raw["otsu_inv"] = o, 255 - o
    border = np.concatenate([ctx.lab[0, :], ctx.lab[-1, :], ctx.lab[:, 0], ctx.lab[:, -1]])
    dist = np.linalg.norm(ctx.lab - np.median(border, axis=0), axis=2)
    d8 = cv2.normalize(dist, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _, bgd = cv2.threshold(cv2.GaussianBlur(d8, (5, 5), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    raw["bgdiff"] = bgd
    raw["edges"] = cv2.dilate(ctx.edges, np.ones((3, 3), np.uint8), iterations=2)
    if ctx.ccdist is not None: # Prior warna kertas kartu (dipelajari dari train set)
        raw["cardcolor"] = ((ctx.ccdist < ctx.tau) * 255).astype(np.uint8)
        raw["cardcolor_loose"] = ((ctx.ccdist < 2 * ctx.tau) * 255).astype(np.uint8)
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    k_op = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    out = {}
    for k, m in raw.items():
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k_close, iterations=2 if k == "edges" else 1)
        out[k] = cv2.morphologyEx(m, cv2.MORPH_OPEN, k_op)
    # Varian opening besar (memisahkan kartu dari objek terang yang menempel / tonjolan tipis)
    for base in ("white", "otsu", "bgdiff") + (("cardcolor",) if "cardcolor" in out else ()):
        out[base + "_open"] = cv2.morphologyEx(out[base], cv2.MORPH_OPEN, ctx.k_open)
    return out


def _contour_shape(cnt, img_area: float, cfg: DetectorConfig):
    area = cv2.contourArea(cnt)
    frac = area / img_area
    if frac < cfg.min_area_frac or frac > cfg.max_area_frac:
        return None
    hull = cv2.convexHull(cnt)
    solidity = area / max(cv2.contourArea(hull), 1.0)
    quad, is4 = _quad_from_hull(hull)
    quad_area = max(cv2.contourArea(quad), 1.0)
    fill = min(area, quad_area) / max(area, quad_area)
    q = order_points(quad)
    return _shape_dict(q, frac, solidity, fill, is4, cfg)


def _shape_dict(q, frac, solidity, fill, is4, cfg):
    w = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
    h = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
    ratio = min(w, h) / max(max(w, h), 1e-6)
    aspect = max(0.0, 1.0 - abs(ratio - cfg.target_ratio) / 0.25)
    heur = 0.45 * fill + 0.20 * solidity + 0.20 * aspect + 0.10 * min(1.0, frac / 0.15) + (0.05 if is4 else 0.0)
    return dict(quad=q, frac=frac, solidity=solidity, fill=fill, aspect=aspect, ratio=ratio,
                is4=float(is4), heur=heur)


def _edge_support(quad: np.ndarray, ctx: _Ctx, n: int = 40) -> tuple[float, float]:
    # Fraksi titik di sepanjang tiap sisi kandidat yang berimpit dengan tepi citra (rata-rata, minimum)
    H, W = ctx.shape
    sups = []
    t = np.linspace(0, 1, n)[:, None]
    for i in range(4):
        p, q = quad[i], quad[(i + 1) % 4]
        pts = p + (q - p) * t
        x, y = np.round(pts[:, 0]).astype(int), np.round(pts[:, 1]).astype(int)
        ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        hit = np.zeros(n, bool)
        hit[ok] = ctx.edges_d[y[ok], x[ok]] > 0
        sups.append(hit.mean())
    return float(np.mean(sups)), float(np.min(sups))


def _intersect(l1, l2):
    A = np.array([[l1[0], l1[1]], [l2[0], l2[1]]], np.float64)
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    return np.linalg.solve(A, np.array([l1[2], l2[2]], np.float64))


def _hough_quads(ctx: _Ctx, cfg: DetectorConfig, top: int = 6) -> list[dict]:
    # Persegi panjang dari garis lurus (HoughLinesP)
    H, W = ctx.shape
    m = max(H, W)
    segs = cv2.HoughLinesP(ctx.edges2, 1, np.pi / 180, threshold=max(30, int(0.10 * m)),
                           minLineLength=int(0.20 * m), maxLineGap=max(3, int(0.02 * m)))
    if segs is None:
        return []
    lines = []
    for x1, y1, x2, y2 in np.asarray(segs).reshape(-1, 4):
        dx, dy = float(x2 - x1), float(y2 - y1)
        L = np.hypot(dx, dy)
        nx, ny = -dy / L, dx / L
        if nx < 0 or (abs(nx) < 1e-9 and ny < 0):
            nx, ny = -nx, -ny
        lines.append((nx, ny, nx * x1 + ny * y1, L, np.degrees(np.arctan2(ny, nx)) % 180))
    lines.sort(key=lambda l: -l[3])
    kept = []
    for l in lines:
        if all(not (min(abs(l[4] - k[4]), 180 - abs(l[4] - k[4])) < 4 and abs(l[2] - k[2]) < 0.02 * m) for k in kept):
            kept.append(l)
    kept = kept[:16]

    def adiff(a, b):
        d = abs(a - b) % 180
        return min(d, 180 - d)

    pairs = []
    for i in range(len(kept)):
        for j in range(i + 1, len(kept)):
            if adiff(kept[i][4], kept[j][4]) < 8 and abs(kept[i][2] - kept[j][2]) > 0.12 * m:
                pairs.append((kept[i], kept[j]))
    img_area = float(H * W)
    out = []
    for a in range(len(pairs)):
        for b in range(a + 1, len(pairs)):
            ta, tb = pairs[a][0][4], pairs[b][0][4]
            if abs(adiff(ta, tb) - 90) > 14:
                continue
            pts = [_intersect(pairs[a][0], pairs[b][0]), _intersect(pairs[a][0], pairs[b][1]),
                   _intersect(pairs[a][1], pairs[b][1]), _intersect(pairs[a][1], pairs[b][0])]
            if any(p is None for p in pts):
                continue
            q = np.array(pts, np.float32)
            if (q < -0.03 * m).any() or (q[:, 0] > W + 0.03 * m).any() or (q[:, 1] > H + 0.03 * m).any():
                continue
            frac = cv2.contourArea(q) / img_area
            if frac < cfg.min_area_frac or frac > cfg.max_area_frac:
                continue
            q = order_points(q)
            r = _shape_dict(q, frac, 1.0, 1.0, True, cfg)
            if abs(r["ratio"] - cfg.target_ratio) > 0.2:
                continue
            sm, sn = _edge_support(q, ctx)
            if sn < 0.3 or sm < 0.45:
                continue
            r["support"] = sm * sn
            out.append(r)
    out.sort(key=lambda r: -r["support"])
    return out[:top]


def _inside_feats(quad: np.ndarray, ctx: _Ctx) -> list[float]:
    H, W = ctx.shape
    poly = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(poly, np.round(quad).astype(np.int32), 255)
    inside = poly > 0
    if inside.sum() < 10:
        return [0.0] * 15
    S, V = ctx.hsv[..., 1], ctx.hsv[..., 2]
    s_in, v_in = S[inside].mean() / 255, V[inside].mean() / 255
    white_in = float((ctx.white[inside] > 0).mean())
    bright_in = float((V[inside] > 200).mean())
    gstd = float(ctx.gray[inside].std() / 128)
    ring = (cv2.dilate(poly, ctx.k_ring) > 0) & ~inside
    if ring.any():
        v_r, s_r = V[ring].mean() / 255, S[ring].mean() / 255
        dist = np.linalg.norm(ctx.lab[inside].mean(0) - ctx.lab[ring].mean(0)) / 100
    else:
        v_r = s_r = dist = 0.0
    band = (cv2.dilate(poly, ctx.k5) > 0) & ~(cv2.erode(poly, ctx.k5) > 0)
    edge_band = float((ctx.edges[band] > 0).mean()) if band.any() else 0.0
    x0, y0, x1, y1 = quad_bounds(quad)
    touch = float((x0 <= 2) + (y0 <= 2) + (x1 >= W - 3) + (y1 >= H - 3))
    cx, cy = abs((x0 + x1) / 2 / W - 0.5), abs((y0 + y1) / 2 / H - 0.5)
    if ctx.ccdist is not None:
        cc_in = float((ctx.ccdist[inside] < ctx.tau).mean())
        cc_ring = float((ctx.ccdist[ring] < ctx.tau).mean()) if ring.any() else 0.0
    else:
        cc_in = cc_ring = 0.0
    sup_mean, sup_min = _edge_support(quad, ctx)
    return [s_in, v_in, white_in, bright_in, gstd, v_r - v_in, s_r - s_in, dist, edge_band, touch, cx + cy,
            cc_in, cc_ring, sup_mean, sup_min]


def _clean(m: np.ndarray) -> np.ndarray:
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)))
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))


def _adaptive_raw(quad: np.ndarray, ctx: _Ctx, cfg: DetectorConfig) -> list:
    # Warna kertas diestimasi dari dalam kandidat seed pada citra ini, lalu dibuat mask dengan toleransi ketat dan kontur-kontur barunya
    H, W = ctx.shape
    poly = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(poly, np.round(quad).astype(np.int32), 255)
    area = int((poly > 0).sum())
    if area < 100:
        return []
    k = max(3, int(0.08 * np.sqrt(area))) | 1
    inner = cv2.erode(poly, np.ones((k, k), np.uint8))
    if (inner > 0).sum() < 100:
        inner = poly
    pix = ctx.lab[inner > 0]
    sel = pix[pix[:, 0] >= np.percentile(pix[:, 0], 50)]
    med = np.median(sel, 0)
    tau = float(np.clip(2.0 * np.percentile(np.linalg.norm(sel - med, axis=1), 85), 8, 40))
    m = _clean(((np.linalg.norm(ctx.lab - med, axis=2) < tau) * 255).astype(np.uint8))
    m_open = cv2.morphologyEx(m, cv2.MORPH_OPEN, ctx.k_open)
    img_area = float(H * W)
    out = []
    for name, mm in (("adapt", m), ("adapt_open", m_open)):
        cnts, _ = cv2.findContours(mm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:3]:
            r = _contour_shape(c, img_area, cfg)
            if r is not None:
                out.append((name, r, mm))
    return out


def _group_and_featurize(raw: list, ctx: _Ctx, cfg: DetectorConfig) -> list[Candidate]:
    groups: list[dict] = []
    diag = float(np.hypot(*ctx.shape))
    for name, r, mask in sorted(raw, key=lambda t: -t[1]["heur"]):
        b = quad_bounds(r["quad"])
        for g in groups:
            if bbox_iou(b, g["b"]) > 0.9 and np.linalg.norm(r["quad"] - g["r"]["quad"], axis=1).mean() < 0.04 * diag:
                g["methods"].add(name)
                if g["mask"] is None:
                    g["mask"] = mask
                break
        else:
            groups.append(dict(b=b, r=r, mask=mask, methods={name}))
    cands = []
    for g in groups[: cfg.max_candidates]:
        r = g["r"]
        multi = [1.0 if m in g["methods"] else 0.0 for m in MASKS]
        shape = [len(g["methods"]), r["frac"], r["fill"], r["solidity"], r["aspect"], r["ratio"], r["is4"], r["heur"]]
        feats = np.array(multi + shape + _inside_feats(r["quad"], ctx), np.float32)
        cands.append(Candidate(r["quad"], feats, r["heur"], g["mask"], g["methods"]))
    return cands


def generate_candidates(img: np.ndarray, cfg: DetectorConfig,
                        seed_ranker: CandidateRanker | None = None) -> tuple[list[Candidate], float]:
    # Kembalikan (kandidat pada koordinat citra kecil, skala s = kecil/asli)
    H, W = img.shape[:2]
    s = min(1.0, cfg.max_side / max(H, W))
    small = cv2.resize(img, (int(round(W * s)), int(round(H * s))), interpolation=cv2.INTER_AREA) if s < 1 else img
    ctx = _Ctx(small, cfg)
    img_area = float(ctx.shape[0] * ctx.shape[1])
    raw = []
    for name, mask in _candidate_masks(ctx, cfg).items():
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:3]:
            r = _contour_shape(c, img_area, cfg)
            if r is not None:
                raw.append((name, r, mask))
    for r in _hough_quads(ctx, cfg):
        raw.append(("hough", r, None))
    cands = _group_and_featurize(raw, ctx, cfg)
    if seed_ranker is not None and cands:
        sc = seed_ranker.score(np.stack([c.feats for c in cands]))
        extra = []
        for i in np.argsort(-sc)[: cfg.adapt_k]:
            extra += _adaptive_raw(cands[i].quad, ctx, cfg)
        if extra:
            cands = _group_and_featurize(raw + extra, ctx, cfg)
    return cands, s


def _warp(img: np.ndarray, quad: np.ndarray, card_size) -> np.ndarray:
    cw, ch = card_size
    big = (cw * 2, ch * 2)
    dst = np.array([[0, 0], [big[0] - 1, 0], [big[0] - 1, big[1] - 1], [0, big[1] - 1]], np.float32)
    M = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    out = cv2.warpPerspective(img, M, big, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return cv2.resize(out, (cw, ch), interpolation=cv2.INTER_AREA)


def detect_card(img: np.ndarray, cfg: DetectorConfig, ranker: CandidateRanker | None = None,
                seed_ranker: CandidateRanker | None = None) -> Detection:
    H, W = img.shape[:2]
    cands, s = generate_candidates(img, cfg, seed_ranker)
    best, best_score = None, -1.0
    if cands:
        if ranker is not None:
            sc = ranker.score(np.stack([c.feats for c in cands]))
        else: # Heuristik: bentuk + "isi kartu harus putih"
            sc = np.array([c.heur + 0.2 * c.feats[len(MASKS) + 8 + 2] + 0.03 * len(c.methods) for c in cands])
        i = int(np.argmax(sc))
        best, best_score = cands[i], float(sc[i])
    thr = cfg.min_ranker_iou if ranker is not None else cfg.accept_score
    if best is not None and best_score >= thr:
        quad = _to_portrait(best.quad) / s
        return Detection(True, quad, _warp(img, quad, cfg.card_size), "+".join(sorted(best.methods)),
                         best_score, best.mask)
    full = _to_portrait(np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32))
    return Detection(False, full, _warp(img, full, cfg.card_size), "fallback", max(best_score, 0.0), None)


def crop_by_bbox(img: np.ndarray, bbox_norm, card_size) -> np.ndarray:
    # Dipakai hanya saat training (anotasi train set) sebagai cadangan jika deteksi gagal
    H, W = img.shape[:2]
    cx, cy, w, h = bbox_norm
    x0, y0 = max(0, int((cx - w / 2) * W)), max(0, int((cy - h / 2) * H))
    x1, y1 = min(W, int((cx + w / 2) * W) + 1), min(H, int((cy + h / 2) * H) + 1)
    crop = img[y0:y1, x0:x1]
    if crop.shape[1] > crop.shape[0]:
        crop = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)
    return cv2.resize(crop, tuple(card_size), interpolation=cv2.INTER_AREA)
