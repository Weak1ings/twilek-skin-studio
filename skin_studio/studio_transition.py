"""
studio_transition - carry the head's texture onto the base of the lekku so the hairline has no step.

The lekku color is one flat texture matched to the face as a whole (the gain). A real head is not flat: the forehead may be a little darker or redder than the cheek the gain was matched on, and its skin has
pores and grain that the smooth lekku lacks. For every lekku TEXEL within `reach` units (along the lekku) of the open edge of the shell (the hairline) this finds the exact point of the head surface below it
(closest point on the nearest head triangle -> head UV) and samples the head diffuse there:

  color   the lekku color is multiplied toward the head's (blurred) color at that point:  lekku * (1 + w * (head_low / lekku_low - 1))
  detail   the head's own fine detail (pores, grain, blush edges: head - blurred head) is added on top:  + w_d * (head - head_low)

w fades from 1 at the edge to 0 at `reach`. Only the base of the lekku changes; the rest stays as matched. The same texture is used by every style, so the effect is computed once for the reference shell.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
import twilek_face_tool as F                                                                        # (the Studio puts twilek_face_tool on the path)


def _weld(P, tol=3):
    _, g = np.unique(np.round(P, tol), axis=0, return_inverse=True)
    return g.ravel()


def shell_arc(X, T):
    """distance (model units, along the surface) of every shell vertex from the open border (the hairline)"""
    X = np.asarray(X, float); g = _weld(X); ng = g.max() + 1
    E = np.sort(np.vstack([g[T][:, [0, 1]], g[T][:, [1, 2]], g[T][:, [2, 0]]]), axis=1); E = E[E[:, 0] != E[:, 1]]
    u, c = np.unique(E, axis=0, return_counts=True); border = np.unique(u[c == 1])
    cen = np.zeros((ng, 3)); cnt = np.bincount(g, minlength=ng).astype(float)
    for k in range(3): cen[:, k] = np.bincount(g, X[:, k], ng) / cnt
    w = np.linalg.norm(cen[u[:, 0]] - cen[u[:, 1]], axis=1)
    G = coo_matrix((np.r_[w, w], (np.r_[u[:, 0], u[:, 1]], np.r_[u[:, 1], u[:, 0]])), shape=(ng, ng)).tocsr()
    dist = dijkstra(G, directed=False, indices=border, min_only=True) if len(border) else np.full(ng, 1e9)
    return dist[g]


def sample_arcs(arc_v, T, n=3):
    """arc of the samples of twilek_skin_match.shell_samples(X, T, N, n) (same order: per triangle, i then j)"""
    ww = []
    for i in range(n + 1):
        for j in range(n + 1 - i): ww.append((1 - i / n - j / n, i / n, j / n))
    ww = np.array(ww); a = np.asarray(arc_v)[T]                                                    # (nt, 3)
    return (a[:, None, :] * ww[None, :, :]).sum(-1).ravel()


class Transition:
    MAXREACH = 60.0
    NEAR0, NEAR1 = 1.0, 5.0                                                                     # model units: detail weight 1 up to NEAR0 from the head surface, 0 from NEAR1 on

    def __init__(self, shell_X, shell_T, shell_UV, head_Q, head_T, head_UV, head_dif, size):
        X, T = np.asarray(shell_X, float), np.asarray(shell_T)
        n = len(X); g = _weld(X); ng = g.max() + 1
        # open border of the shell (welded, so UV seams do not count) and the distance along the lekku from it
        E = np.sort(np.vstack([g[T][:, [0, 1]], g[T][:, [1, 2]], g[T][:, [2, 0]]]), axis=1); E = E[E[:, 0] != E[:, 1]]
        u, c = np.unique(E, axis=0, return_counts=True); border = np.unique(u[c == 1])
        cen = np.zeros((ng, 3)); cnt = np.bincount(g, minlength=ng).astype(float)
        for k in range(3): cen[:, k] = np.bincount(g, X[:, k], ng) / cnt
        w = np.linalg.norm(cen[u[:, 0]] - cen[u[:, 1]], axis=1)
        G = coo_matrix((np.r_[w, w], (np.r_[u[:, 0], u[:, 1]], np.r_[u[:, 1], u[:, 0]])), shape=(ng, ng)).tocsr()
        dist = dijkstra(G, directed=False, indices=border, min_only=True) if len(border) else np.full(ng, 1e9)
        arc_v = dist[g]                                                                     # per vertex, units
        near_v = arc_v < self.MAXREACH
        # head diffuse at two scales (full detail is the image itself)
        h = head_dif
        if max(h.shape[:2]) > 2048:
            from PIL import Image
            h = np.asarray(Image.fromarray(h).resize((2048, 2048), Image.LANCZOS))
        self.head = h.astype(np.float32); Hh, Wh = self.head.shape[:2]
        sc = Wh / 1024.0
        self.head_low = F.gauss(self.head, 6.0 * sc)      # colour without pores
        self.head_mid = F.gauss(self.head, 1.6 * sc)      # what counts as 'fine detail' = head - mid
        # texel map of the shell UVs: for every covered texel the triangle and its barycentric weights
        S = size; flat, tri, bary = [], [], []; pxs, pys = np.asarray(shell_UV, float)[:, 0] * S, np.asarray(shell_UV, float)[:, 1] * S
        use = np.arange(len(T))                                                                # all triangles: the island mask (gutter fill) needs every texel, the colour work only the near ones
        for i in use:
            t = T[i]; x, y = pxs[t], pys[t]
            x0, x1 = int(max(0, np.floor(x.min()))), int(min(S - 1, np.ceil(x.max()))); y0, y1 = int(max(0, np.floor(y.min()))), int(min(S - 1, np.ceil(y.max())))
            if x1 < x0 or y1 < y0: continue
            ix_, iy_ = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1)); gx, gy = ix_ + 0.5, iy_ + 0.5
            dd = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
            if abs(dd) < 1e-9: continue
            l0 = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / dd; l1 = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / dd; l2 = 1 - l0 - l1
            m = (l0 >= -0.01) & (l1 >= -0.01) & (l2 >= -0.01)
            if not m.any(): continue
            flat.append((iy_ * S + ix_)[m]); tri.append(np.full(int(m.sum()), i)); bary.append(np.stack([np.clip(l0[m], 0, 1), np.clip(l1[m], 0, 1), np.clip(l2[m], 0, 1)], -1))
        self.size = S; self._grain = {}; self._grain_src = None
        if not flat:
            self.flat = np.zeros(0, np.int64); self.arc = np.zeros(0); self.huv = np.zeros((0, 2)); self.pos = np.zeros((0, 3)); self.hdist = np.zeros(0); self._smooth = {}; return
        flat = np.concatenate(flat); tri = np.concatenate(tri); b = np.concatenate(bary); b = b / np.maximum(b.sum(1, keepdims=True), 1e-9)
        self._island = np.flatnonzero(np.bincount(flat, minlength=S * S))                       # = np.unique(flat), without the sort
        arc = (arc_v[T[tri]] * b).sum(1)
        keep = arc < self.MAXREACH; flat, tri, b, arc = flat[keep], tri[keep], b[keep], arc[keep]
        pos = (X[T[tri]] * b[..., None]).sum(1)                                              # 3D position of every texel
        # nearest head surface point of every texel: nearest sample -> its triangle -> exact closest point -> head UV
        Q, Th, UVh = np.asarray(head_Q, float), np.asarray(head_T), np.asarray(head_UV, float)
        pts, ts = [], []
        K = 5
        for i in range(K + 1):
            for j in range(K + 1 - i):
                a_, b_, c_ = 1 - (i + j) / K, i / K, j / K
                pts.append(a_ * Q[Th[:, 0]] + b_ * Q[Th[:, 1]] + c_ * Q[Th[:, 2]]); ts.append(np.arange(len(Th)))
        pts, ts = np.vstack(pts), np.concatenate(ts)
        _, si = cKDTree(pts).query(pos, workers=-1); tt = ts[si]                                       # millions of texels at 4096: all cores
        A, B, C = Q[Th[tt, 0]], Q[Th[tt, 1]], Q[Th[tt, 2]]
        v0, v1, v2 = B - A, C - A, pos - A
        d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1); d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
        den = np.maximum(d00 * d11 - d01 * d01, 1e-12); bv = (d11 * d20 - d01 * d21) / den; bw = (d00 * d21 - d01 * d20) / den
        bu = 1 - bv - bw; bb = np.clip(np.stack([bu, bv, bw], -1), 0, 1); bb /= np.maximum(bb.sum(1, keepdims=True), 1e-9)
        self.huv = (UVh[Th[tt]] * bb[..., None]).sum(1)
        self.hdist = np.linalg.norm(pos - (bb[:, :1] * A + bb[:, 1:2] * B + bb[:, 2:] * C), axis=1)        # how far the texel is from the head surface: far from it the 'nearest head point' is meaningless
        self.flat, self.arc = flat, arc
        # head colour at every texel (the same for any lekku colour): low-frequency colour and fine detail
        coords = np.array([np.clip(self.huv[:, 1] * Hh - 0.5, 0, Hh - 1), np.clip(self.huv[:, 0] * Wh - 0.5, 0, Wh - 1)])
        samp = lambda im: np.stack([map_coordinates(im[..., k], coords, order=1, mode="nearest") for k in range(3)], -1)
        self.target = samp(self.head_low); self.detail = samp(self.head) - samp(self.head_mid)
        self.pos = pos; self._smooth = {}

    GUTTER = 8                                                                                  # texels (at 1024) around every UV island that get the island's edge colour

    def _gutter(self):
        """(ring texels, nearest island texel of each): the game filters / mip-maps the texture, so the gutter texels leak into the island edge; the original gutter is a light grey-blue and shows as
        a light line along every island edge unless it carries the island's own color"""
        if getattr(self, "_ring", None) is not None: return self._ring
        from scipy.ndimage import distance_transform_edt
        S = self.size; cov = np.zeros(S * S, bool); cov[getattr(self, "_island", self.flat)] = True
        if not cov.any(): self._ring = (np.zeros(0, np.int64), np.zeros(0, np.int64)); return self._ring
        d, (iy, ix) = distance_transform_edt(~cov.reshape(S, S), return_indices=True)
        ring = np.flatnonzero(((d > 0) & (d <= max(4, self.GUTTER * S / 1024.0))).ravel())
        self._ring = (ring, iy.ravel()[ring] * S + ix.ravel()[ring]); return self._ring

    def smoothed_target(self, radius):
        """the head color target blurred over the 3D surface (radius in model units). The head diffuse has islands, hair / skin borders and shaded zones; the point of the head nearest to a lekku texel
        jumps from one to another and the color jumps with it - blurring over the lekku surface turns every such jump into a ramp."""
        if radius <= 0 or not len(self.flat): return self.target
        key = round(float(radius), 1)
        if key in self._smooth: return self._smooth[key]
        from scipy.ndimage import gaussian_filter as gf
        cell = 0.75; P = self.pos; mn = P.min(0)
        while True:
            dims = np.floor((P.max(0) - mn) / cell).astype(int) + 3
            if int(dims.prod()) < 40_000_000: break
            cell *= 1.5
        ijk = np.floor((P - mn) / cell).astype(int) + 1; lin = np.ravel_multi_index(ijk.T, dims); n = int(dims.prod()); sig = max(0.5, radius / 2.0 / cell)
        cnt = gf(np.bincount(lin, minlength=n).astype(np.float32).reshape(dims), sig).ravel()[lin]
        out = np.empty_like(self.target)
        for k in range(3): out[:, k] = gf(np.bincount(lin, self.target[:, k], minlength=n).astype(np.float32).reshape(dims), sig).ravel()[lin] / np.maximum(cnt, 1e-6)
        self._smooth[key] = out; return out

    # ---------------------------------------------------------------------------------------- skin grain
    def _grain_patch(self):
        """a typical piece of the head's own fine detail (pores, grain; zero mean per channel): the median-variance block of the face area of the head diffuse"""
        if self._grain_src is not None: return self._grain_src
        h = self.head; d = h - self.head_mid; Hh, Wh = h.shape[:2]; B = max(32, Wh // 8); lum = h.mean(2); cand = []
        for y in range(int(Hh * 0.28), int(Hh * 0.78) - B, B // 2):
            for x in range(int(Wh * 0.28), int(Wh * 0.72) - B, B // 2):
                m = lum[y:y + B, x:x + B]
                if m.min() < 25 or m.mean() < 40: continue                                     # black gutter, eye sockets
                cand.append((float(d[y:y + B, x:x + B].std()), y, x))
        if not cand: self._grain_src = np.zeros((B, B, 3), np.float32); return self._grain_src
        cand.sort(); _, y, x = cand[len(cand) // 2]; p = d[y:y + B, x:x + B].copy(); p -= p.mean((0, 1), keepdims=True)
        self._grain_src = p.astype(np.float32); return self._grain_src

    def grain_map(self, S):
        """(S, S, 3) float grain for a lekku texture of S texels: the head's own pore pattern, tiled with random flips / turns so no repeat is visible"""
        if S in self._grain: return self._grain[S]
        from PIL import Image
        p = self._grain_patch(); B = p.shape[0]; t = max(16, int(round(B * S / float(self.head.shape[1]))))
        tile = np.stack([np.asarray(Image.fromarray(p[..., k]).resize((t, t), Image.BICUBIC)) for k in range(3)], -1)
        var = [np.rot90(tile if f == 0 else tile[:, ::-1], r) for f in (0, 1) for r in range(4)]
        rng = np.random.default_rng(7); n = int(np.ceil(S / t)); G = np.zeros((n * t, n * t, 3), np.float32)
        for iy in range(n):
            for ix in range(n): G[iy * t:(iy + 1) * t, ix * t:(ix + 1) * t] = var[int(rng.integers(0, 8))]
        self._grain[S] = G[:S, :S].copy(); return self._grain[S]

    def apply(self, lekku_rgb, reach=10.0, strength=1.0, detail=0.0, clip=(0.7, 1.4), grain=0.0, smooth=6.0):
        """lekku color texture (S, S, 3), already gain / saturation / brightness matched -> same, with the head's color and detail carried onto the base and, with `grain`, the head's own skin
        grain over the whole lekku (float). The gutter around every UV island is filled with the island's edge color."""
        out = lekku_rgb.astype(np.float32)
        if grain > 0: out = np.clip(out + grain * self.grain_map(out.shape[0]), 0, 255)
        if out.shape[0] != self.size: raise ValueError("lekku texture size differs from the transition map")
        S = self.size
        if (strength > 0 or detail > 0) and len(self.flat):
            t = np.clip(1.0 - self.arc / max(reach, 0.5), 0.0, 1.0); w = t * t * (3 - 2 * t)             # smoothstep falloff along the lekku
            o = out.reshape(-1, 3); cur = o[self.flat]
            if strength > 0:
                sg = max(2.0, 6.0 * S / 1024.0)                                                          # local lekku colour, blurred only over the covered texels (the texture around an island is gutter)
                if getattr(self, "_covblur", (None,))[0] != (S, sg):
                    m = np.zeros(S * S, np.float32); m[self.flat] = 1.0; m = m.reshape(S, S); self._covblur = ((S, sg), m, np.maximum(F.gauss(m, sg), 1e-3))
                m, mb = self._covblur[1], self._covblur[2]
                lb = (F.gauss(out * m[..., None], sg) / mb[..., None]).reshape(-1, 3)[self.flat]
                r = np.clip(self.smoothed_target(smooth) / np.maximum(lb, 1.0), clip[0], clip[1])
                cur = cur * (1.0 + (w * strength)[:, None] * (r - 1.0))
            if detail > 0:
                x = np.clip((self.hdist - self.NEAR0) / (self.NEAR1 - self.NEAR0), 0.0, 1.0); near = 1.0 - x * x * (3 - 2 * x)          # the head's pores only where the lekku lies on the head
                cur = cur + (w * detail * near)[:, None] * self.detail
            o[self.flat] = np.clip(cur, 0, 255)
        ring, src = self._gutter()
        if len(ring):
            o = out.reshape(-1, 3); o[ring] = o[src]
        return out
