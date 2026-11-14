"""
studio_ear - the hand-drawn ear area: paint the part of the head that is the (human) ear directly on the 3D head; the Studio then removes exactly that area from the diffuse / _s / _sk maps and
re-bakes the ear normals there, instead of (or in addition to) its own detection.

The brush works ON THE SURFACE: every texel of the head's UV layout knows its 3D position (a position map rasterised from the head mesh), so a brush stroke at a 3D hit point marks the texels whose
position lies within the brush radius of it. The mask lives in UV space at 1024 x 1024 (saved as a PNG next to the project, resized to the real map size when it is used).
"""
import numpy as np
from PIL import Image


class EarPaint:
    def __init__(self, Q, T, UV, size=1024):
        self.S = S = size; self.mask = np.zeros((S, S), bool)
        Q, T, UV = np.asarray(Q, float), np.asarray(T), np.asarray(UV, float)
        pos = np.zeros((S, S, 3), np.float32); cov = np.zeros((S, S), bool)
        px, py = UV[:, 0] * S, UV[:, 1] * S
        for t in T:
            x, y = px[t], py[t]
            x0, x1 = int(max(0, np.floor(x.min()))), int(min(S - 1, np.ceil(x.max()))); y0, y1 = int(max(0, np.floor(y.min()))), int(min(S - 1, np.ceil(y.max())))
            if x1 < x0 or y1 < y0: continue
            ix, iy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1)); gx, gy = ix + 0.5, iy + 0.5
            dd = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
            if abs(dd) < 1e-9: continue
            l0 = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / dd; l1 = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / dd; l2 = 1 - l0 - l1
            m = (l0 >= -0.01) & (l1 >= -0.01) & (l2 >= -0.01)
            if not m.any(): continue
            p = l0[..., None] * Q[t[0]] + l1[..., None] * Q[t[1]] + l2[..., None] * Q[t[2]]
            sl = (slice(y0, y1 + 1), slice(x0, x1 + 1)); cur = pos[sl]; cur[m] = p[m]; pos[sl] = cur; c2 = cov[sl]; c2[m] = True; cov[sl] = c2
        self.pos, self.cov = pos, cov

    # ------------------------------------------------------------------ editing
    def stroke(self, hit, radius, erase=False):
        """mark (or clear) the texels within `radius` (model units) of the 3D point `hit`; returns the number of texels changed"""
        d = np.linalg.norm(self.pos - np.asarray(hit, np.float32), axis=-1); sel = self.cov & (d < radius)
        before = int(self.mask[sel].sum()); self.mask[sel] = not erase
        return int(sel.sum()) - before if not erase else before

    def clear(self): self.mask[:] = False

    def set_from(self, bool_mask):
        """start from an existing mask (any size): the detected ear"""
        im = Image.fromarray((np.asarray(bool_mask, np.uint8) * 255)).resize((self.S, self.S), Image.BILINEAR); self.mask = (np.asarray(im) > 100) & self.cov

    def overlay(self, rgb, colour=(255, 40, 40), alpha=0.55):
        """the head diffuse with the mask tinted"""
        out = rgb.astype(np.float32); m = self.mask
        if m.shape != out.shape[:2]: m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((out.shape[1], out.shape[0]), Image.NEAREST)) > 127
        out[m] = out[m] * (1 - alpha) + np.array(colour, np.float32) * alpha
        return np.clip(out, 0, 255).astype(np.uint8)

    def coverage(self): return int(self.mask.sum())

    # ------------------------------------------------------------------ file
    def save(self, path): Image.fromarray((self.mask * 255).astype(np.uint8)).save(path)

    def load(self, path):
        im = Image.open(path).convert("L").resize((self.S, self.S), Image.BILINEAR); self.mask = (np.asarray(im) > 100) & self.cov


def ray_edges(origin, direction, A, E1, E2):
    """ray_triangles on precomputed triangles (corner A, edges E1, E2: n x 3 each) -> (t, index into them, bary(u, v)) or None"""
    h = np.cross(direction, E2); det = (E1 * h).sum(1); ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0); s = origin - A; u = (s * h).sum(1) * inv
    q = np.cross(s, E1); v = (direction * q).sum(1) * inv; t = (E2 * q).sum(1) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6)
    if not hit.any(): return None
    i = int(np.argmin(np.where(hit, t, np.inf))); return float(t[i]), i, (float(u[i]), float(v[i]))


def ray_triangles(origin, direction, P, T):
    """nearest hit of a ray with a triangle mesh (Moller-Trumbore, all triangles at once) -> (t, tri index, bary(u, v)) or None"""
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]; e1, e2 = b - a, c - a
    h = np.cross(direction, e2); det = (e1 * h).sum(1); ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0); s = origin - a; u = (s * h).sum(1) * inv
    q = np.cross(s, e1); v = (direction * q).sum(1) * inv; t = (e2 * q).sum(1) * inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-6)
    if not hit.any(): return None
    i = int(np.argmin(np.where(hit, t, np.inf))); return float(t[i]), i, (float(u[i]), float(v[i]))
