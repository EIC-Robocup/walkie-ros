"""
Signed distance fields of the planning scene, on the GPU.

The scene arrives as oriented boxes (collision objects; cylinders, spheres and meshes as their bounding boxes)
and axis-aligned cubes (octomap voxels). They are rasterized into an occupancy grid over the planning region,
and an exact Euclidean distance transform (separable, Felzenszwalb-Huttenlocher style but brute force per line,
which is cheap on a GPU for a 128-cell line) gives the distance to the nearest obstacle outside and to the
nearest free cell inside. The optimizer reads it by trilinear interpolation (model.Robot.world_distance).

One field per obstacle set: the allowed collision matrix can allow a link to touch an object (the whole-body
tool allows the base links to touch the octomap, which the map boxes replace for them). Links with the same
allowed objects share a field.
"""
import math

import numpy as np
import torch

DIMS = (128, 128, 64)        # cells x, y, z (fixed: captured CUDA graphs keep their buffers)
MIN_RES = 0.02               # m
Z_RANGE = (-0.1, 2.2)        # m


def region(points_xy, margin):
    """Grid box (lo [3], hi [3]) covering the base positions points_xy [N, 2] plus margin, at the fixed DIMS."""
    p = np.asarray(points_xy, float).reshape(-1, 2)
    lo = np.r_[p.min(0) - margin, Z_RANGE[0]]
    hi = np.r_[p.max(0) + margin, Z_RANGE[1]]
    span = hi - lo
    res = np.maximum(span / (np.array(DIMS) - 1), MIN_RES)
    res[:2] = res[:2].max()                      # square cells in the floor plan
    centre = 0.5 * (lo + hi)
    span = res * (np.array(DIMS) - 1)
    return centre - span / 2, centre + span / 2


def _edt_sq_1d(f, spacing, chunk=2048):
    """Along the last axis: d(i) = min_j f(j) + ((i - j) spacing)^2, for f [M, n]."""
    n = f.shape[-1]
    idx = torch.arange(n, device=f.device, dtype=f.dtype)
    w = ((idx[:, None] - idx[None, :]) * spacing) ** 2            # [n(i), n(j)]
    out = torch.empty_like(f)
    for a in range(0, f.shape[0], chunk):
        out[a:a + chunk] = (f[a:a + chunk, None, :] + w[None]).min(-1).values
    return out


def edt(seeds, spacing):
    """Euclidean distance [m] from every cell of a 3D grid [nx, ny, nz] to the nearest True cell (inf if none)."""
    big = 1e12
    f = torch.where(seeds, 0.0, big).to(torch.float32)
    for axis in range(3):
        f = f.movedim(axis, -1)
        shape = f.shape
        f = _edt_sq_1d(f.reshape(-1, shape[-1]), float(spacing[axis])).reshape(shape).movedim(-1, axis)
    d = f.sqrt()
    return torch.where(f >= big / 2, torch.full_like(d, math.inf), d)


class SceneGrid:
    """Occupancy of a request's obstacles over the planning region, and their distance fields."""

    def __init__(self, lo, hi, device="cuda"):
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.dims = np.array(DIMS)
        self.res = (self.hi - self.lo) / (self.dims - 1)
        self.device = device

    def _cell_ranges(self, mn, mx):
        """Index ranges [i0, i1) of the cells whose centres lie in [mn, mx] (per axis), clipped to the grid."""
        i0 = np.clip(np.ceil((mn - self.lo) / self.res - 1e-9).astype(int), 0, self.dims)
        i1 = np.clip(np.floor((mx - self.lo) / self.res + 1e-9).astype(int) + 1, 0, self.dims)
        return i0, i1

    def occupancy(self, boxes, voxels):
        """Occupied cells [nx, ny, nz] (numpy bool). boxes: list of (rotation [3, 3], centre [3], half size [3]);
        voxels: (centres [N, 3], sizes [N]). A cell is occupied when its centre is within half a cell of an
        obstacle, so obstacles thinner than a cell still show."""
        occ = np.zeros(tuple(self.dims), bool)
        pad = 0.5 * self.res
        for R, c, h in boxes:
            ext = np.abs(R) @ h                                      # world-axis half extent of the box
            i0, i1 = self._cell_ranges(c - ext - pad, c + ext + pad)
            if np.any(i1 <= i0):
                continue
            axes = [self.lo[k] + self.res[k] * np.arange(i0[k], i1[k]) for k in range(3)]
            X, Y, Z = np.meshgrid(*axes, indexing="ij")
            local = (np.stack([X, Y, Z], -1) - c) @ R                # world -> box frame
            inside = np.all(np.abs(local) <= h + pad.max(), -1)
            occ[i0[0]:i1[0], i0[1]:i1[1], i0[2]:i1[2]] |= inside
        centres, sizes = voxels
        if len(sizes):
            centres, sizes = np.asarray(centres, float).reshape(-1, 3), np.asarray(sizes, float)
            half = (sizes[:, None] / 2) + pad
            i0, i1 = self._cell_ranges(centres - half, centres + half)
            span = np.clip(i1 - i0, 0, None)
            ok = np.all(span > 0, 1)
            i0, span = i0[ok], span[ok]
            # voxels of the same span shape are written together
            for s in np.unique(span, axis=0):
                m = np.all(span == s, 1)
                off = np.stack(np.meshgrid(*[np.arange(k) for k in s], indexing="ij"), -1).reshape(-1, 3)
                idx = (i0[m][:, None, :] + off[None]).reshape(-1, 3)
                occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        return occ

    def field(self, occ):
        """Signed distance [nz, ny, nx] (torch, on the device): positive outside obstacles, negative inside."""
        o = torch.as_tensor(occ, device=self.device)
        if not bool(o.any()):
            return torch.full(tuple(self.dims[::-1]), 10.0, device=self.device)
        half = 0.5 * float(self.res.min())
        outside = edt(o, self.res) - half
        inside = edt(~o, self.res) - half
        d = torch.where(o, -inside.clamp(min=0), outside.clamp(min=0)).clamp(max=10.0)
        return d.permute(2, 1, 0).contiguous()                       # [nz, ny, nx] for grid_sample

    def footprint_blocked(self, occ, z_range=(0.02, 1.7)):
        """[nx, ny] cells with an obstacle at the robot's height (for the base route)."""
        z = self.lo[2] + self.res[2] * np.arange(self.dims[2])
        sel = (z >= z_range[0]) & (z <= z_range[1])
        return occ[:, :, sel].any(-1)
