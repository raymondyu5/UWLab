"""Sim-to-real point-cloud artifacts for evaluation (applied to the seg_pc observation, before any synthetic cube noise).

The sim cloud is sampled from meshes: every face of the cube, no occlusion, exact pose, no lag. A real depth camera
gives something different. The artifacts below approximate that, each one a separate, composable knob (PcArtifacts.mods):

  view        single fixed camera: cube points on the side facing away from the camera are removed, as are cube
              points hidden behind robot points (arm/hand) along the ray to the camera
  drop=k      sparse returns: each (visible) cube point survives with probability k
  outlier=f   flying pixels / clutter: a fraction f of all points is replaced by uniform points in the crop box
  offset=m    extrinsic calibration error: the cube's points are shifted by m metres in a random horizontal direction,
              fixed per meta-episode (set by resample_offset)
  lag=k       perception latency: the policy sees the cloud from k control steps ago
  stale=k     low camera rate: the cloud is refreshed only every k control steps (held in between)

The cloud keeps its size (P points): removed cube points are refilled with copies of surviving cube points of the same
env (if none survive, with copies of random robot points, and they stop being cube points). The object mask is updated
to match, so cube-only noise could still be layered on top (but fixed per-vertex eps cannot).
"""

from __future__ import annotations

import torch

# fixed_camera eye in the robot-base frame (grasp_franka_leap.py reset_fixed_camera eye_offset)
CAMERA_POS = (1.4327, 0.2401, 0.60)
CROP = (-0.10, -0.50, 0.005, 0.85, 0.50, 0.70)  # PCD_CROP_REGION_CL8384200N1
OCCLUDE_R = 0.012  # m: a robot point within this distance of the camera ray hides a cube point


class PcArtifacts:
    def __init__(self, num_envs: int, device):
        self.n, self.dev = num_envs, device
        self.mods: dict[str, float] = {}
        self.offset = torch.zeros(num_envs, 3, device=device)
        self.cam = torch.tensor(CAMERA_POS, device=device)
        self._hist = None  # list of (pc, mask), newest last
        self._held = None
        self._step = 0
        self._prev_len = None
        self._sums, self._cnt = {}, 0

    @property
    def stats(self) -> dict:
        """Means over all observation calls since configure(): cube points before/after, occluded fraction."""
        return {k: v / max(self._cnt, 1) for k, v in self._sums.items()}

    def _acc(self, k, v):
        self._sums[k] = self._sums.get(k, 0.0) + float(v)

    @property
    def active(self) -> bool:
        return bool(self.mods)

    def configure(self, mods: dict[str, float]):
        self.mods = dict(mods)
        self._hist, self._held, self._step, self._prev_len = None, None, 0, None
        self._sums, self._cnt = {}, 0
        self.offset.zero_()

    def resample_offset(self):
        """New calibration error per env (call at each meta-episode start)."""
        m = self.mods.get("offset", 0.0)
        th = torch.rand(self.n, device=self.dev) * 2 * torch.pi
        self.offset = torch.stack([th.cos(), th.sin(), torch.zeros_like(th)], 1) * m

    # -- main entry: (N, 3, P) cloud and (N, P) cube mask -> same shapes ------------------------------------------
    def __call__(self, env, pc: torch.Tensor, mask: torch.Tensor):
        if not self.mods or mask is None:
            return pc, mask
        pc, mask = pc.clone(), mask.clone()
        keep = mask.clone()
        if "view" in self.mods:
            keep &= self._visible(pc, mask)
        if "drop" in self.mods:
            keep &= torch.rand_like(mask, dtype=pc.dtype) < self.mods["drop"]
        self._cnt += 1
        self._acc("cube_pts", mask.sum(1).float().mean().item())
        self._acc("cube_pts_kept", keep.sum(1).float().mean().item())
        if "view" in self.mods or "drop" in self.mods:
            pc, mask = self._refill(pc, mask, keep)
        if self.mods.get("offset", 0.0) > 0:
            pc = pc + torch.where(mask[:, None, :], self.offset[:, :, None], torch.zeros_like(pc))
        if self.mods.get("outlier", 0.0) > 0:
            sel = torch.rand_like(mask, dtype=pc.dtype) < self.mods["outlier"]
            lo = torch.tensor(CROP[:3], device=pc.device, dtype=pc.dtype)
            hi = torch.tensor(CROP[3:], device=pc.device, dtype=pc.dtype)
            u = lo[None, :, None] + (hi - lo)[None, :, None] * torch.rand_like(pc)
            pc = torch.where(sel[:, None, :], u, pc)
            mask = mask & ~sel
        if "lag" in self.mods or "stale" in self.mods:
            pc, mask = self._timing(env, pc, mask)
        return pc, mask

    # -- visibility -----------------------------------------------------------------------------------------------
    def _visible(self, pc: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        n, _, P = pc.shape
        pts = pc.permute(0, 2, 1)  # (N, P, 3)
        cnt = mask.sum(1, keepdim=True).clamp(min=1)
        center = (pts * mask[..., None]).sum(1) / cnt  # (N, 3)
        to_cam = self.cam[None] - center
        to_cam = to_cam / to_cam.norm(dim=1, keepdim=True)
        front = ((pts - center[:, None]) * to_cam[:, None]).sum(-1) > 0  # (N, P): cube side facing the camera
        vis = mask & front
        # occlusion by robot points along the ray cube point -> camera; only cube points (padded gather)
        kc = int(mask.sum(1).max().item())
        if kc == 0:
            return vis
        order = torch.argsort((~mask).to(torch.int8), dim=1, stable=True)[:, :kc]  # cube point indices first
        cp = torch.gather(pts, 1, order[..., None].expand(-1, -1, 3))  # (N, kc, 3)
        valid = torch.gather(mask, 1, order)
        occluded = torch.zeros(n, kc, dtype=torch.bool, device=pc.device)
        robot = ~mask
        for s in range(0, n, 32):
            e = min(n, s + 32)
            d = self.cam[None, None] - cp[s:e]  # (b, kc, 3)
            L = d.norm(dim=-1, keepdim=True)
            d = d / L
            q = pts[s:e][:, None, :, :] - cp[s:e][:, :, None, :]  # (b, kc, P, 3)
            t = (q * d[:, :, None, :]).sum(-1)  # along-ray distance
            perp = (q - t[..., None] * d[:, :, None, :]).norm(dim=-1)
            hit = (t > 0.01) & (t < L) & (perp < OCCLUDE_R) & robot[s:e][:, None, :]
            occluded[s:e] = hit.any(-1)
        occ_full = torch.zeros_like(mask)
        occ_full.scatter_(1, order, occluded & valid)
        self._acc("occluded_frac", (occ_full.sum(1).float() / cnt[:, 0]).mean().item())
        return vis & ~occ_full

    def _refill(self, pc, mask, keep):
        """Replace removed cube points (mask & ~keep) by copies of kept cube points of the same env."""
        n, _, P = pc.shape
        removed = mask & ~keep
        if not bool(removed.any()):
            return pc, mask
        has = keep.any(1)
        # sample a source index per point: from kept cube points (or any robot point if none are kept)
        src_pool = torch.where(has[:, None], keep, ~mask)
        w = src_pool.float() + 1e-12
        src = torch.multinomial(w, P, replacement=True)  # (N, P)
        src_pc = torch.gather(pc, 2, src[:, None, :].expand(-1, 3, -1))
        pc = torch.where(removed[:, None, :], src_pc, pc)
        mask = torch.where(removed, has[:, None].expand(-1, P), mask)
        return pc, mask

    # -- timing ---------------------------------------------------------------------------------------------------
    def _timing(self, env, pc, mask):
        ep_len = env.episode_length_buf.clone()
        if self._hist is None:
            self._hist = []
        k_lag = int(self.mods.get("lag", 0))
        k_stale = int(self.mods.get("stale", 1)) or 1
        fresh = torch.zeros(self.n, dtype=torch.bool, device=pc.device)
        if self._prev_len is not None:
            fresh = ep_len < self._prev_len  # env was reset: no old frames of this episode exist
        self._prev_len = ep_len
        # history of k_lag + 1 frames; reset envs get the current frame everywhere
        self._hist = [(torch.where(fresh[:, None, None], pc, h), torch.where(fresh[:, None], mask, hm))
                      for h, hm in self._hist]
        self._hist.append((pc, mask))
        self._hist = self._hist[-(k_lag + 1):]
        out_pc, out_m = self._hist[0]
        if k_stale > 1:
            if self._held is None:
                self._held = (out_pc, out_m)
            refresh = (ep_len % k_stale == 0) | fresh
            self._held = (torch.where(refresh[:, None, None], out_pc, self._held[0]),
                          torch.where(refresh[:, None], out_m, self._held[1]))
            out_pc, out_m = self._held
        return out_pc, out_m
