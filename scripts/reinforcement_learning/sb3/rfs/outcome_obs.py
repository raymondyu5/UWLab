"""Explicit attempt-outcome signals for the recurrent policy's memory (obs key ``meta_outcome``,
memory_inputs="proprio_outcome").

The memory otherwise has to infer misses and grasps from joint positions, actions and the scalar reward. This module
tracks, per env, reaches / misses / grasps / lifts / successes within the current attempt and summarizes the previous
attempt of the same meta-episode. A reach and a miss use the same rule as the eval's retry metric
(scripts/eval/robustness_metrics.py): a reach starts when the mean fingertip -> cube distance d < 12 cm and ends (a
miss) when d > 20 cm while the cube is not lifted.

PRIVILEGED: d and the miss offset use the simulator's cube pose (on hardware they would need a cube pose estimate).
Grasp / lift / success come from the env's metric terms (is_grasped, is_lifted, is_success).

meta_outcome layout (OUTCOME_DIM = 22; distances in dm so they are O(1)):
  current attempt, state      0 grasped  1 lifted  2 success
  current attempt, events     3 miss  4 grasp  5 lift  6 success  7 drop (lifted -> not lifted without success)
                              (1 if the event happened during the last policy step, else 0)
  current attempt, misses     8 number of misses so far / 3
                              9 closest d of the last miss (dm)   10-12 cube - fingertip mean at that point (dm)
  previous attempt summary    13 succeeded  14 grasped  15 lifted  16 misses / 3
                              17 closest d of its last miss (dm)  18-20 its offset (dm)
                              21 step of its first success / attempt length (1 if none)
  (zeros on the first attempt of a meta-episode)
"""

from __future__ import annotations

import torch

OUTCOME_DIM = 22
REACH_NEAR, REACH_FAR = 0.12, 0.20  # m, = robustness_metrics.DEFAULTS
FINGERTIPS = ("fingertip", "thumb_fingertip", "fingertip_2", "fingertip_3")


class OutcomeTracker:
    def __init__(self, isaac_env, object_name: str = "grasp_object"):
        self.env = isaac_env
        self.obj = isaac_env.scene[object_name]
        self.robot = isaac_env.scene["robot"]
        self.tip_ids = [self.robot.find_bodies(n)[0][0] for n in FINGERTIPS]
        n, dev = isaac_env.num_envs, isaac_env.device
        self.n, self.dev = n, dev
        z = lambda *s: torch.zeros(n, *s, device=dev)
        self.near = torch.zeros(n, dtype=torch.bool, device=dev)
        self.reach_min = torch.full((n,), float("inf"), device=dev)  # closest d in the current reach
        self.reach_off = z(3)                                        # cube - tips at that point
        self.prev_state = torch.zeros(n, 3, dtype=torch.bool, device=dev)  # grasped, lifted, success
        self.ever = torch.zeros(n, 3, dtype=torch.bool, device=dev)
        self.events = z(5)  # miss, grasp, lift, success, drop since the last obs
        self.n_miss = z()
        self.miss_d, self.miss_off = z(), z(3)
        self.steps, self.first_succ = z(), torch.full((n,), -1.0, device=dev)
        self.prev = z(9)  # previous attempt summary (slots 13-21)
        self._calls, self._acc = 0, z(OUTCOME_DIM)[0].double()

    def _measure(self):
        m = self.env.metrics.get_metrics_tensors()
        state = torch.stack([m["is_grasped"].bool(), m["is_lifted"].bool(), m["is_success"].bool()], -1)
        cube = self.obj.data.root_pos_w
        tips = self.robot.data.body_pos_w[:, self.tip_ids].mean(1)
        off = cube - tips
        return state, off.norm(dim=-1), off

    def update(self, reset: torch.Tensor, meta_start: torch.Tensor | None = None) -> None:
        """Call after every env.step (physics step). reset: envs reset by that step (their state is post-reset: the
        finished attempt is summarized from what was tracked up to the step before). meta_start: of those, the ones
        that started a new meta-episode (their previous-attempt summary is cleared)."""
        reset = reset.bool()
        if bool(reset.any()):
            self._end_attempt(reset, meta_start)
        state, d, off = self._measure()
        live = ~reset
        lifted = state[:, 1]
        # reaches / misses
        start = live & ~self.near & (d < REACH_NEAR)
        self.near |= start
        closer = self.near & (d < self.reach_min)
        self.reach_min = torch.where(closer, d, self.reach_min)
        self.reach_off = torch.where(closer[:, None], off, self.reach_off)
        miss = live & self.near & (d > REACH_FAR) & ~lifted
        if bool(miss.any()):
            self.n_miss += miss.float()
            self.miss_d = torch.where(miss, self.reach_min, self.miss_d)
            self.miss_off = torch.where(miss[:, None], self.reach_off, self.miss_off)
            self.near &= ~miss
            self.reach_min[miss] = float("inf")
        # rising edges of grasped / lifted / success, falling edge of lifted without success = drop
        rise = live[:, None] & state & ~self.prev_state
        drop = live & self.prev_state[:, 1] & ~lifted & ~state[:, 2]
        self.events[:, 0] = torch.maximum(self.events[:, 0], miss.float())
        self.events[:, 1:4] = torch.maximum(self.events[:, 1:4], rise.float())
        self.events[:, 4] = torch.maximum(self.events[:, 4], drop.float())
        self.ever |= live[:, None] & state
        first = live & state[:, 2] & (self.first_succ < 0)
        self.first_succ = torch.where(first, self.steps, self.first_succ)
        self.steps += live.float()
        self.prev_state = torch.where(live[:, None], state, self.prev_state)

    def _end_attempt(self, ids: torch.Tensor, meta_start: torch.Tensor | None) -> None:
        T = self.steps.clamp(min=1)
        summary = torch.cat([self.ever.float(), (self.n_miss / 3)[:, None], (10 * self.miss_d)[:, None],
                             10 * self.miss_off,
                             torch.where(self.first_succ >= 0, self.first_succ / T, torch.ones_like(T))[:, None]], -1)
        new_meta = ids & meta_start.bool() if meta_start is not None else torch.zeros_like(ids)
        self.prev = torch.where(ids[:, None], summary, self.prev)
        self.prev[new_meta] = 0.0
        for x in (self.near, self.prev_state, self.ever):
            x[ids] = False
        for x in (self.reach_off, self.events, self.n_miss, self.miss_d, self.miss_off, self.steps):
            x[ids] = 0.0
        self.reach_min[ids] = float("inf")
        self.first_succ[ids] = -1.0

    def clear_all(self) -> None:
        """Explicit full reset (RFSWrapper.reset): every env starts a new meta-episode."""
        ids = torch.ones(self.n, dtype=torch.bool, device=self.dev)
        self._end_attempt(ids, ids)
        self.prev_state = self._measure()[0]

    def obs(self) -> torch.Tensor:
        """(N, OUTCOME_DIM); clears the event pulses (they mark the policy step that just ended)."""
        state = self.prev_state.float()
        cur = torch.cat([state, self.events, (self.n_miss / 3)[:, None], (10 * self.miss_d)[:, None],
                         10 * self.miss_off], -1)
        self.events.zero_()
        o = torch.cat([cur, self.prev], -1)
        self._calls += 1
        self._acc += o.mean(0).double()
        if self._calls % 2000 == 0:  # sanity log: per-slot mean over the last 2000 obs
            a = (self._acc / 2000).tolist()
            print("[outcome_obs] mean over 2000 steps: state g/l/s %.3f %.3f %.3f | events miss/grasp/lift/succ/drop "
                  "%.4f %.4f %.4f %.4f %.4f | n_miss/3 %.3f miss_d %.3f | prev succ/grasp/lift %.3f %.3f %.3f "
                  "n_miss/3 %.3f miss_d %.3f t_succ %.3f" % tuple(a[0:10] + a[13:17] + [a[17], a[21]]), flush=True)
            self._acc.zero_()
        return o
