"""Hand-designed postural synergies ("eigengrasps") for the left Sharpa hand.

Joint order is the canonical hand order (``robots._SHARPA_JOINTS``, policy action columns 7:29).
Synergies are direction vectors in joint radians. They are converted to the policy's normalized
hand-action units (a = 2 (q - lo) / (hi - lo) - 1) and orthonormalized there, so a projection treats
every joint's range equally and acts directly on policy hand actions.

Design notes:
- PIP and DIP move together, DIP = 0.8 PIP (the ratio of their ranges; the human DIP/PIP coupling
  is ~0.6-1.0). This coupling is in every finger synergy.
- Finger MCP abduction has a +-2 deg range on this hand; no synergy moves it (fixed at the offset).
- Thumb abduction joints have unverified sign conventions, so each one sits alone in its own
  synergy: a span does not depend on a single vector's sign, only on relative signs inside a vector.
- ``SYNERGY_ORDER`` is ordered from most to least essential so ``k`` leading synergies form a
  nested family for sweeps.
"""

from __future__ import annotations

import torch

HAND_JOINTS = (
    "thumb_CMC_FE", "thumb_CMC_AA", "thumb_MCP_FE", "thumb_MCP_AA", "thumb_IP",
    "index_MCP_FE", "index_MCP_AA", "index_PIP", "index_DIP",
    "middle_MCP_FE", "middle_MCP_AA", "middle_PIP", "middle_DIP",
    "ring_MCP_FE", "ring_MCP_AA", "ring_PIP", "ring_DIP",
    "pinky_CMC", "pinky_MCP_FE", "pinky_MCP_AA", "pinky_PIP", "pinky_DIP",
)
J = {n: i for i, n in enumerate(HAND_JOINTS)}
FINGERS = ("index", "middle", "ring", "pinky")
DIP_PER_PIP = 0.8


def _vec(**w) -> torch.Tensor:
    v = torch.zeros(len(HAND_JOINTS))
    for k, val in w.items():
        v[J[k]] = val
    return v


def _finger_flex(finger: str, mcp: float, curl: float) -> dict[str, float]:
    """MCP flexion plus coupled PIP/DIP curl for one finger."""
    return {f"{finger}_MCP_FE": mcp, f"{finger}_PIP": curl, f"{finger}_DIP": DIP_PER_PIP * curl}


def _fingers(weights: dict[str, float], mcp: float, curl: float) -> dict[str, float]:
    out: dict[str, float] = {}
    for f, w in weights.items():
        out.update(_finger_flex(f, w * mcp, w * curl))
    return out


ALL4 = {f: 1.0 for f in FINGERS}

SYNERGIES: dict[str, torch.Tensor] = {
    # 1. Power close: all fingers curl together, thumb flexes toward the palm, slight palm cupping.
    "power_close": _vec(**_fingers(ALL4, 1.0, 1.0), thumb_CMC_FE=0.6, thumb_MCP_FE=0.5, thumb_IP=0.5,
                        pinky_CMC=0.15),
    # 2. Thumb opposition: thumb swings across the palm (CMC flexion with a little MCP flexion).
    "thumb_oppose": _vec(thumb_CMC_FE=1.0, thumb_MCP_FE=0.3),
    # 3. Hook vs flat: MCP flexion against PIP/DIP curl (flat "lumbrical" grip <-> hook grip).
    "hook_vs_flat": _vec(**_fingers(ALL4, 1.0, -1.0)),
    # 4. Thumb tip curl: MCP + IP flexion.
    "thumb_curl": _vec(thumb_MCP_FE=1.0, thumb_IP=1.0),
    # 5. Precision vs power: radial (index/middle) fingers against ulnar (ring/pinky).
    "radial_vs_ulnar": _vec(**_fingers({"index": 1.0, "middle": 0.33, "ring": -0.33, "pinky": -1.0}, 1.0, 1.0)),
    # 6. Thumb CMC abduction (alone: sign convention unverified).
    "thumb_abduct": _vec(thumb_CMC_AA=1.0),
    # 7. Index isolation (pointing / pinch with the thumb).
    "index_only": _vec(**_finger_flex("index", 1.0, 1.0)),
    # 8. Palm cupping: pinky metacarpal.
    "palm_cup": _vec(pinky_CMC=1.0),
}
SYNERGY_ORDER = tuple(SYNERGIES)


def anatomical_directions() -> torch.Tensor:
    """Mild constraint (14 dims): all thumb joints free, per-finger MCP free, PIP/DIP coupled,
    pinky CMC free, finger MCP abduction fixed. Returns (14, 22) radian directions."""
    rows = [_vec(**{n: 1.0}) for n in HAND_JOINTS[:5]]
    for f in FINGERS:
        rows.append(_vec(**{f"{f}_MCP_FE": 1.0}))
        rows.append(_vec(**{f"{f}_PIP": 1.0, f"{f}_DIP": DIP_PER_PIP}))
    rows.append(_vec(pinky_CMC=1.0))
    return torch.stack(rows)


def synergy_directions(k: int) -> torch.Tensor:
    """First ``k`` hand-designed synergies, (k, 22) radian directions."""
    return torch.stack([SYNERGIES[n] for n in SYNERGY_ORDER[:k]])


def to_action_basis(directions_rad: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """Convert (k, 22) radian directions to an orthonormal (22, k) basis in hand-action units."""
    d = directions_rad.to(lo) * (2.0 / (hi - lo))  # (k, 22)
    q, r = torch.linalg.qr(d.T)  # (22, k)
    assert (r.diagonal().abs() > 1e-6).all(), "synergy directions are linearly dependent"
    return q


def project_hand_actions(a: torch.Tensor, basis: torch.Tensor, offset: torch.Tensor) -> torch.Tensor:
    """Project (N, 22) hand actions onto offset + span(basis); clamp to the action range."""
    a = a.clamp(-1.0, 1.0)
    z = (a - offset) @ basis
    return (offset + z @ basis.T).clamp(-1.0, 1.0)
