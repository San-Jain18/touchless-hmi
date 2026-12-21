"""
Feature engineering for hand gestures
-------------------------------------
Input : normalised landmarks, shape (n, 63)  (wrist-centred, palm-scaled,
        left hands mirrored - exactly what's stored in gestures.csv)
Output: richer features that describe the hand SHAPE in a way that is
        stable across different people and hand sizes.

Added features (40):
  * 15 joint bend angles  (3 per finger)        -> "how curled is each finger"
                                                   fixes fist vs thumbs_up, pinch vs point
  * 10 fingertip-to-fingertip distances
  *  2 thumb-tip to index/middle knuckle dists  -> thumb tucked in or out?
  * 2+2+2 direction vectors (unit, x/y)         -> where thumb / index / whole hand points
                                                   fixes thumbs_up vs thumbs_down
  *  7 extra: fingertip heights relative to their own knuckle (y), palm-facing (z normal)
"""

import numpy as np

FINGERS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12],
           [0, 13, 14, 15, 16], [0, 17, 18, 19, 20]]
TIPS = [4, 8, 12, 16, 20]
MCPS = [2, 5, 9, 13, 17]
TIP_PAIRS = [(a, b) for i, a in enumerate(TIPS) for b in TIPS[i + 1:]]


def _angle(a, b, c):
    """Angle at b (radians) for batches of points a, b, c: (n, 3)."""
    v1, v2 = a - b, c - b
    cos = np.sum(v1 * v2, axis=1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-6)
    return np.arccos(np.clip(cos, -1.0, 1.0))


def _unit_xy(v):
    v = v[:, :2]
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-6)


def engineered(X63):
    P = np.asarray(X63, dtype=np.float32).reshape(-1, 21, 3)
    feats = []

    for chain in FINGERS:                                   # 15 bend angles
        for a, b, c in zip(chain, chain[1:], chain[2:]):
            feats.append(_angle(P[:, a], P[:, b], P[:, c]))

    for a, b in TIP_PAIRS:                                  # 10 tip distances
        feats.append(np.linalg.norm(P[:, a] - P[:, b], axis=1))
    feats.append(np.linalg.norm(P[:, 4] - P[:, 5], axis=1))  # thumb tip -> index MCP
    feats.append(np.linalg.norm(P[:, 4] - P[:, 9], axis=1))  # thumb tip -> middle MCP

    dirs = [_unit_xy(P[:, 4] - P[:, 2]),                    # thumb direction
            _unit_xy(P[:, 8] - P[:, 5]),                    # index direction
            _unit_xy(P[:, 9] - P[:, 0])]                    # whole-hand direction
    feats = [f[:, None] for f in feats] + dirs

    tip_vs_mcp = np.stack([P[:, t, 1] - P[:, m, 1] for t, m in zip(TIPS, MCPS)], axis=1)
    normal = np.cross(P[:, 5] - P[:, 0], P[:, 17] - P[:, 0])
    normal = normal / (np.linalg.norm(normal, axis=1, keepdims=True) + 1e-6)
    feats += [tip_vs_mcp, normal[:, 2:3], P[:, 4, 1:2] - P[:, 0, 1:2]]

    return np.concatenate(feats, axis=1).astype(np.float32)


FEATURE_SETS = {
    "raw":      lambda X: np.asarray(X, dtype=np.float32),
    "eng":      engineered,
    "raw+eng":  lambda X: np.concatenate([np.asarray(X, np.float32), engineered(X)], axis=1),
}


def build_features(X63, feature_set="raw"):
    X63 = np.asarray(X63, dtype=np.float32).reshape(-1, 63)
    return FEATURE_SETS[feature_set](X63)