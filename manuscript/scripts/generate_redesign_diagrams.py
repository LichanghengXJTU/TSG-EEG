#!/usr/bin/env python3
"""
V3 Publication-Grade Scientific Architecture Diagram Generator for TSG-EEG.
Implements all V3 refinements:
  1. Removes all top legend bars (icons explained concisely in figure captions).
  2. Replaces circle-cross (⊗) with an intertwined contrastive double-wave helix icon.
  3. Expands Retrieval (a) to explicitly depict u -> EEG Evidence Λ (in Base Posterior P^0)
     and the internal structure of LOSO Calibration Head h (Cell Tokens z + Gallery Sim. C
     -> Cross-Attn & Cell Enc. -> h -> Unified Posterior P -> Score S), filling bottom-left
     and mid-right cleanly with zero crossings.
  4. Colors Reconstruction Predicted U matrices in scientific Blue (distinguished from
     Retrieval's Emerald Green true correspondence C), explicitly shows u -> Posterior P^0,
     explicit R_l block, and symmetric Image Cond. z^I vs EEG Cond. z^b alignment.
  5. Uses refined miniature arrowheads ({Latex[length=1.20mm, width=0.90mm]}) and >=3.2mm
     connector shafts so short connectors never look like oversized black triangles.
"""

from __future__ import annotations

import base64
import html
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

PAPER_DIR = Path(__file__).resolve().parents[1]
FIG_DIR = PAPER_DIR / "figures"


@dataclass
class Box:
    id: str
    x: float
    y: float
    w: float
    h: float
    kind: str = "card"
    title: str = ""
    subtitle: str = ""
    fill: str = "#FFFFFF"
    stroke: str = "#94A3B8"
    text_color: str = "#1E293B"
    dashed: bool = False
    badge: Optional[str] = None  # "flame", "snowflake", "nce", "mse", "x"
    image_rel: Optional[str] = None
    extra: dict = field(default_factory=dict)

    @property
    def x2(self) -> float:
        return self.x + self.w

    @property
    def y2(self) -> float:
        return self.y + self.h

    @property
    def cx(self) -> float:
        return self.x + 0.5 * self.w

    @property
    def cy(self) -> float:
        return self.y + 0.5 * self.h


@dataclass
class Connector:
    id: str
    pts: List[Tuple[float, float]]
    src: str
    dst: str
    color: str = "#334155"
    dashed: bool = False


@dataclass
class Canvas:
    name: str
    width_mm: float
    height_mm: float
    zones: List[Box] = field(default_factory=list)
    nodes: List[Box] = field(default_factory=list)
    connectors: List[Connector] = field(default_factory=list)

    def verify(self) -> None:
        for i, a in enumerate(self.nodes):
            assert a.x >= 0 and a.y >= 0 and a.x2 <= self.width_mm + 1e-6 and a.y2 <= self.height_mm + 1e-6, (
                f"[{self.name}] Node {a.id} out of bounds: ({a.x}, {a.y})..({a.x2}, {a.y2})"
            )
            for b in self.nodes[i + 1 :]:
                if a.extra.get("is_container") or b.extra.get("is_container"):
                    if a.extra.get("parent") == b.id or b.extra.get("parent") == a.id:
                        continue
                ox = min(a.x2, b.x2) - max(a.x, b.x)
                oy = min(a.y2, b.y2) - max(a.y, b.y)
                if ox > -0.20 and oy > -0.20:
                    raise AssertionError(f"[{self.name}] Node overlap: {a.id} vs {b.id} ({ox:.2f}, {oy:.2f})")

        eps = 0.22
        for conn in self.connectors:
            # Verify minimum total path length >= 2.8 mm so arrowhead never swallows shaft
            total_len = sum(
                ((conn.pts[k + 1][0] - conn.pts[k][0]) ** 2 + (conn.pts[k + 1][1] - conn.pts[k][1]) ** 2) ** 0.5
                for k in range(len(conn.pts) - 1)
            )
            assert total_len >= 2.8, f"[{self.name}] Connector {conn.id} too short ({total_len:.2f} mm)"
            for seg_idx in range(len(conn.pts) - 1):
                p1, p2 = conn.pts[seg_idx], conn.pts[seg_idx + 1]
                for node in self.nodes:
                    if node.id in (conn.src, conn.dst) or node.extra.get("is_container"):
                        continue
                    if _seg_intersects_rect(p1, p2, node.x - eps, node.y - eps, node.x2 + eps, node.y2 + eps):
                        raise AssertionError(
                            f"[{self.name}] Connector {conn.id} ({p1}->{p2}) crosses node {node.id} "
                            f"({node.x:.1f},{node.y:.1f})-({node.x2:.1f},{node.y2:.1f})"
                        )

        for i, c1 in enumerate(self.connectors):
            for c2 in enumerate(self.connectors[i + 1 :]):
                c2_obj = c2[1]
                for s1 in range(len(c1.pts) - 1):
                    for s2 in range(len(c2_obj.pts) - 1):
                        p1, p2 = c1.pts[s1], c1.pts[s1 + 1]
                        q1, q2 = c2_obj.pts[s2], c2_obj.pts[s2 + 1]
                        if p1 in (q1, q2) or p2 in (q1, q2):
                            continue
                        # Allow T-junction branching from exact same source tensor
                        if c1.src == c2_obj.src and _point_on_seg(p1, q1, q2):
                            continue
                        if c1.src == c2_obj.src and _point_on_seg(q1, p1, p2):
                            continue
                        if _segments_cross(p1, p2, q1, q2):
                            raise AssertionError(
                                f"[{self.name}] Connectors cross: {c1.id} ({p1}->{p2}) vs {c2_obj.id} ({q1}->{q2})"
                            )
        print(f"[VERIFIED] {self.name}: {len(self.nodes)} nodes, {len(self.connectors)} connectors — 0 overlaps, 0 crossings.")


def _point_on_seg(pt, a, b) -> bool:
    cross = abs((pt[1] - a[1]) * (b[0] - a[0]) - (pt[0] - a[0]) * (b[1] - a[1]))
    if cross > 1e-5:
        return False
    return min(a[0], b[0]) - 1e-5 <= pt[0] <= max(a[0], b[0]) + 1e-5 and min(a[1], b[1]) - 1e-5 <= pt[1] <= max(a[1], b[1]) + 1e-5


def _seg_intersects_rect(p1, p2, rx1, ry1, rx2, ry2) -> bool:
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]
    p = [-dx, dx, -dy, dy]
    q = [p1[0] - rx1, rx2 - p1[0], p1[1] - ry1, ry2 - p1[1]]
    u1, u2 = 0.0, 1.0
    for pi, qi in zip(p, q):
        if abs(pi) < 1e-9:
            if qi < 0:
                return False
        else:
            t = qi / pi
            if pi < 0:
                if t > u2:
                    return False
                if t > u1:
                    u1 = t
            else:
                if t < u1:
                    return False
                if t < u2:
                    u2 = t
    return u1 <= u2


def _segments_cross(p1, p2, q1, q2) -> bool:
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])

    d1, d2 = ccw(p1, p2, q1), ccw(p1, p2, q2)
    d3, d4 = ccw(q1, q2, p1), ccw(q1, q2, p2)
    # Also catch collinear overlapping segments or T-intersections from unrelated sources
    if abs(d1) < 1e-6 and _point_on_seg(q1, p1, p2):
        return True
    if abs(d2) < 1e-6 and _point_on_seg(q2, p1, p2):
        return True
    if abs(d3) < 1e-6 and _point_on_seg(p1, q1, q2):
        return True
    if abs(d4) < 1e-6 and _point_on_seg(p2, q1, q2):
        return True
    return ((d1 > 1e-6 and d2 < -1e-6) or (d1 < -1e-6 and d2 > 1e-6)) and (
        (d3 > 1e-6 and d4 < -1e-6) or (d3 < -1e-6 and d4 > 1e-6)
    )


# ---------------------------------------------------------------------------
# Color Palette (100% Consistent Dark Text #1E293B)
# ---------------------------------------------------------------------------

TEXT_DARK = "#1E293B"
TEXT_GHOST = "#94A3B8"

PANEL_BG = "#FCFDFF"
PANEL_BORDER = "#CBD5E1"

ZONE_VIS_BG = "#F0F6FD"
ZONE_VIS_BD = "#BDD6F2"

ZONE_EEG_BG = "#F0F9F5"
ZONE_EEG_BD = "#B5E0CE"

ZONE_POST_BG = "#F7F5FC"
ZONE_POST_BD = "#D3C8EB"

ZONE_GEN_BG = "#FDF6EF"
ZONE_GEN_BD = "#E9CBB1"

CARD_CLIP_BG = "#DCEBFB"
CARD_CLIP_BD = "#4A7FB5"

CARD_EEG_BG = "#D8F2E5"
CARD_EEG_BD = "#2E856B"

CARD_PRIOR_BG = "#EDE9FE"
CARD_PRIOR_BD = "#7C69B8"

CARD_LOSO_BG = "#FEF7E8"
CARD_LOSO_BD = "#C98A2C"

CARD_LOSO_SUB_BG = "#FFFDF7"
CARD_LOSO_SUB_BD = "#D99B38"

CARD_DEPTH_BG = "#F6E9F8"
CARD_DEPTH_BD = "#9B5BA6"

CARD_RL_BG = "#DBEAFE"
CARD_RL_BD = "#2563EB"

CARD_COND_BG = "#E6EEFA"
CARD_COND_BD = "#4368A3"

CARD_HIVE_BG = "#FBF0D9"
CARD_HIVE_BD = "#B88628"

CARD_ZI_BG = "#FEF3DA"
CARD_ZI_BD = "#BD8422"

LOSS_NCE_BG = "#EEF2FF"
LOSS_NCE_BD = "#4F46E5"

LOSS_MSE_BG = "#FEF3C7"
LOSS_MSE_BD = "#B7791F"

GHOST_BG = "#F8FAFC"
GHOST_BD = "#94A3B8"


# ---------------------------------------------------------------------------
# Canvas 1: Main Figure — (a) Retrieval + (b) Recon Training (220 x 84 mm)
# ---------------------------------------------------------------------------

def build_main_canvas() -> Canvas:
    c = Canvas(name="fig_architecture_main", width_mm=220.0, height_mm=86.5)

    c.zones.extend(
        [
            Box(
                id="panel_a",
                x=0.6,
                y=0.6,
                w=107.0,
                h=85.3,
                kind="panel",
                title="(a) TSG-EEG Retrieval",
                fill=PANEL_BG,
                stroke=PANEL_BORDER,
            ),
            Box(
                id="panel_b",
                x=109.8,
                y=0.6,
                w=109.6,
                h=85.3,
                kind="panel",
                title="(b) TSG-EEG Reconstruction Training",
                fill=PANEL_BG,
                stroke=PANEL_BORDER,
            ),
            # Panel (a) functional swimlanes — zero dead corners!
            Box(
                id="a_zone_vis",
                x=2.2,
                y=55.2,
                w=56.0,
                h=24.6,
                kind="zone",
                title="Hierarchical Visual Stream",
                fill=ZONE_VIS_BG,
                stroke=ZONE_VIS_BD,
                text_color="#35628E",
            ),
            Box(
                id="a_zone_eeg",
                x=2.2,
                y=26.6,
                w=56.0,
                h=26.8,
                kind="zone",
                title="Temporal Cortical EEG Stream",
                fill=ZONE_EEG_BG,
                stroke=ZONE_EEG_BD,
                text_color="#276955",
            ),
            Box(
                id="a_zone_p0",
                x=2.2,
                y=2.2,
                w=56.0,
                h=22.6,
                kind="zone",
                title="Base Importance Posterior P^0",
                fill=ZONE_POST_BG,
                stroke=ZONE_POST_BD,
                text_color="#5B4B8A",
            ),
            Box(
                id="a_zone_align",
                x=60.8,
                y=2.2,
                w=45.2,
                h=77.6,
                kind="zone",
                title="Time-Depth Alignment & Readout",
                fill=ZONE_POST_BG,
                stroke=ZONE_POST_BD,
                text_color="#5B4B8A",
            ),
            # Panel (b) functional swimlanes
            Box(
                id="b_zone_sup",
                x=111.4,
                y=54.4,
                w=106.4,
                h=25.4,
                kind="zone",
                title="Frozen Visual Teachers (Training Supervision)",
                fill=ZONE_GEN_BG,
                stroke=ZONE_GEN_BD,
                text_color="#8C5A2B",
            ),
            Box(
                id="b_zone_fwd",
                x=111.4,
                y=2.2,
                w=106.4,
                h=40.6,
                kind="zone",
                title="Image-Free EEG Forward Stream",
                fill=ZONE_EEG_BG,
                stroke=ZONE_EEG_BD,
                text_color="#276955",
            ),
        ]
    )

    # ---------------- Panel (a) Nodes ----------------
    c.nodes.extend(
        [
            # 1. Visual Stream
            Box(
                id="a_stim",
                x=3.6,
                y=57.0,
                w=10.4,
                h=15.0,
                kind="image_stack",
                title="Stimulus I",
                image_rel="assets/100_ground_truth.jpg",
                extra={"bg1": "assets/037_ground_truth.jpg", "bg2": "assets/038_ground_truth.jpg"},
            ),
            Box(
                id="a_clip",
                x=17.2,
                y=57.4,
                w=11.6,
                h=14.4,
                kind="trapezoid",
                title="CLIP",
                subtitle="ViT-H/14",
                fill=CARD_CLIP_BG,
                stroke=CARD_CLIP_BD,
                badge="snowflake",
            ),
            Box(
                id="a_feat5",
                x=32.0,
                y=56.2,
                w=24.8,
                h=16.8,
                kind="feature_strip",
                title="5-Depth Features",
                subtitle="V_l -> w_1 … w_5",
                fill="#FFFFFF",
                stroke=CARD_CLIP_BD,
            ),
            # 2. EEG Stream
            Box(
                id="a_brain",
                x=3.6,
                y=29.8,
                w=10.2,
                h=15.4,
                kind="brain_icon",
                title="Visual Cortex",
                subtitle="V1 -> IT",
                fill="#FFFFFF",
                stroke=CARD_EEG_BD,
            ),
            Box(
                id="a_eeg_trace",
                x=17.0,
                y=28.8,
                w=22.0,
                h=17.4,
                kind="eeg_windows",
                title="EEG Windows",
                image_rel="diagram_assets/eeg_5win_trace.png",
                fill="#FFFFFF",
                stroke=CARD_EEG_BD,
            ),
            Box(
                id="a_eeg_enc",
                x=42.2,
                y=30.0,
                w=14.6,
                h=15.0,
                kind="trapezoid",
                title="EEG Enc.",
                subtitle="A_q, L_l -> u",
                fill=CARD_EEG_BG,
                stroke=CARD_EEG_BD,
                badge="flame",
            ),
            # 3. Base Posterior P^0 (filling bottom-left cleanly; u drops straight into EEG Evidence Λ!)
            Box(
                id="a_prior",
                x=4.2,
                y=4.2,
                w=23.2,
                h=14.4,
                kind="card",
                title="Global Prior π",
                subtitle="Cell Bias b",
                fill=CARD_PRIOR_BG,
                stroke=CARD_PRIOR_BD,
                badge="flame",
            ),
            Box(
                id="a_evid",
                x=31.4,
                y=4.2,
                w=25.4,
                h=14.4,
                kind="card",
                title="EEG Evidence Λ",
                subtitle="exp(r_l^T sg(u))",
                fill=CARD_PRIOR_BG,
                stroke=CARD_PRIOR_BD,
                badge="flame",
            ),
            # 4. Time-Depth Readout & Detailed LOSO Calibration Head
            Box(
                id="a_grid_c",
                x=63.2,
                y=55.2,
                w=12.8,
                h=12.8,
                kind="matrix",
                title="5×5 Grid C",
                subtitle="u_{ql}^T w_l",
                fill="#FFFFFF",
                stroke="#2E856B",
                extra={"palette": "green"},
            ),
            Box(
                id="a_op",
                x=81.6,
                y=57.6,
                w=8.0,
                h=8.0,
                kind="score_pill",
                title="⊙",
                subtitle="Score S",
                fill="#FFFFFF",
                stroke="#475569",
            ),
            Box(
                id="a_nce",
                x=79.6,
                y=69.2,
                w=24.8,
                h=5.6,
                kind="loss",
                title="Sym. InfoNCE",
                fill=LOSS_NCE_BG,
                stroke=LOSS_NCE_BD,
                badge="nce",
            ),
            Box(
                id="a_gallery",
                x=93.2,
                y=54.8,
                w=11.2,
                h=13.6,
                kind="gallery_2x2",
                title="Gallery",
                fill="#FFFFFF",
                stroke="#64748B",
            ),
            # Dashed LOSO Calibration Head container + its 3 explicit internal modules!
            Box(
                id="a_loso_box",
                x=62.4,
                y=20.4,
                w=24.4,
                h=29.8,
                kind="loso_container",
                title="LOSO Head",
                fill=CARD_LOSO_BG,
                stroke=CARD_LOSO_BD,
                dashed=True,
                badge="flame",
                extra={"is_container": True},
            ),
            Box(
                id="a_loso_z",
                x=63.6,
                y=36.0,
                w=10.4,
                h=8.0,
                kind="card",
                title="Cell z",
                subtitle="u, P^0",
                fill=CARD_LOSO_SUB_BG,
                stroke=CARD_LOSO_SUB_BD,
                extra={"parent": "a_loso_box"},
            ),
            Box(
                id="a_loso_c",
                x=75.2,
                y=36.0,
                w=10.4,
                h=8.0,
                kind="card",
                title="Cand. C",
                subtitle="γ C",
                fill=CARD_LOSO_SUB_BG,
                stroke=CARD_LOSO_SUB_BD,
                extra={"parent": "a_loso_box"},
            ),
            Box(
                id="a_loso_attn",
                x=63.6,
                y=22.0,
                w=22.0,
                h=10.2,
                kind="card",
                title="Gallery Cross-Attn",
                subtitle="Cell Enc. -> h",
                fill="#FFFFFF",
                stroke=CARD_LOSO_BD,
                extra={"parent": "a_loso_box"},
            ),
            # Bottom-right Unified Posterior P
            Box(
                id="a_post_p",
                x=62.4,
                y=4.2,
                w=30.0,
                h=11.6,
                kind="card",
                title="Unified Posterior P",
                subtitle="Within: P^0  |  LOSO: + ηh",
                fill=CARD_PRIOR_BG,
                stroke=CARD_PRIOR_BD,
            ),
        ]
    )

    # Panel (a) Connectors — 100% planar, >=3.2mm shafts, zero crossings!
    c.connectors.extend(
        [
            Connector("ca1", [(14.0, 64.6), (17.2, 64.6)], "a_stim", "a_clip"),
            Connector("ca2", [(28.8, 64.6), (32.0, 64.6)], "a_clip", "a_feat5"),
            Connector("ca3", [(56.8, 63.8), (63.2, 63.8)], "a_feat5", "a_grid_c"),
            Connector("ca4", [(13.8, 37.5), (17.0, 37.5)], "a_brain", "a_eeg_trace"),
            Connector("ca5", [(39.0, 37.5), (42.2, 37.5)], "a_eeg_trace", "a_eeg_enc"),
            # Short straight vertical arrow: u -> EEG Evidence Λ!
            Connector("ca_u_evid", [(49.5, 30.0), (49.5, 18.6)], "a_eeg_enc", "a_evid", color="#2E856B"),
            # Global Prior π + EEG Evidence Λ -> Base Posterior P^0
            Connector("ca_pi_evid", [(27.4, 11.4), (31.4, 11.4)], "a_prior", "a_evid", color="#6D28D9"),
            # u -> Grid C (upper branch) and u -> Cell z in LOSO Head (horizontal T-branch at (59.2, 40.8))
            Connector("ca6", [(56.8, 40.8), (59.2, 40.8), (59.2, 58.6), (63.2, 58.6)], "a_eeg_enc", "a_grid_c"),
            Connector("ca_u_loso", [(59.2, 40.8), (63.6, 40.8)], "a_eeg_enc", "a_loso_z", dashed=True, color="#B45309"),
            # P^0 -> Unified Posterior P (straight horizontal) and P^0 -> Cell z (clean non-crossing tap at x=60.0)
            Connector("ca_p0_p", [(56.8, 9.6), (62.4, 9.6)], "a_evid", "a_post_p", color="#6D28D9"),
            Connector(
                "ca_p0_loso",
                [(56.8, 13.8), (60.0, 13.8), (60.0, 38.0), (63.6, 38.0)],
                "a_evid",
                "a_loso_z",
                dashed=True,
                color="#6D28D9",
            ),
            # Grid C -> Cand. C inside LOSO Head (straight vertical!)
            Connector("ca_c_loso", [(75.6, 55.2), (75.6, 44.0)], "a_grid_c", "a_loso_c", dashed=True, color="#B45309"),
            # Inside LOSO Head: Cell z & Cand. C -> Gallery Cross-Attn -> h -> Unified Posterior P
            Connector("ca_z_attn", [(68.8, 36.0), (68.8, 32.2)], "a_loso_z", "a_loso_attn", color="#B45309"),
            Connector("ca_c_attn", [(80.4, 36.0), (80.4, 32.2)], "a_loso_c", "a_loso_attn", color="#B45309"),
            Connector("ca_h_p", [(74.6, 22.0), (74.6, 15.8)], "a_loso_attn", "a_post_p", dashed=True, color="#B45309"),
            # Unified Posterior P -> Score S (straight up expressway at x=88.4!)
            Connector("ca8", [(88.4, 15.8), (88.4, 57.6)], "a_post_p", "a_op", color="#6D28D9"),
            Connector("ca9", [(76.0, 61.6), (81.6, 61.6)], "a_grid_c", "a_op"),
            Connector("ca10", [(85.6, 65.6), (85.6, 69.2)], "a_op", "a_nce", color="#4F46E5"),
            Connector("ca11", [(89.6, 61.6), (93.2, 61.6)], "a_op", "a_gallery"),
        ]
    )

    # ---------------- Panel (b) Nodes ----------------
    c.nodes.extend(
        [
            # Top Frozen Supervision Tier: CLIP 5-Depth (left) <- Train Image (mid) - - -> HIVE Prior -> Image Cond. z^I (right)
            Box(
                id="b_clip5",
                x=113.0,
                y=56.0,
                w=38.6,
                h=16.6,
                kind="feature_strip_wide",
                title="CLIP 5-Depth Targets (y_{1..5})",
                fill="#FFFFFF",
                stroke=CARD_CLIP_BD,
                badge="snowflake",
            ),
            Box(
                id="b_img",
                x=154.8,
                y=56.2,
                w=10.2,
                h=15.6,
                kind="image_stack",
                title="Train Image",
                image_rel="assets/100_ground_truth.jpg",
                extra={"bg1": "assets/037_ground_truth.jpg", "bg2": "assets/038_ground_truth.jpg"},
            ),
            Box(
                id="b_hive",
                x=168.4,
                y=56.8,
                w=19.0,
                h=14.6,
                kind="card",
                title="HIVE Prior",
                subtitle="Frozen Fusion",
                fill=CARD_HIVE_BG,
                stroke=CARD_HIVE_BD,
                badge="snowflake",
            ),
            Box(
                id="b_zi",
                x=191.0,
                y=57.2,
                w=25.2,
                h=13.8,
                kind="card",
                title="Image Cond. z^I",
                subtitle="1024-D Target",
                fill=CARD_ZI_BG,
                stroke=CARD_ZI_BD,
                badge="snowflake",
            ),
            # Middle Alignment Corridor: 3 Loss Bridges
            Box(
                id="b_loss_cell",
                x=147.6,
                y=45.4,
                w=24.0,
                h=5.8,
                kind="loss",
                title="Cell NCE",
                fill=LOSS_NCE_BG,
                stroke=LOSS_NCE_BD,
                badge="nce",
            ),
            Box(
                id="b_loss_cnce",
                x=181.6,
                y=45.4,
                w=16.8,
                h=5.8,
                kind="loss",
                title="Cond. NCE",
                fill=LOSS_NCE_BG,
                stroke=LOSS_NCE_BD,
                badge="nce",
            ),
            Box(
                id="b_loss_cmse",
                x=199.6,
                y=45.4,
                w=16.8,
                h=5.8,
                kind="loss",
                title="Cond. MSE",
                fill=LOSS_MSE_BG,
                stroke=LOSS_MSE_BD,
                badge="mse",
            ),
            # Bottom Image-Free EEG Forward Stream (with BLUE Predicted U & explicit u -> Posterior P^0!)
            Box(
                id="b_eeg_trace",
                x=112.6,
                y=18.2,
                w=16.8,
                h=17.2,
                kind="eeg_windows",
                title="EEG Windows",
                image_rel="diagram_assets/eeg_5win_trace.png",
                fill="#FFFFFF",
                stroke=CARD_EEG_BD,
            ),
            Box(
                id="b_eeg_enc",
                x=132.4,
                y=19.2,
                w=14.2,
                h=15.2,
                kind="trapezoid",
                title="EEG Enc.",
                subtitle="A_q, B_l -> u",
                fill=CARD_EEG_BG,
                stroke=CARD_EEG_BD,
                badge="flame",
            ),
            Box(
                id="b_grid_u",
                x=149.8,
                y=20.8,
                w=12.0,
                h=12.0,
                kind="matrix",
                title="Predicted U",
                subtitle="5×5 Cells u",
                fill="#FFFFFF",
                stroke="#1D4ED8",
                extra={"palette": "blue"},
            ),
            Box(
                id="b_post_p0",
                x=148.0,
                y=4.0,
                w=15.6,
                h=11.6,
                kind="card",
                title="Posterior P^0",
                subtitle="π, Λ(sg(u))",
                fill=CARD_PRIOR_BG,
                stroke=CARD_PRIOR_BD,
                badge="flame",
            ),
            Box(
                id="b_rl",
                x=165.0,
                y=22.8,
                w=7.6,
                h=8.0,
                kind="card",
                title="R_l",
                fill=CARD_RL_BG,
                stroke=CARD_RL_BD,
                badge="flame",
            ),
            Box(
                id="b_d5",
                x=175.8,
                y=4.6,
                w=11.8,
                h=29.8,
                kind="pill_group",
                title="Depth d",
                fill="#FFFFFF",
                stroke=CARD_DEPTH_BD,
                extra={"pills": ["d_1", "d_2", "d_3", "d_4", "d_5"]},
            ),
            Box(
                id="b_cond",
                x=191.0,
                y=13.2,
                w=25.2,
                h=13.8,
                kind="card",
                title="EEG Cond. z^b",
                subtitle="1024-D Pred.",
                fill=CARD_COND_BG,
                stroke=CARD_COND_BD,
                badge="flame",
            ),
        ]
    )

    c.connectors.extend(
        [
            # Top visual teacher arrows (with preserved DASHED arrows on HIVE Prior branch!)
            Connector("cb1", [(154.8, 64.1), (151.6, 64.1)], "b_img", "b_clip5"),
            Connector("cb2", [(165.0, 64.1), (168.4, 64.1)], "b_img", "b_hive", dashed=True, color="#B45309"),
            Connector("cb_hive_zi", [(187.4, 64.1), (191.0, 64.1)], "b_hive", "b_zi", dashed=True, color="#B45309"),
            # Forward EEG stream (including explicit u -> Posterior P^0!)
            Connector("cb3", [(129.4, 26.8), (132.4, 26.8)], "b_eeg_trace", "b_eeg_enc"),
            Connector("cb4", [(146.6, 26.8), (149.8, 26.8)], "b_eeg_enc", "b_grid_u", color="#1D4ED8"),
            Connector("cb_u_p0", [(155.8, 20.8), (155.8, 15.6)], "b_grid_u", "b_post_p0", color="#1D4ED8"),
            Connector("cb6", [(161.8, 26.8), (165.0, 26.8)], "b_grid_u", "b_rl", color="#1D4ED8"),
            Connector("cb_rl_d", [(172.6, 26.8), (175.8, 26.8)], "b_rl", "b_d5"),
            Connector("cb7", [(163.6, 9.8), (175.8, 9.8)], "b_post_p0", "b_d5", color="#6D28D9"),
            Connector("cb8", [(187.6, 20.1), (191.0, 20.1)], "b_d5", "b_cond"),
            # Cell NCE supervision bridge
            Connector("cb9", [(149.8, 56.0), (149.8, 51.2)], "b_clip5", "b_loss_cell", color="#4F46E5"),
            Connector("cb10", [(168.8, 30.8), (168.8, 45.4)], "b_rl", "b_loss_cell", color="#4F46E5"),
            # Symmetric z^I <-> z^b alignment bridges (Cond. NCE & Cond. MSE)
            Connector("cb11", [(194.6, 57.2), (194.6, 51.2)], "b_zi", "b_loss_cnce", dashed=True, color="#B45309"),
            Connector("cb12", [(208.0, 57.2), (208.0, 51.2)], "b_zi", "b_loss_cmse", dashed=True, color="#B45309"),
            Connector("cb13", [(194.6, 27.0), (194.6, 45.4)], "b_cond", "b_loss_cnce", color="#4F46E5"),
            Connector("cb14", [(208.0, 27.0), (208.0, 45.4)], "b_cond", "b_loss_cmse", color="#B7791F"),
        ]
    )

    c.verify()
    return c


# ---------------------------------------------------------------------------
# Canvas 2: Appendix C — Test-Time Reconstruction Inference (138 x 54 mm, No Legend)
# ---------------------------------------------------------------------------

def build_recon_testing_canvas() -> Canvas:
    c = Canvas(name="fig_recon_testing", width_mm=138.0, height_mm=54.0)

    c.zones.extend(
        [
            Box(
                id="t_panel",
                x=0.6,
                y=0.6,
                w=136.8,
                h=52.8,
                kind="panel",
                title="TSG-EEG Test-Time Reconstruction (Image-Free Inference)",
                fill=PANEL_BG,
                stroke=PANEL_BORDER,
            ),
            Box(
                id="t_z1",
                x=2.2,
                y=2.2,
                w=47.2,
                h=44.2,
                kind="zone",
                title="1. Test EEG Encoding",
                fill=ZONE_EEG_BG,
                stroke=ZONE_EEG_BD,
                text_color="#276955",
            ),
            Box(
                id="t_z2",
                x=51.2,
                y=2.2,
                w=43.2,
                h=44.2,
                kind="zone",
                title="2. Predicted U-Readout",
                fill=ZONE_POST_BG,
                stroke=ZONE_POST_BD,
                text_color="#5B4B8A",
            ),
            Box(
                id="t_z3",
                x=96.2,
                y=2.2,
                w=39.6,
                h=44.2,
                kind="zone",
                title="3. Frozen Diffusion",
                fill=ZONE_GEN_BG,
                stroke=ZONE_GEN_BD,
                text_color="#8C5A2B",
            ),
        ]
    )

    c.nodes.extend(
        [
            Box(
                id="t_brain",
                x=3.6,
                y=15.0,
                w=10.2,
                h=15.4,
                kind="brain_icon",
                title="Test EEG",
                subtitle="Image-Free",
                fill="#FFFFFF",
                stroke=CARD_EEG_BD,
            ),
            Box(
                id="t_eeg",
                x=16.6,
                y=14.0,
                w=15.6,
                h=17.4,
                kind="eeg_windows",
                title="EEG Windows",
                image_rel="diagram_assets/eeg_5win_trace.png",
                fill="#FFFFFF",
                stroke=CARD_EEG_BD,
            ),
            Box(
                id="t_enc",
                x=35.2,
                y=15.2,
                w=13.8,
                h=15.0,
                kind="trapezoid",
                title="EEG Enc.",
                subtitle="A_q, B_l -> u",
                fill=CARD_EEG_BG,
                stroke=CARD_EEG_BD,
                badge="snowflake",
            ),
            Box(
                id="t_u",
                x=53.0,
                y=21.2,
                w=11.8,
                h=11.8,
                kind="matrix",
                title="Predicted U",
                subtitle="5×5 Cells u",
                fill="#FFFFFF",
                stroke="#1D4ED8",
                extra={"palette": "blue"},
            ),
            Box(
                id="t_p0",
                x=51.8,
                y=4.0,
                w=14.6,
                h=11.4,
                kind="card",
                title="Posterior P^0",
                subtitle="π, Λ(sg(u))",
                fill=CARD_PRIOR_BG,
                stroke=CARD_PRIOR_BD,
                badge="snowflake",
            ),
            Box(
                id="t_rl",
                x=68.0,
                y=23.1,
                w=7.4,
                h=8.0,
                kind="card",
                title="R_l",
                fill=CARD_RL_BG,
                stroke=CARD_RL_BD,
                badge="snowflake",
            ),
            Box(
                id="t_rdec",
                x=78.6,
                y=5.2,
                w=14.0,
                h=30.0,
                kind="pill_group",
                title="Depth d",
                fill="#FFFFFF",
                stroke=CARD_DEPTH_BD,
                extra={"pills": ["d_1", "d_2", "d_3", "d_4", "d_5"]},
            ),
            Box(
                id="t_cond",
                x=97.6,
                y=5.6,
                w=16.0,
                h=12.0,
                kind="card",
                title="EEG Cond. z^b",
                subtitle="1024-D",
                fill=CARD_COND_BG,
                stroke=CARD_COND_BD,
                badge="snowflake",
            ),
            Box(
                id="t_noise",
                x=98.2,
                y=25.6,
                w=9.0,
                h=12.0,
                kind="noise_patch",
                title="Noise ε",
                image_rel="diagram_assets/latent_noise.png",
                fill="#FFFFFF",
                stroke="#64748B",
            ),
            Box(
                id="t_sdxl",
                x=110.6,
                y=21.6,
                w=12.2,
                h=16.2,
                kind="trapezoid_expand",
                title="SDXL-Turbo",
                subtitle="HIVE + IP",
                fill=CARD_HIVE_BG,
                stroke=CARD_HIVE_BD,
                badge="snowflake",
            ),
            Box(
                id="t_out",
                x=126.0,
                y=21.8,
                w=8.8,
                h=15.4,
                kind="image_stack",
                title="Recon. Î",
                image_rel="assets/100_tsg_eeg_g63_main.png",
                extra={"bg1": "assets/038_tsg_eeg_g63_main.png", "bg2": "assets/037_tsg_eeg_g63_main.png"},
            ),
        ]
    )

    c.connectors.extend(
        [
            Connector("ct1", [(13.8, 22.7), (16.6, 22.7)], "t_brain", "t_eeg"),
            Connector("ct2", [(32.2, 22.7), (35.2, 22.7)], "t_eeg", "t_enc"),
            Connector("ct3", [(49.0, 26.2), (53.0, 26.2)], "t_enc", "t_u", color="#1D4ED8"),
            Connector("ct4", [(58.9, 21.2), (58.9, 15.4)], "t_u", "t_p0", color="#1D4ED8"),
            Connector("ct5", [(64.8, 27.1), (68.0, 27.1)], "t_u", "t_rl", color="#1D4ED8"),
            Connector("ct_rl_d", [(75.4, 27.1), (78.6, 27.1)], "t_rl", "t_rdec"),
            Connector("ct6", [(66.4, 9.7), (78.6, 9.7)], "t_p0", "t_rdec", color="#6D28D9"),
            Connector("ct7", [(92.6, 11.6), (97.6, 11.6)], "t_rdec", "t_cond"),
            Connector("ct8", [(113.6, 11.6), (116.7, 11.6), (116.7, 22.6)], "t_cond", "t_sdxl", color="#334155"),
            Connector("ct9", [(107.2, 31.6), (110.6, 31.6)], "t_noise", "t_sdxl"),
            Connector("ct10", [(122.8, 29.7), (126.0, 29.7)], "t_sdxl", "t_out"),
        ]
    )

    c.verify()
    return c


# ---------------------------------------------------------------------------
# Canvas 3: Appendix D — Reconstruction Loss Ablation (111 x 84 mm, No Legend)
# ---------------------------------------------------------------------------

def build_recon_ablation_canvas() -> Canvas:
    c = Canvas(name="fig_recon_ablation", width_mm=111.0, height_mm=84.0)

    c.zones.extend(
        [
            Box(
                id="ab_panel",
                x=0.6,
                y=0.6,
                w=109.8,
                h=85.3,
                kind="panel",
                title="TSG-EEG Reconstruction Loss Ablation (NCE-Only)",
                fill=PANEL_BG,
                stroke=PANEL_BORDER,
            ),
            Box(
                id="ab_zone_sup",
                x=2.2,
                y=54.4,
                w=106.6,
                h=23.2,
                kind="zone",
                title="Supervision Teachers (5-Depth Branch Ablated)",
                fill=ZONE_GEN_BG,
                stroke=ZONE_GEN_BD,
                text_color="#8C5A2B",
            ),
            Box(
                id="ab_zone_fwd",
                x=2.2,
                y=2.2,
                w=106.6,
                h=40.6,
                kind="zone",
                title="Unchanged Image-Free EEG Forward Stream",
                fill=ZONE_EEG_BG,
                stroke=ZONE_EEG_BD,
                text_color="#276955",
            ),
        ]
    )

    dx = -109.2  # Exact 1-to-1 coordinate shift from Panel (b)!
    c.nodes.extend(
        [
            Box(
                id="ab_clip5",
                x=113.0 + dx,
                y=56.0,
                w=38.6,
                h=16.6,
                kind="ghost",
                title="CLIP 5-Depth Targets (y_{1..5})",
                subtitle="Ablated Depth Supervision",
                fill=GHOST_BG,
                stroke=GHOST_BD,
                text_color=TEXT_GHOST,
                dashed=True,
                badge="x",
            ),
            Box(
                id="ab_img",
                x=154.8 + dx,
                y=56.2,
                w=10.2,
                h=15.6,
                kind="image_stack",
                title="Train Image",
                image_rel="assets/100_ground_truth.jpg",
                extra={"bg1": "assets/037_ground_truth.jpg", "bg2": "assets/038_ground_truth.jpg"},
            ),
            Box(
                id="ab_hive",
                x=168.4 + dx,
                y=56.8,
                w=19.0,
                h=14.6,
                kind="card",
                title="HIVE Prior",
                subtitle="Frozen Fusion",
                fill=CARD_HIVE_BG,
                stroke=CARD_HIVE_BD,
                badge="snowflake",
            ),
            Box(
                id="ab_zi",
                x=191.0 + dx,
                y=57.2,
                w=25.2,
                h=13.8,
                kind="card",
                title="Image Cond. z^I",
                subtitle="1024-D Target",
                fill=CARD_ZI_BG,
                stroke=CARD_ZI_BD,
                badge="snowflake",
            ),
            Box(
                id="ab_loss_cell",
                x=147.6 + dx,
                y=45.4,
                w=24.0,
                h=5.8,
                kind="ghost",
                title="Cell NCE",
                fill=GHOST_BG,
                stroke=GHOST_BD,
                text_color=TEXT_GHOST,
                dashed=True,
                badge="x",
            ),
            Box(
                id="ab_loss_cnce",
                x=181.6 + dx,
                y=45.4,
                w=16.8,
                h=5.8,
                kind="loss",
                title="Cond. NCE",
                fill=LOSS_NCE_BG,
                stroke=LOSS_NCE_BD,
                badge="nce",
            ),
            Box(
                id="ab_loss_cmse",
                x=199.6 + dx,
                y=45.4,
                w=16.8,
                h=5.8,
                kind="ghost",
                title="Cond. MSE",
                fill=GHOST_BG,
                stroke=GHOST_BD,
                text_color=TEXT_GHOST,
                dashed=True,
                badge="x",
            ),
            Box(
                id="ab_eeg_trace",
                x=112.6 + dx,
                y=18.2,
                w=16.8,
                h=17.2,
                kind="eeg_windows",
                title="EEG Windows",
                image_rel="diagram_assets/eeg_5win_trace.png",
                fill="#FFFFFF",
                stroke=CARD_EEG_BD,
            ),
            Box(
                id="ab_eeg_enc",
                x=132.4 + dx,
                y=19.2,
                w=14.2,
                h=15.2,
                kind="trapezoid",
                title="EEG Enc.",
                subtitle="A_q, B_l -> u",
                fill=CARD_EEG_BG,
                stroke=CARD_EEG_BD,
                badge="flame",
            ),
            Box(
                id="ab_grid_u",
                x=149.8 + dx,
                y=20.8,
                w=12.0,
                h=12.0,
                kind="matrix",
                title="Predicted U",
                subtitle="5×5 Cells u",
                fill="#FFFFFF",
                stroke="#1D4ED8",
                extra={"palette": "blue"},
            ),
            Box(
                id="ab_post_p0",
                x=148.0 + dx,
                y=4.0,
                w=15.6,
                h=11.6,
                kind="card",
                title="Posterior P^0",
                subtitle="π, Λ(sg(u))",
                fill=CARD_PRIOR_BG,
                stroke=CARD_PRIOR_BD,
                badge="flame",
            ),
            Box(
                id="ab_rl",
                x=165.0 + dx,
                y=22.8,
                w=7.6,
                h=8.0,
                kind="card",
                title="R_l",
                fill=CARD_RL_BG,
                stroke=CARD_RL_BD,
                badge="flame",
            ),
            Box(
                id="ab_d5",
                x=175.8 + dx,
                y=4.6,
                w=11.8,
                h=29.8,
                kind="pill_group",
                title="Depth d",
                fill="#FFFFFF",
                stroke=CARD_DEPTH_BD,
                extra={"pills": ["d_1", "d_2", "d_3", "d_4", "d_5"]},
            ),
            Box(
                id="ab_cond",
                x=191.0 + dx,
                y=13.2,
                w=25.2,
                h=13.8,
                kind="card",
                title="EEG Cond. z^b",
                subtitle="1024-D Pred.",
                fill=CARD_COND_BG,
                stroke=CARD_COND_BD,
                badge="flame",
            ),
        ]
    )

    c.connectors.extend(
        [
            Connector("cab1", [(154.8 + dx, 64.1), (151.6 + dx, 64.1)], "ab_img", "ab_clip5", dashed=True, color="#CBD5E1"),
            Connector("cab2", [(165.0 + dx, 64.1), (168.4 + dx, 64.1)], "ab_img", "ab_hive", dashed=True, color="#B45309"),
            Connector("cab_hive_zi", [(187.4 + dx, 64.1), (191.0 + dx, 64.1)], "ab_hive", "ab_zi", dashed=True, color="#B45309"),
            Connector("cab3", [(129.4 + dx, 26.8), (132.4 + dx, 26.8)], "ab_eeg_trace", "ab_eeg_enc"),
            Connector("cab4", [(146.6 + dx, 26.8), (149.8 + dx, 26.8)], "ab_eeg_enc", "ab_grid_u", color="#1D4ED8"),
            Connector("cab_u_p0", [(155.8 + dx, 20.8), (155.8 + dx, 15.6)], "ab_grid_u", "ab_post_p0", color="#1D4ED8"),
            Connector("cab6", [(161.8 + dx, 26.8), (165.0 + dx, 26.8)], "ab_grid_u", "ab_rl", color="#1D4ED8"),
            Connector("cab_rl_d", [(172.6 + dx, 26.8), (175.8 + dx, 26.8)], "ab_rl", "ab_d5"),
            Connector("cab7", [(163.6 + dx, 9.8), (175.8 + dx, 9.8)], "ab_post_p0", "ab_d5", color="#6D28D9"),
            Connector("cab8", [(187.6 + dx, 20.1), (191.0 + dx, 20.1)], "ab_d5", "ab_cond"),
            Connector("cab9", [(149.8 + dx, 56.0), (149.8 + dx, 51.2)], "ab_clip5", "ab_loss_cell", dashed=True, color="#CBD5E1"),
            Connector(
                "cab10",
                [(168.8 + dx, 30.8), (168.8 + dx, 45.4)],
                "ab_rl",
                "ab_loss_cell",
                dashed=True,
                color="#CBD5E1",
            ),
            Connector("cab11", [(194.6 + dx, 57.2), (194.6 + dx, 51.2)], "ab_zi", "ab_loss_cnce", dashed=True, color="#B45309"),
            Connector("cab12", [(208.0 + dx, 57.2), (208.0 + dx, 51.2)], "ab_zi", "ab_loss_cmse", dashed=True, color="#CBD5E1"),
            Connector("cab13", [(194.6 + dx, 27.0), (194.6 + dx, 45.4)], "ab_cond", "ab_loss_cnce", color="#4F46E5"),
            Connector("cab14", [(208.0 + dx, 27.0), (208.0 + dx, 45.4)], "ab_cond", "b_loss_cmse" if False else "ab_loss_cmse", dashed=True, color="#CBD5E1"),
        ]
    )

    c.verify()
    return c


# ---------------------------------------------------------------------------
# Renderer 1: Publication TikZ (.tex)
# ---------------------------------------------------------------------------

def _hex(col: str) -> str:
    return col.lstrip("#").upper()


def _tex_math_text(s: str) -> str:
    mapping = {
        "Base Importance Posterior P^0": r"Base Importance Posterior $\mathbf{P}^0$",
        "Stimulus I": r"Stimulus $\mathbf{I}$",
        "Train Image": r"Train Image $\mathbf{I}$",
        "Recon. Î": r"Recon.\ $\widehat{\mathbf{I}}$",
        "ViT-H/14": r"ViT-H/14",
        "5-Depth Features": r"5-Depth Features",
        "V_l -> w_1 … w_5": r"$V_\ell \!\to\! \mathbf{w}_1 \dots \mathbf{w}_5$",
        "Visual Cortex": r"Visual Cortex",
        "V1 -> IT": r"$\mathrm{V1}\!\to\!\mathrm{IT}$",
        "EEG Windows": r"EEG Windows",
        "EEG Enc.": r"EEG Enc.",
        "A_q, L_l -> u": r"$A_q, L_\ell \!\to\! \mathbf{u}$",
        "A_q, B_l -> u": r"$A_q, B_\ell \!\to\! \mathbf{u}$",
        "Global Prior π": r"Global Prior $\boldsymbol{\pi}$",
        "Cell Bias b": r"$\operatorname{softmax}(\mathbf{b})$",
        "EEG Evidence Λ": r"EEG Evidence $\boldsymbol{\Lambda}$",
        "exp(r_l^T sg(u))": r"$\exp(\mathbf{r}_\ell^{\!\top}\operatorname{sg}(\mathbf{u}))$",
        "5×5 Grid C": r"$5{\times}5$ Grid $\mathbf{C}$",
        "u_{ql}^T w_l": r"$\mathbf{u}_{q\ell}^{\!\top}\mathbf{w}_\ell$",
        "⊙": r"$\odot$",
        "Score S": r"Score $S$",
        "Sym. InfoNCE": r"Sym.\ InfoNCE",
        "Gallery": r"Gallery",
        "LOSO Head (K_{src} > 1)": r"LOSO Head ($K_{\mathrm{src}}{>}1$)",
        "Cell z": r"Cell $\mathbf{z}$",
        "u, P^0": r"$\mathbf{u},\, \mathbf{P}^0$",
        "Cand. C": r"Cand.\ $\mathbf{C}$",
        "γ C": r"$\gamma\mathbf{C}$",
        "Gallery Cross-Attn": r"Gallery Cross-Attn",
        "Cell Enc. -> h": r"Cell Enc.\ $\!\to\! h$",
        "Unified Posterior P": r"Unified Posterior $\mathbf{P}$",
        "Within: P^0  |  LOSO: + ηh": r"Within: $\mathbf{P}^0$ \;|\; LOSO: $+\eta h$",
        "CLIP 5-Depth Targets (y_{1..5})": r"CLIP 5-Depth Targets ($\mathbf{y}_1 \dots \mathbf{y}_5$)",
        "Ablated Depth Supervision": r"Ablated Depth Supervision",
        "HIVE Prior": r"HIVE Prior",
        "Frozen Fusion": r"Frozen Fusion",
        "Image Cond. z^I": r"Image Cond.\ $\mathbf{z}^I$",
        "1024-D Target": r"$1024$-D Target",
        "EEG Cond. z^b": r"EEG Cond.\ $\mathbf{z}^b$",
        "1024-D Pred.": r"$1024$-D Pred.",
        "1024-D": r"$1024$-D",
        "Cell NCE": r"Cell NCE",
        "Cond. NCE": r"Cond.\ NCE",
        "Cond. MSE": r"Cond.\ MSE",
        "Predicted U": r"Predicted $\mathbf{U}$",
        "5×5 Cells u": r"$5{\times}5$ Cells $\mathbf{u}$",
        "Posterior P^0": r"Posterior $\mathbf{P}^0$",
        "π, Λ(sg(u))": r"$\boldsymbol{\pi},\, \boldsymbol{\Lambda}(\operatorname{sg}(\mathbf{u}))$",
        "R_l": r"$R_\ell$",
        "Depth d": r"Depth $\mathbf{d}$",
        "Test EEG": r"Test EEG",
        "Image-Free": r"Image-Free",
        "Noise ε": r"Noise $\boldsymbol{\epsilon}$",
        "SDXL-Turbo": r"SDXL-Turbo",
        "HIVE + IP": r"HIVE + IP",
    }
    if s in mapping:
        return mapping[s]
    return s.replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def render_tikz(canvas: Canvas) -> str:
    colors = set()
    for b in canvas.zones + canvas.nodes:
        colors.update([b.fill, b.stroke, b.text_color])
    for c in canvas.connectors:
        colors.add(c.color)
    colors.update(
        [
            "#1E293B", "#475569", "#64748B", "#94A3B8", "#CBD5E1", "#E2E8F0", "#F8FAFC", "#FFFFFF",
            "#EA580C", "#FED7AA", "#0284C7", "#E0F2FE", "#DC2626", "#FEE2E2", "#D97706", "#FEF3C7",
            "#4F46E5", "#EEF2FF", "#0D9488", "#10B981", "#6EE7B7", "#A7F3D0", "#D1FAE5", "#ECFEFF",
            "#EFF6FF", "#DBEAFE", "#93C5FD", "#60A5FA", "#2563EB", "#1D4ED8",
            CARD_PRIOR_BG, CARD_PRIOR_BD, CARD_LOSO_BG, CARD_LOSO_BD, CARD_DEPTH_BG, CARD_DEPTH_BD,
        ]
    )
    color_defs = "\n".join(f"\\definecolor{{c{_hex(col)}}}{{HTML}}{{{_hex(col)}}}" for col in sorted(colors))

    lines: List[str] = [
        r"\documentclass[border=0.5pt]{standalone}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{helvet}",
        r"\renewcommand{\familydefault}{\sfdefault}",
        r"\usepackage{amsmath,amssymb}",
        r"\usepackage{graphicx}",
        r"\usepackage{tikz}",
        r"\usetikzlibrary{arrows.meta,calc}",
        color_defs,
        r"""
\newcommand{\drawFlame}[2]{%
  \begin{scope}[shift={(#1,#2)}]
    \fill[cFED7AA, draw=cEA580C, line width=0.42pt] (0,0) circle (1.35);
    \fill[cEA580C] (0,-0.72) .. controls (0.64,-0.54) and (0.72,0.14) .. (0.12,0.80)
      .. controls (0.22,0.34) and (-0.09,0.28) .. (-0.04,0.55)
      .. controls (-0.62,0.14) and (-0.58,-0.54) .. (0,-0.72) -- cycle;
    \fill[cFEF3C7] (0.02,-0.54) .. controls (0.26,-0.40) and (0.26,-0.04) .. (0.04,0.26)
      .. controls (-0.18,-0.04) and (-0.20,-0.40) .. (0.02,-0.54) -- cycle;
  \end{scope}%
}
\newcommand{\drawSnowflake}[2]{%
  \begin{scope}[shift={(#1,#2)}]
    \fill[cE0F2FE, draw=c0284C7, line width=0.42pt] (0,0) circle (1.35);
    \foreach \ang in {0,60,120}{
      \draw[c0284C7, line width=0.48pt, line cap=round] (\ang:-0.84) -- (\ang:0.84);
    }
    \foreach \ang in {0,60,120,180,240,300}{
      \draw[c0284C7, line width=0.35pt, line cap=round] (\ang:0.46) -- +(\ang+35:0.28);
      \draw[c0284C7, line width=0.35pt, line cap=round] (\ang:0.46) -- +(\ang-35:0.28);
    }
  \end{scope}%
}
% Intertwined double-helix / sinusoidal wave icon for Contrastive InfoNCE (never looks like X/forbidden!)
\newcommand{\drawContrastiveHelix}[2]{%
  \begin{scope}[shift={(#1,#2)}]
    \fill[cFFFFFF, draw=c4F46E5, line width=0.48pt, rounded corners=0.65mm] (-1.85,-1.25) rectangle (1.85,1.25);
    \draw[c4F46E5, line width=0.62pt, line cap=round]
      (-1.40,-0.62) .. controls (-0.70,-0.62) and (-0.55,0.62) .. (0.00,0.62)
      .. controls (0.55,0.62) and (0.70,-0.62) .. (1.40,-0.62);
    \draw[c0D9488, line width=0.62pt, line cap=round]
      (-1.40,0.62) .. controls (-0.70,0.62) and (-0.55,-0.62) .. (0.00,-0.62)
      .. controls (0.55,-0.62) and (0.70,0.62) .. (1.40,0.62);
  \end{scope}%
}
\newcommand{\drawMSE}[2]{%
  \begin{scope}[shift={(#1,#2)}]
    \fill[cFFFFFF, draw=cD97706, line width=0.48pt, rounded corners=0.65mm] (-1.55,-1.25) rectangle (1.55,1.25);
    \node[font=\fontsize{4.5}{5.0}\selectfont\bfseries, text=cD97706] at (0,0) {$\ell_2$};
  \end{scope}%
}
\newcommand{\drawCrossX}[2]{%
  \begin{scope}[shift={(#1,#2)}]
    \fill[cDC2626, draw=cFFFFFF, line width=0.42pt] (0,0) circle (1.35);
    \draw[cFFFFFF, line width=0.58pt, line cap=round] (-0.56,-0.56) -- (0.56,0.56);
    \draw[cFFFFFF, line width=0.58pt, line cap=round] (-0.56,0.56) -- (0.56,-0.56);
  \end{scope}%
}
""",
        r"\begin{document}",
        # Refined compact arrowhead length=1.18mm, width=0.88mm so short connectors look sleek and sharp!
        r"\begin{tikzpicture}[x=1mm, y=1mm, >={Latex[length=1.18mm, width=0.88mm]}]",
        f"  \\fill[cFFFFFF] (0,0) rectangle ({canvas.width_mm:.2f},{canvas.height_mm:.2f});",
    ]

    for z in canvas.zones:
        fc, sc, tc = f"c{_hex(z.fill)}", f"c{_hex(z.stroke)}", f"c{_hex(z.text_color)}"
        if z.kind == "panel":
            lines.append(
                f"  \\filldraw[fill={fc}, draw={sc}, line width=0.65pt, rounded corners=2.0mm] "
                f"({z.x:.2f},{z.y:.2f}) rectangle ({z.x2:.2f},{z.y2:.2f});"
            )
            lines.append(
                f"  \\node[anchor=west, font=\\fontsize{{7.6}}{{8.8}}\\selectfont\\bfseries, text=c1E293B] "
                f"at ({z.x + 2.4:.2f},{z.y2 - 3.1:.2f}) {{{_tex_math_text(z.title)}}};"
            )
        elif z.kind == "zone":
            lines.append(
                f"  \\filldraw[fill={fc}, draw={sc}, line width=0.45pt, rounded corners=1.5mm] "
                f"({z.x:.2f},{z.y:.2f}) rectangle ({z.x2:.2f},{z.y2:.2f});"
            )
            lines.append(
                f"  \\node[anchor=north west, font=\\fontsize{{5.3}}{{5.9}}\\selectfont\\bfseries, text={tc}] "
                f"at ({z.x + 1.6:.2f},{z.y2 - 0.55:.2f}) {{{_tex_math_text(z.title)}}};"
            )

    for b in canvas.nodes:
        lines.extend(_render_node_tikz(b))

    for conn in canvas.connectors:
        col = f"c{_hex(conn.color)}"
        dash = ", densely dashed" if conn.dashed else ""
        pts_str = " -- ".join(f"({px:.2f},{py:.2f})" for px, py in conn.pts)
        lines.append(f"  \\draw[->, {col}, line width=0.66pt, rounded corners=0.8mm{dash}] {pts_str};")

    lines.extend([r"\end{tikzpicture}", r"\end{document}"])
    return "\n".join(lines) + "\n"


def _render_corner_badge(b: Box) -> Optional[str]:
    bx, by = b.x2 - 0.70, b.y2 - 0.70
    if b.badge == "flame":
        return f"  \\drawFlame{{{bx:.2f}}}{{{by:.2f}}}"
    if b.badge == "snowflake":
        return f"  \\drawSnowflake{{{bx:.2f}}}{{{by:.2f}}}"
    if b.badge == "x":
        return f"  \\drawCrossX{{{bx:.2f}}}{{{by:.2f}}}"
    return None


def _render_node_tikz(b: Box) -> List[str]:
    out: List[str] = []
    fc, sc, tc = f"c{_hex(b.fill)}", f"c{_hex(b.stroke)}", f"c{_hex(b.text_color)}"
    dash = ", densely dashed" if b.dashed else ""

    if b.kind == "loso_container":
        out.append(
            f"  \\filldraw[fill={fc}, draw={sc}, line width=0.60pt, rounded corners=1.5mm{dash}] "
            f"({b.x:.2f},{b.y:.2f}) rectangle ({b.x2:.2f},{b.y2:.2f});"
        )
        out.append(
            f"  \\node[anchor=north west, font=\\fontsize{{5.0}}{{5.5}}\\selectfont\\bfseries, text=c1E293B] "
            f"at ({b.x + 1.2:.2f},{b.y2 - 0.7:.2f}) {{{_tex_math_text(b.title)}}};"
        )
        cb = _render_corner_badge(b)
        if cb:
            out.append(cb)

    elif b.kind == "image_stack":
        bg1 = b.extra.get("bg1")
        bg2 = b.extra.get("bg2")
        s = min(b.w - 1.8, b.h - 5.0)
        cx, cy = b.cx, b.y + 4.2 + 0.5 * s
        if bg2:
            out.append(
                f"  \\node[inner sep=0.32mm, fill=cFFFFFF, draw=c94A3B8, line width=0.32pt, rounded corners=0.4mm] "
                f"at ({cx - 0.80:.2f},{cy + 0.80:.2f}) {{\\includegraphics[width={s:.2f}mm,height={s:.2f}mm]{{{bg2}}}}};"
            )
        if bg1:
            out.append(
                f"  \\node[inner sep=0.32mm, fill=cFFFFFF, draw=c94A3B8, line width=0.32pt, rounded corners=0.4mm] "
                f"at ({cx - 0.40:.2f},{cy + 0.40:.2f}) {{\\includegraphics[width={s:.2f}mm,height={s:.2f}mm]{{{bg1}}}}};"
            )
        out.append(
            f"  \\node[inner sep=0.38mm, fill=cFFFFFF, draw=cDC2626, line width=0.62pt, rounded corners=0.45mm] "
            f"at ({cx + 0.32:.2f},{cy - 0.32:.2f}) {{\\includegraphics[width={s:.2f}mm,height={s:.2f}mm]{{{b.image_rel}}}}};"
        )
        out.append(
            f"  \\node[font=\\fontsize{{5.1}}{{5.6}}\\selectfont\\bfseries, text=c1E293B] "
            f"at ({b.cx:.2f},{b.y + 1.45:.2f}) {{{_tex_math_text(b.title)}}};"
        )

    elif b.kind in ("trapezoid", "trapezoid_expand"):
        inset = 1.9
        if b.kind == "trapezoid":
            p_bl, p_tl = (b.x, b.y), (b.x, b.y2)
            p_tr, p_br = (b.x2, b.y2 - inset), (b.x2, b.y + inset)
            badge_pt = (b.x2 - 0.7, b.y2 - inset + 0.2)
        else:
            p_bl, p_tl = (b.x, b.y + inset), (b.x, b.y2 - inset)
            p_tr, p_br = (b.x2, b.y2), (b.x2, b.y)
            badge_pt = (b.x2 - 0.7, b.y2 - 0.5)
        out.append(
            f"  \\filldraw[fill={fc}, draw={sc}, line width=0.58pt, line join=round] "
            f"({p_bl[0]:.2f},{p_bl[1]:.2f}) -- ({p_tl[0]:.2f},{p_tl[1]:.2f}) -- "
            f"({p_tr[0]:.2f},{p_tr[1]:.2f}) -- ({p_br[0]:.2f},{p_br[1]:.2f}) -- cycle;"
        )
        out.append(
            f"  \\node[align=center, font=\\fontsize{{5.3}}{{5.8}}\\selectfont\\bfseries, text={tc}] "
            f"at ({b.cx:.2f},{b.cy + 1.6:.2f}) {{{_tex_math_text(b.title)}}};"
        )
        if b.subtitle:
            out.append(
                f"  \\node[align=center, font=\\fontsize{{4.7}}{{5.2}}\\selectfont, text=c475569] "
                f"at ({b.cx:.2f},{b.cy - 2.1:.2f}) {{{_tex_math_text(b.subtitle)}}};"
            )
        if b.badge == "flame":
            out.append(f"  \\drawFlame{{{badge_pt[0]:.2f}}}{{{badge_pt[1]:.2f}}}")
        elif b.badge == "snowflake":
            out.append(f"  \\drawSnowflake{{{badge_pt[0]:.2f}}}{{{badge_pt[1]:.2f}}}")

    elif b.kind == "feature_strip":
        out.append(
            f"  \\filldraw[fill={fc}, draw={sc}, line width=0.55pt, rounded corners=1.3mm] "
            f"({b.x:.2f},{b.y:.2f}) rectangle ({b.x2:.2f},{b.y2:.2f});"
        )
        out.append(
            f"  \\node[font=\\fontsize{{5.1}}{{5.6}}\\selectfont\\bfseries, text=c1E293B] "
            f"at ({b.cx:.2f},{b.y2 - 1.9:.2f}) {{{_tex_math_text(b.title)}}};"
        )
        feats = [
            ("B6", "diagram_assets/feat_b06.png"),
            ("B11", "diagram_assets/feat_b11.png"),
            ("B16", "diagram_assets/feat_b16.png"),
            ("B24", "diagram_assets/feat_b24.png"),
            ("B32", "diagram_assets/feat_b32.png"),
        ]
        tw = 3.65
        gap = 0.78
        start_x = b.cx - (5 * tw + 4 * gap) / 2.0
        ty = b.y + 5.4
        for idx, (lbl, fpath) in enumerate(feats):
            fx = start_x + idx * (tw + gap)
            out.append(
                f"  \\node[inner sep=0pt, anchor=south west] at ({fx:.2f},{ty:.2f}) "
                f"{{\\includegraphics[width={tw:.2f}mm,height={tw:.2f}mm]{{{fpath}}}}};"
            )
            out.append(
                f"  \\draw[c64748B, line width=0.3pt] ({fx:.2f},{ty:.2f}) rectangle ({fx + tw:.2f},{ty + tw:.2f});"
            )
            out.append(
                f"  \\node[font=\\fontsize{{4.5}}{{4.9}}\\selectfont\\bfseries, text=c1E293B] "
                f"at ({fx + 0.5 * tw:.2f},{ty + tw + 1.15:.2f}) {{{lbl}}};"
            )
        out.append(
            f"  \\filldraw[fill=cF0F6FD, draw=cBDD6F2, line width=0.35pt, rounded corners=0.8mm] "
            f"({b.x + 1.4:.2f},{b.y + 0.95:.2f}) rectangle ({b.x2 - 1.4:.2f},{b.y + 4.4:.2f});"
        )
        out.append(
            f"  \\node[font=\\fontsize{{4.8}}{{5.3}}\\selectfont\\bfseries, text=c1E293B] "
            f"at ({b.cx:.2f},{b.y + 2.68:.2f}) {{{_tex_math_text(b.subtitle)}}};"
        )

    elif b.kind == "feature_strip_wide":
        out.append(
            f"  \\filldraw[fill={fc}, draw={sc}, line width=0.55pt, rounded corners=1.3mm] "
            f"({b.x:.2f},{b.y:.2f}) rectangle ({b.x2:.2f},{b.y2:.2f});"
        )
        out.append(
            f"  \\node[font=\\fontsize{{5.2}}{{5.8}}\\selectfont\\bfseries, text=c1E293B] "
            f"at ({b.cx:.2f},{b.y2 - 2.1:.2f}) {{{_tex_math_text(b.title)}}};"
        )
        feats = [
            ("B6", "diagram_assets/feat_b06.png"),
            ("B11", "diagram_assets/feat_b11.png"),
            ("B16", "diagram_assets/feat_b16.png"),
            ("B24", "diagram_assets/feat_b24.png"),
            ("B32", "diagram_assets/feat_b32.png"),
        ]
        tw = 6.0
        gap = 1.35
        start_x = b.cx - (5 * tw + 4 * gap) / 2.0
        ty = b.y + 1.5
        for idx, (lbl, fpath) in enumerate(feats):
            fx = start_x + idx * (tw + gap)
            out.append(
                f"  \\node[inner sep=0pt, anchor=south west] at ({fx:.2f},{ty:.2f}) "
                f"{{\\includegraphics[width={tw:.2f}mm,height={tw:.2f}mm]{{{fpath}}}}};"
            )
            out.append(
                f"  \\draw[c64748B, line width=0.35pt] ({fx:.2f},{ty:.2f}) rectangle ({fx + tw:.2f},{ty + tw:.2f});"
            )
            out.append(
                f"  \\node[font=\\fontsize{{4.8}}{{5.2}}\\selectfont\\bfseries, text=c1E293B] "
                f"at ({fx + 0.5 * tw:.2f},{ty + tw + 1.35:.2f}) {{{lbl}}};"
            )
        cb = _render_corner_badge(b)
        if cb:
            out.append(cb)

    elif b.kind == "brain_icon":
        out.append(
            f"  \\filldraw[fill=cFFFFFF, draw={sc}, line width=0.5pt, rounded corners=1.3mm] "
            f"({b.x:.2f},{b.y:.2f}) rectangle ({b.x2:.2f},{b.y2:.2f});"
        )
        bx, by = b.cx, b.cy + 2.1
        out.append(
            f"  \\begin{{scope}}[shift={{({bx:.2f},{by:.2f})}}]\n"
            f"    \\filldraw[fill=cF0F9F5, draw=c2E856B, line width=0.62pt] "
            f"(-3.4,-1.1) .. controls (-3.9,1.2) and (-2.4,3.1) .. (0.2,3.1) "
            f".. controls (2.7,3.1) and (3.8,1.5) .. (3.5,-0.5) "
            f".. controls (3.3,-1.9) and (1.7,-2.3) .. (0.4,-1.8) "
            f".. controls (-0.4,-2.8) and (-2.8,-2.5) .. (-3.4,-1.1) -- cycle;\n"
            f"    \\draw[c2E856B, line width=0.4pt] (-1.5,1.5) .. controls (-0.4,2.0) and (0.9,1.6) .. (1.7,0.8);\n"
            f"    \\draw[c2E856B, line width=0.4pt] (-2.1,0.2) .. controls (-0.8,0.8) and (0.6,0.3) .. (2.0,-0.3);\n"
            f"    \\fill[c0284C7] (2.2,0.4) circle (0.52);\n"
            f"    \\fill[c0D9488] (0.2,-0.1) circle (0.52);\n"
            f"    \\fill[cEA580C] (-1.8,-0.6) circle (0.52);\n"
            f"    \\draw[->, c1E293B, line width=0.42pt] (1.7,0.3) .. controls (0.6,-0.1) .. (-1.2,-0.52);\n"
            f"  \\end{{scope}}"
        )
        out.append(
            f"  \\node[font=\\fontsize{{4.9}}{{5.4}}\\selectfont\\bfseries, text=c1E293B] "
            f"at ({b.cx:.2f},{b.y + 3.2:.2f}) {{{_tex_math_text(b.title)}}};"
        )
        out.append(
            f"  \\node[font=\\fontsize{{4.5}}{{5.0}}\\selectfont, text=c475569] "
            f"at ({b.cx:.2f},{b.y + 1.3:.2f}) {{{_tex_math_text(b.subtitle)}}};"
        )

    elif b.kind == "eeg_windows":
        out.append(
            f"  \\filldraw[fill=cFFFFFF, draw={sc}, line width=0.55pt, rounded corners=1.3mm] "
            f"({b.x:.2f},{b.y:.2f}) rectangle ({b.x2:.2f},{b.y2:.2f});"
        )
        out.append(
            f"  \\node[font=\\fontsize{{5.1}}{{5.6}}\\selectfont\\bfseries, text=c1E293B] "
            f"at ({b.cx:.2f},{b.y2 - 1.9:.2f}) {{{_tex_math_text(b.title)}}};"
        )
        iw = b.w - 1.8
        ih = b.h - 6.6
        ix = b.x + 0.9
        iy = b.y + 3.0
        out.append(
            f"  \\node[inner sep=0pt, anchor=south west] at ({ix:.2f},{iy:.2f}) "
            f"{{\\includegraphics[width={iw:.2f}mm,height={ih:.2f}mm]{{{b.image_rel}}}}};"
        )
        out.append(
            f"  \\draw[c94A3B8, line width=0.35pt] ({ix:.2f},{iy:.2f}) rectangle ({ix + iw:.2f},{iy + ih:.2f});"
        )
        ww = iw / 5.0
        for q in range(5):
            wx = ix + (q + 0.5) * ww
            lbl = f"$W_{{{q+1}}}$" if b.w >= 19.0 else f"${q+1}$"
            out.append(
                f"  \\node[font=\\fontsize{{4.4}}{{4.9}}\\selectfont\\bfseries, text=c1E293B] "
                f"at ({wx:.2f},{b.y + 1.45:.2f}) {{{lbl}}};"
            )

    elif b.kind == "matrix":
        out.append(
            f"  \\node[font=\\fontsize{{5.2}}{{5.8}}\\selectfont\\bfseries, text=c1E293B] "
            f"at ({b.cx:.2f},{b.y2 + 3.8:.2f}) {{{_tex_math_text(b.title)}}};"
        )
        out.append(
            f"  \\node[font=\\fontsize{{4.7}}{{5.2}}\\selectfont, text=c475569] "
            f"at ({b.cx:.2f},{b.y2 + 1.4:.2f}) {{{_tex_math_text(b.subtitle)}}};"
        )
        weights = [
            [4, 3, 2, 1, 0],
            [3, 4, 4, 2, 1],
            [1, 2, 4, 4, 3],
            [0, 1, 2, 3, 2],
            [0, 0, 1, 2, 2],
        ]
        if b.extra.get("palette") == "blue":
            shades = ["cEFF6FF", "cDBEAFE", "c93C5FD", "c60A5FA", "c2563EB"]
        else:
            shades = ["cECFEFF", "cD1FAE5", "cA7F3D0", "c6EE7B7", "c10B981"]
        cw, ch = b.w / 5.0, b.h / 5.0
        for r in range(5):
            for col_i in range(5):
                cx0 = b.x + col_i * cw
                cy0 = b.y2 - (r + 1) * ch
                sh = shades[weights[r][col_i]]
                out.append(
                    f"  \\filldraw[fill={sh}, draw=cFFFFFF, line width=0.45pt] "
                    f"({cx0:.2f},{cy0:.2f}) rectangle ({cx0 + cw:.2f},{cy0 + ch:.2f});"
                )
        out.append(
            f"  \\draw[{sc}, line width=0.65pt, rounded corners=0.5mm] "
            f"({b.x:.2f},{b.y:.2f}) rectangle ({b.x2:.2f},{b.y2:.2f});"
        )

    elif b.kind == "score_pill":
        out.append(
            f"  \\filldraw[fill=cFFFFFF, draw={sc}, line width=0.58pt, rounded corners=1.5mm] "
            f"({b.x:.2f},{b.y:.2f}) rectangle ({b.x2:.2f},{b.y2:.2f});"
        )
        out.append(
            f"  \\node[font=\\fontsize{{6.6}}{{7.0}}\\selectfont\\bfseries, text=c1E293B] "
            f"at ({b.cx:.2f},{b.cy + 1.4:.2f}) {{{_tex_math_text(b.title)}}};"
        )
        out.append(
            f"  \\node[font=\\fontsize{{4.6}}{{5.0}}\\selectfont\\bfseries, text=c475569] "
            f"at ({b.cx:.2f},{b.cy - 1.8:.2f}) {{{_tex_math_text(b.subtitle)}}};"
        )

    elif b.kind == "gallery_2x2":
        out.append(
            f"  \\filldraw[fill=cFFFFFF, draw={sc}, line width=0.5pt, rounded corners=1.0mm] "
            f"({b.x:.2f},{b.y + 2.8:.2f}) rectangle ({b.x2:.2f},{b.y2:.2f});"
        )
        imgs = [
            ("assets/024_ground_truth.jpg", False),
            ("assets/038_ground_truth.jpg", False),
            ("assets/037_ground_truth.jpg", False),
            ("assets/100_ground_truth.jpg", True),
        ]
        ts = 4.2
        gx0 = b.cx - ts - 0.40
        gy0 = b.y + 3.7
        coords = [(gx0, gy0 + ts + 0.65), (gx0 + ts + 0.80, gy0 + ts + 0.65), (gx0, gy0), (gx0 + ts + 0.80, gy0)]
        for (px, py), (ipath, matched) in zip(coords, imgs):
            out.append(
                f"  \\node[inner sep=0pt, anchor=south west] at ({px:.2f},{py:.2f}) "
                f"{{\\includegraphics[width={ts:.2f}mm,height={ts:.2f}mm]{{{ipath}}}}};"
            )
            bd_col = "cDC2626" if matched else "c94A3B8"
            lw = "0.75pt" if matched else "0.3pt"
            out.append(f"  \\draw[{bd_col}, line width={lw}] ({px:.2f},{py:.2f}) rectangle ({px + ts:.2f},{py + ts:.2f});")
        out.append(
            f"  \\node[font=\\fontsize{{4.9}}{{5.4}}\\selectfont\\bfseries, text=c1E293B] "
            f"at ({b.cx:.2f},{b.y + 1.25:.2f}) {{{_tex_math_text(b.title)}}};"
        )

    elif b.kind == "pill_group":
        out.append(
            f"  \\filldraw[fill=cFFFFFF, draw={sc}, line width=0.55pt, rounded corners=1.3mm] "
            f"({b.x:.2f},{b.y:.2f}) rectangle ({b.x2:.2f},{b.y2:.2f});"
        )
        out.append(
            f"  \\node[font=\\fontsize{{5.0}}{{5.5}}\\selectfont\\bfseries, text=c1E293B] "
            f"at ({b.cx:.2f},{b.y2 - 2.1:.2f}) {{{_tex_math_text(b.title)}}};"
        )
        pills = b.extra.get("pills", ["d_1", "d_2", "d_3", "d_4", "d_5"])
        pw = b.w - 2.2
        ph = 3.7
        gap = 0.95
        top_y = b.y2 - 4.4
        pfill = f"c{_hex(CARD_DEPTH_BG)}"
        pbd = f"c{_hex(CARD_DEPTH_BD)}"
        for idx, pl in enumerate(pills):
            py2 = top_y - idx * (ph + gap)
            py1 = py2 - ph
            out.append(
                f"  \\filldraw[fill={pfill}, draw={pbd}, line width=0.45pt, rounded corners=1.1mm] "
                f"({b.x + 1.1:.2f},{py1:.2f}) rectangle ({b.x + 1.1 + pw:.2f},{py2:.2f});"
            )
            out.append(
                f"  \\node[font=\\fontsize{{5.2}}{{5.6}}\\selectfont\\bfseries, text=c1E293B] "
                f"at ({b.cx:.2f},{0.5 * (py1 + py2):.2f}) {{$\\mathbf{{{pl}}}$}};"
            )

    elif b.kind == "noise_patch":
        s = min(b.w - 1.2, b.h - 4.0)
        out.append(
            f"  \\node[inner sep=0.35mm, fill=cFFFFFF, draw={sc}, line width=0.45pt, rounded corners=0.5mm] "
            f"at ({b.cx:.2f},{b.y + 3.4 + 0.5 * s:.2f}) {{\\includegraphics[width={s:.2f}mm,height={s:.2f}mm]{{{b.image_rel}}}}};"
        )
        out.append(
            f"  \\node[font=\\fontsize{{4.9}}{{5.4}}\\selectfont\\bfseries, text=c1E293B] "
            f"at ({b.cx:.2f},{b.y + 1.3:.2f}) {{{_tex_math_text(b.title)}}};"
        )

    elif b.kind == "loss":
        out.append(
            f"  \\filldraw[fill={fc}, draw={sc}, line width=0.55pt, rounded corners=1.5mm] "
            f"({b.x:.2f},{b.y:.2f}) rectangle ({b.x2:.2f},{b.y2:.2f});"
        )
        if b.badge == "nce":
            out.append(f"  \\drawContrastiveHelix{{{b.x + 2.7:.2f}}}{{{b.cy:.2f}}}")
            shift = 2.0
        elif b.badge == "mse":
            out.append(f"  \\drawMSE{{{b.x + 2.4:.2f}}}{{{b.cy:.2f}}}")
            shift = 1.8
        else:
            shift = 0.0
        out.append(
            f"  \\node[font=\\fontsize{{5.0}}{{5.5}}\\selectfont\\bfseries, text=c1E293B] "
            f"at ({b.cx + shift:.2f},{b.cy:.2f}) {{{_tex_math_text(b.title)}}};"
        )

    elif b.kind in ("card", "ghost"):
        lw = "0.5pt" if b.kind == "ghost" else "0.56pt"
        out.append(
            f"  \\filldraw[fill={fc}, draw={sc}, line width={lw}, rounded corners=1.3mm{dash}] "
            f"({b.x:.2f},{b.y:.2f}) rectangle ({b.x2:.2f},{b.y2:.2f});"
        )
        if b.subtitle:
            out.append(
                f"  \\node[align=center, font=\\fontsize{{5.1}}{{5.6}}\\selectfont\\bfseries, text={tc}] "
                f"at ({b.cx:.2f},{b.cy + 1.8:.2f}) {{{_tex_math_text(b.title)}}};"
            )
            out.append(
                f"  \\node[align=center, font=\\fontsize{{4.6}}{{5.1}}\\selectfont, text={tc if b.kind=='ghost' else 'c475569'}] "
                f"at ({b.cx:.2f},{b.cy - 1.9:.2f}) {{{_tex_math_text(b.subtitle)}}};"
            )
        else:
            out.append(
                f"  \\node[align=center, font=\\fontsize{{5.2}}{{5.7}}\\selectfont\\bfseries, text={tc}] "
                f"at ({b.cx:.2f},{b.cy:.2f}) {{{_tex_math_text(b.title)}}};"
            )
        cb = _render_corner_badge(b)
        if cb:
            out.append(cb)

    return out


# ---------------------------------------------------------------------------
# Renderer 2: Editable draw.io (.drawio)
# ---------------------------------------------------------------------------

def _b64_data_uri(rel_path: str) -> str:
    p = FIG_DIR / rel_path
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime},{base64.b64encode(p.read_bytes()).decode('ascii')}"


def render_drawio(canvas: Canvas) -> str:
    scale = 6.0
    W = int(round(canvas.width_mm * scale))
    H = int(round(canvas.height_mm * scale))

    def y_top(y_mm: float, h_mm: float = 0.0) -> float:
        return (canvas.height_mm - (y_mm + h_mm)) * scale

    cells: List[str] = ['<mxCell id="0"/>', '<mxCell id="1" parent="0"/>']
    cid = 10

    for z in canvas.zones:
        cid += 1
        zx, zy, zw, zh = z.x * scale, y_top(z.y, z.h), z.w * scale, z.h * scale
        label = html.escape(z.title) if z.title else ""
        align = "align=left;verticalAlign=top;spacingLeft=8;spacingTop=4;fontStyle=1;fontSize=11;"
        style = (
            f"rounded=1;whiteSpace=wrap;html=1;arcSize=6;fillColor={z.fill};strokeColor={z.stroke};"
            f"fontColor={z.text_color};{align}"
        )
        cells.append(
            f'<mxCell id="{cid}" value="{label}" style="{style}" vertex="1" parent="1">'
            f'<mxGeometry x="{zx:.1f}" y="{zy:.1f}" width="{zw:.1f}" height="{zh:.1f}" as="geometry"/></mxCell>'
        )

    for b in canvas.nodes:
        cid += 1
        bx, by, bw, bh = b.x * scale, y_top(b.y, b.h), b.w * scale, b.h * scale
        badge_prefix = {"flame": "🔥 ", "snowflake": "❄️ ", "nce": "∿ ", "mse": "ℓ2 ", "x": "✖ "}.get(b.badge or "", "")
        lbl = html.escape(badge_prefix + b.title + (f"\n{b.subtitle}" if b.subtitle else "")).replace("\n", "&lt;br&gt;")
        dash = "dashed=1;dashPattern=4 4;" if b.dashed else ""
        shape = "shape=trapezoid;perimeter=trapezoidPerimeter;direction=south;" if "trapezoid" in b.kind else "rounded=1;"
        valign = "verticalAlign=top;spacingTop=4;" if b.kind == "loso_container" else ""
        fill_col = "#DBEAFE" if (b.kind == "matrix" and b.extra.get("palette") == "blue") else (
            "#D1FAE5" if b.kind == "matrix" else b.fill
        )
        if b.image_rel:
            uri = _b64_data_uri(b.image_rel)
            style = (
                f"shape=image;verticalLabelPosition=bottom;verticalAlign=top;imageAspect=0;aspect=fixed;"
                f"image={uri};fontColor={b.text_color};fontStyle=1;fontSize=10;"
            )
            lbl = html.escape(b.title)
        else:
            style = (
                f"{shape}whiteSpace=wrap;html=1;fillColor={fill_col};strokeColor={b.stroke};"
                f"fontColor={b.text_color};fontStyle=1;fontSize=10;{valign}{dash}"
            )
        cells.append(
            f'<mxCell id="{cid}" value="{lbl}" style="{style}" vertex="1" parent="1">'
            f'<mxGeometry x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" as="geometry"/></mxCell>'
        )

    for conn in canvas.connectors:
        cid += 1
        dash = "dashed=1;dashPattern=5 4;" if conn.dashed else ""
        style = f"endArrow=block;endFill=1;endSize=4;html=1;strokeWidth=1.5;strokeColor={conn.color};rounded=1;{dash}"
        p_start, p_end = conn.pts[0], conn.pts[-1]
        mid_pts = "".join(f'<mxPoint x="{px * scale:.1f}" y="{y_top(py):.1f}"/>' for px, py in conn.pts[1:-1])
        arr_block = f'<Array as="points">{mid_pts}</Array>' if mid_pts else ""
        cells.append(
            f'<mxCell id="{cid}" value="" style="{style}" edge="1" parent="1">'
            f'<mxGeometry relative="1" as="geometry">'
            f'<mxPoint x="{p_start[0] * scale:.1f}" y="{y_top(p_start[1]):.1f}" as="sourcePoint"/>'
            f'<mxPoint x="{p_end[0] * scale:.1f}" y="{y_top(p_end[1]):.1f}" as="targetPoint"/>'
            f"{arr_block}</mxGeometry></mxCell>"
        )

    cells_xml = "\n      ".join(cells)
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<mxfile host="app.diagrams.net" type="device">
  <diagram id="{canvas.name}" name="{canvas.name}">
    <mxGraphModel dx="{W}" dy="{H}" grid="1" gridSize="6" guides="1" tooltips="1" connect="1" arrows="1" fold="1" page="1" pageScale="1" pageWidth="{W}" pageHeight="{H}" background="#FFFFFF">
      <root>
      {cells_xml}
      </root>
    </mxGraphModel>
  </diagram>
</mxfile>
"""


# ---------------------------------------------------------------------------
# Renderer 3: Native Editable PowerPoint (.pptx)
# ---------------------------------------------------------------------------

def export_pptx(canvases: List[Canvas], out_path: Path) -> None:
    EMU_PER_MM = 36000
    SLIDE_W = int(254 * EMU_PER_MM)
    SLIDE_H = int(142.875 * EMU_PER_MM)
    media_files = {}

    def register_media(rel_path: str) -> str:
        if rel_path not in media_files:
            ext = Path(rel_path).suffix.lower()
            media_files[rel_path] = f"image{len(media_files) + 1}{ext}"
        return media_files[rel_path]

    slide_xmls, slide_rels = [], []

    for canvas in canvases:
        scale = min((254.0 - 14.0) / canvas.width_mm, (142.875 - 12.0) / canvas.height_mm)
        ox_mm = 0.5 * (254.0 - canvas.width_mm * scale)
        oy_mm = 0.5 * (142.875 - canvas.height_mm * scale)

        def to_emu_xywh(x_mm: float, y_mm: float, w_mm: float, h_mm: float):
            px = int((ox_mm + x_mm * scale) * EMU_PER_MM)
            py = int((oy_mm + (canvas.height_mm - (y_mm + h_mm)) * scale) * EMU_PER_MM)
            pw = max(1, int(w_mm * scale * EMU_PER_MM))
            ph = max(1, int(h_mm * scale * EMU_PER_MM))
            return px, py, pw, ph

        shapes_xml, rels_this_slide = [], []
        sh_id = 2

        for b in canvas.zones + canvas.nodes:
            sh_id += 1
            x, y, w, h = to_emu_xywh(b.x, b.y, b.w, b.h)
            if b.image_rel:
                mname = register_media(b.image_rel)
                rid = f"rIdImg{len(rels_this_slide) + 1}"
                rels_this_slide.append((rid, f"../media/{mname}"))
                shapes_xml.append(f"""
                <p:pic>
                  <p:nvPicPr><p:cNvPr id="{sh_id}" name="{html.escape(b.id)}"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>
                  <p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>
                  <p:spPr>
                    <a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm>
                    <a:prstGeom prst="rect"><a:avLst/></a:prstGeom>
                    <a:ln w="9525"><a:solidFill><a:srgbClr val="{_hex(b.stroke)}"/></a:solidFill></a:ln>
                  </p:spPr>
                </p:pic>""")
            else:
                geom = "trapezoid" if "trapezoid" in b.kind else "roundRect"
                dash_xml = '<a:prstDash val="dash"/>' if b.dashed else ""
                fill_col = "#DBEAFE" if (b.kind == "matrix" and b.extra.get("palette") == "blue") else (
                    "#D1FAE5" if b.kind == "matrix" else b.fill
                )
                txt = b.title + (f" — {b.subtitle}" if b.subtitle else "")
                align = "l" if b.kind in ("panel", "zone", "loso_container") else "ctr"
                anchor = "t" if b.kind in ("panel", "zone", "loso_container") else "ctr"
                fsize = 950 if b.kind == "panel" else (720 if b.kind in ("zone", "loso_container") else 780)
                shapes_xml.append(f"""
                <p:sp>
                  <p:nvSpPr><p:cNvPr id="{sh_id}" name="{html.escape(b.id)}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>
                  <p:spPr>
                    <a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{w}" cy="{h}"/></a:xfrm>
                    <a:prstGeom prst="{geom}"><a:avLst/></a:prstGeom>
                    <a:solidFill><a:srgbClr val="{_hex(fill_col)}"/></a:solidFill>
                    <a:ln w="12700"><a:solidFill><a:srgbClr val="{_hex(b.stroke)}"/></a:solidFill>{dash_xml}</a:ln>
                  </p:spPr>
                  <p:txBody>
                    <a:bodyPr anchor="{anchor}" lIns="45720" rIns="45720" tIns="22860" bIns="22860"/>
                    <a:lstStyle/>
                    <a:p><a:pPr algn="{align}"/><a:r>
                      <a:rPr lang="en-US" sz="{fsize}" b="1"><a:solidFill><a:srgbClr val="{_hex(b.text_color)}"/></a:solidFill></a:rPr>
                      <a:t>{html.escape(txt)}</a:t>
                    </a:r></a:p>
                  </p:txBody>
                </p:sp>""")

        for conn in canvas.connectors:
            for seg_i in range(len(conn.pts) - 1):
                sh_id += 1
                p1, p2 = conn.pts[seg_i], conn.pts[seg_i + 1]
                x1 = int((ox_mm + p1[0] * scale) * EMU_PER_MM)
                y1 = int((oy_mm + (canvas.height_mm - p1[1]) * scale) * EMU_PER_MM)
                x2 = int((ox_mm + p2[0] * scale) * EMU_PER_MM)
                y2 = int((oy_mm + (canvas.height_mm - p2[1]) * scale) * EMU_PER_MM)
                left, top = min(x1, x2), min(y1, y2)
                cx, cy = abs(x2 - x1), abs(y2 - y1)
                flip_h = ' flipH="1"' if x2 < x1 else ""
                flip_v = ' flipV="1"' if y2 < y1 else ""
                dash_xml = '<a:prstDash val="dash"/>' if conn.dashed else ""
                head_end = '<a:tailEnd type="triangle" w="sm" len="sm"/>' if seg_i == len(conn.pts) - 2 else ""
                shapes_xml.append(f"""
                <p:cxnSp>
                  <p:nvCxnSpPr><p:cNvPr id="{sh_id}" name="{html.escape(conn.id)}_{seg_i}"/><p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr>
                  <p:spPr>
                    <a:xfrm{flip_h}{flip_v}><a:off x="{left}" y="{top}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>
                    <a:prstGeom prst="line"><a:avLst/></a:prstGeom>
                    <a:ln w="15875"><a:solidFill><a:srgbClr val="{_hex(conn.color)}"/></a:solidFill>{dash_xml}{head_end}</a:ln>
                  </p:spPr>
                </p:cxnSp>""")

        slide_xmls.append(f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
       xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
       xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld><p:spTree>
    <p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
    <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>
    {"".join(shapes_xml)}
  </p:spTree></p:cSld>
</p:sld>""")

        rel_items = [
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>'
        ] + [
            f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{target}"/>'
            for rid, target in rels_this_slide
        ]
        slide_rels.append(
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(rel_items)
            + "</Relationships>"
        )

    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as zf:
        slide_overrides = "".join(
            f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
            for i in range(1, len(slide_xmls) + 1)
        )
        zf.writestr(
            "[Content_Types].xml",
            f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Default Extension="png" ContentType="image/png"/>
  <Default Extension="jpg" ContentType="image/jpeg"/>
  <Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>
  <Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>
  <Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>
  {slide_overrides}
</Types>""",
        )
        zf.writestr(
            "_rels/.rels",
            """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="ppt/presentation.xml"/>
</Relationships>""",
        )
        sld_ids = "".join(f'<p:sldId id="{255 + i}" r:id="rId{i + 1}"/>' for i in range(1, len(slide_xmls) + 1))
        zf.writestr(
            "ppt/presentation.xml",
            f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
                xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
                xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>
  <p:sldIdLst>{sld_ids}</p:sldIdLst>
  <p:sldSz cx="{SLIDE_W}" cy="{SLIDE_H}"/>
  <p:notesSz cx="{SLIDE_H}" cy="{SLIDE_W}"/>
</p:presentation>""",
        )
        pres_rels = [
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>'
        ] + [
            f'<Relationship Id="rId{i + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i}.xml"/>'
            for i in range(1, len(slide_xmls) + 1)
        ]
        zf.writestr(
            "ppt/_rels/presentation.xml.rels",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(pres_rels)
            + "</Relationships>",
        )
        zf.writestr(
            "ppt/slideMasters/slideMaster1.xml",
            """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
             xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
             xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">
  <p:cSld><p:bg><p:bgPr><a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>
    <p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
    <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree>
  </p:cSld>
  <p:clrMap bg1="lt1" tx1="dk1" bg2="lt2" tx2="dk2" accent1="accent1" accent2="accent2" accent3="accent3" accent4="accent4" accent5="accent5" accent6="accent6" hlink="hlink" folHlink="folHlink"/>
  <p:sldLayoutIdLst><p:sldLayoutId id="2147483649" r:id="rId1"/></p:sldLayoutIdLst>
</p:sldMaster>""",
        )
        zf.writestr(
            "ppt/slideMasters/_rels/slideMaster1.xml.rels",
            """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="../slideLayouts/slideLayout1.xml"/>
</Relationships>""",
        )
        zf.writestr(
            "ppt/slideLayouts/slideLayout1.xml",
            """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main"
             xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"
             xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank">
  <p:cSld name="Blank"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>
  <p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld>
</p:sldLayout>""",
        )
        zf.writestr(
            "ppt/slideLayouts/_rels/slideLayout1.xml.rels",
            """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="../slideMasters/slideMaster1.xml"/>
</Relationships>""",
        )
        for i, (sxml, srel) in enumerate(zip(slide_xmls, slide_rels), start=1):
            zf.writestr(f"ppt/slides/slide{i}.xml", sxml)
            zf.writestr(f"ppt/slides/_rels/slide{i}.xml.rels", srel)
        for rel_path, mname in media_files.items():
            zf.writestr(f"ppt/media/{mname}", (FIG_DIR / rel_path).read_bytes())


def main() -> None:
    c_main = build_main_canvas()
    c_test = build_recon_testing_canvas()
    c_abl = build_recon_ablation_canvas()

    (FIG_DIR / "fig_architecture_main.tex").write_text(render_tikz(c_main), encoding="utf-8")
    (FIG_DIR / "fig_recon_testing.tex").write_text(render_tikz(c_test), encoding="utf-8")
    (FIG_DIR / "fig_recon_ablation.tex").write_text(render_tikz(c_abl), encoding="utf-8")

    (FIG_DIR / "architecture_main.drawio").write_text(render_drawio(c_main), encoding="utf-8")
    (FIG_DIR / "recon_testing.drawio").write_text(render_drawio(c_test), encoding="utf-8")
    (FIG_DIR / "recon_ablation.drawio").write_text(render_drawio(c_abl), encoding="utf-8")

    export_pptx([c_main, c_test, c_abl], FIG_DIR / "model_architectures.pptx")
    print("Successfully exported V3 .tex, .drawio, and model_architectures.pptx!")


if __name__ == "__main__":
    main()
