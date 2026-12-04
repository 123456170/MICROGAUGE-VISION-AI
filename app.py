"""
MICROGAUGE VISION AI — Microscopic Precision Measurement Platform (single-file build)
=====================================================================================
Quick start (Windows / VS Code / CPU only, fully offline, no API keys):
    pip install -r requirements.txt
    streamlit run app.py

On first launch the app AUTOMATICALLY loads a synthetic specimen lot, starts a live
microscope-stage simulation, runs the full 7-stage pipeline and keeps measuring:
    Microscope input -> Image calibration -> Preprocessing -> Feature segmentation
    -> Geometric measurement -> Tolerance evaluation -> Reporting dashboard

Techniques: OpenCV classical CV, subpixel contour localization (parabolic gradient
peak fit), algebraic + trimmed least-squares circle fitting, flat-field illumination
modeling, uncertainty propagation (k=2), hash-chained audit log.

Hard safety rules enforced in code:
    RULE 1  No metric (µm) values without valid calibration -> pixel units + refusal.
    RULE 2  Demo mode runs without hardware; all demo data is synthetic and labeled.
A learned U-Net engine slot exists; when weights are absent the system falls back to
the classical engine automatically and says so in the UI (Level-3 degradation).

Build 1.4.3 — integrated fixes:
    * all cv2 text/shape drawing performed on uint8 frames (putText requires 8-bit)
    * bolt-hole overlay loop crash resolved
    * internal per-bolt fits excluded from tolerance rows (verdict correctness)
    * graceful MicroGaugeError banners instead of tracebacks
    * batch analytics safe when calibration is disabled (Rule 1)
    * uploaded specimens re-analyzed with current sidebar parameters
    * upload clear uses epoch remount (no widget-state exception)
    * hardened PNG encoding and integer drawing coordinates
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import random
import re
import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

try:
    import cv2
except Exception:  # pragma: no cover
    st.set_page_config(page_title="MicroGauge Vision AI")
    st.error("OpenCV is missing. Run:  pip install -r requirements.txt")
    st.stop()

try:
    import plotly.graph_objects as go
except Exception:  # pragma: no cover
    st.set_page_config(page_title="MicroGauge Vision AI")
    st.error("Plotly is missing. Run:  pip install -r requirements.txt")
    st.stop()

# ----------------------------------------------------------------------------- config
VERSION = "1.4.3"
CONFIG: dict[str, Any] = {
    "latency_budget_ms": 2000,
    "upload_max_mb": 8,
    "upload_max_px": 4096,
    "review_edge_width_px": 3.2,
    "review_conf": 0.60,
    "illum_review": 0.45,
    "accept_mae_um": 5.0,
    "accept_accuracy": 0.85,
    "accept_fpr": 0.05,
    "canvas_demo": 640,
    "canvas_batch": 448,
    "upp_demo": 0.80,
    "upp_batch": 1.15,
    "bar_true_um": 200.0,
    "bolt_nom_um": 40.0,
    "seed_bootstrap": 42,
}
C = {
    "bg": "#050b14", "bg2": "#081120", "surface": "#0b1626", "line": "#12283d",
    "ink": "#e8f2fa", "mut": "#8fa3b8", "cyan": "#22d3ee", "teal": "#0e7490",
    "green": "#34d399", "amber": "#fbbf24", "red": "#fb7185", "violet": "#a78bfa",
    "magenta": "#f472b6", "grid": "rgba(34,211,238,0.10)",
}
STATUS_COLOR = {"PASS": C["green"], "REVIEW": C["amber"], "FAIL": C["red"],
                "UNVERIFIED": C["amber"], "ok": C["green"],
                "needs_review": C["amber"], "failed": C["red"]}

SCENARIOS: dict[str, dict[str, Any]] = {
    "Nominal · in-tolerance lot": dict(code="NOM", expect="PASS · all stages ok"),
    "Defect · bore oversized +18 µm": dict(code="BORE", hole_delta=18.0, expect="FAIL · bore Ø out of tolerance"),
    "Defect · out-of-round 16 µm TIR": dict(code="ROUND", ecc=0.045, expect="FAIL · roundness TIR"),
    "Defect · OD undersize −16 µm": dict(code="ODSM", od_delta=-16.0, expect="FAIL · outer Ø out of tolerance"),
    "Defect · edge burr 14 µm": dict(code="BURR", burr=14.0, expect="FAIL · roundness / local burr zone"),
    "Edge case · blurred focus": dict(code="BLUR", blur=2.9, expect="REVIEW · defocus, uncertainty inflated"),
    "Edge case · uneven lighting": dict(code="ILLUM", grad=(0.50, -0.42), hotspot=0.35, expect="ok · flat-field correction + warning"),
    "Edge case · scale bar occluded": dict(code="OCCL", occl=True, expect="REVIEW · calibration bridged, verify manually"),
    "Adversarial · dust + JPEG noise": dict(code="ADV", dust=16, scratches=2, jpeg=True, noise=7.0, expect="ok/REVIEW · robust fit, warnings"),
}
SCEN_LABELS = list(SCENARIOS.keys())

ANALYSIS_KEYS = ["cal_mode", "bar_um", "manual_upp", "denoise", "clahe", "illum",
                 "enhance", "engine", "thr_off", "min_area", "morph", "subpix",
                 "fit_method", "nom_od", "nom_hole", "nom_bolt", "tol", "guard"]

DEFAULTS: dict[str, Any] = {
    "scenario": SCEN_LABELS[0], "seed": 7,
    "cal_mode": "Auto · scale bar", "bar_um": 200, "manual_upp": 0.80,
    "denoise": 0.8, "clahe": 2.0, "illum": True, "enhance": 0.35,
    "engine": "Classical CV (Level 1)", "thr_off": 0, "min_area": 120, "morph": 1,
    "subpix": True, "fit_method": "Trimmed least-squares (robust)",
    "nom_od": 360.0, "nom_hole": 140.0, "nom_bolt": 40.0, "tol": 12.0, "guard": True,
    "live": True, "speed": "1× · 0.7 s", "role": "analyst", "preset": "Factory default",
    "layers": ["Contours", "Fit circles", "Subpixel points", "Scale-bar lock",
               "Defect zones", "Reticle & grid"],
    "frame_idx": 0,
}
LAYER_OPTIONS = ["Contours", "Fit circles", "Subpixel points", "Confidence heat",
                 "Illumination field", "Scale-bar lock", "Defect zones", "Reticle & grid"]
SPEEDS = {"0.5× · 1.4 s": 1.4, "1× · 0.7 s": 0.7, "2× · 0.35 s": 0.35}
PRESETS: dict[str, dict[str, Any]] = {
    "Factory default": {},
    "High precision": dict(denoise=1.2, clahe=1.6, morph=2, subpix=True, guard=True, tol=8.0),
    "Fast scan": dict(denoise=0.4, clahe=2.4, morph=1, subpix=False, guard=False, speed="2× · 0.35 s"),
    "Stress lab": dict(denoise=0.2, clahe=3.2, thr_off=6, morph=0, subpix=True, guard=True),
}
STAGE_NAMES = ["Microscope input", "Image calibration", "Preprocessing",
               "Feature segmentation", "Geometric measurement",
               "Tolerance evaluation", "Reporting dashboard"]


# ----------------------------------------------------------------------------- errors
class MicroGaugeError(Exception):
    """Base class for friendly, user-facing pipeline failures."""


class InvalidImageError(MicroGaugeError):
    """Input image failed validation (type, size, encoding)."""


class SegmentationError(MicroGaugeError):
    """No usable part geometry could be segmented."""


class CalibrationRequiredError(MicroGaugeError):
    """RULE 1: a metric value was requested without valid calibration."""


def require_calibration(cal: dict | None) -> dict:
    """Guard clause — the only path to metric units. Cannot be bypassed."""
    if cal is None or cal.get("upp") is None:
        raise CalibrationRequiredError(
            "RULE 1 — Measurements are valid only with calibration. "
            "Metric (µm) values are withheld; results are reported in pixels. "
            "Restore the scale bar, or enter a manual µm/px calibration.")
    return cal


# ----------------------------------------------------------------------------- theme/css
def ensure_theme() -> None:
    """Write a dark Streamlit theme once so native widgets match the lab chrome."""
    try:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".streamlit", "config.toml")
        if not os.path.exists(path):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                f.write('[theme]\nbase="dark"\nprimaryColor="#22d3ee"\n'
                        'backgroundColor="#050b14"\nsecondaryBackgroundColor="#0b1626"\n'
                        'textColor="#e8f2fa"\nfont="sans serif"\n')
    except Exception:
        pass  # read-only dir: CSS chrome still applies


CSS = """
<style>
:root{--bg:#050b14;--sf:#0b1626;--ln:#12283d;--ink:#e8f2fa;--mut:#8fa3b8;--cy:#22d3ee;--gr:#34d399;--am:#fbbf24;--rd:#fb7185;--vi:#a78bfa;--mg:#f472b6;}
html,body,[data-testid="stApp"]{background:radial-gradient(1100px 520px at 12% -6%,rgba(14,116,144,.28),transparent 60%),radial-gradient(900px 560px at 96% 108%,rgba(167,139,250,.16),transparent 60%),radial-gradient(700px 400px at 70% 8%,rgba(52,211,153,.07),transparent 55%),#050b14 !important;color:var(--ink);}
[data-testid="stAppViewBlockContainer"]{padding-top:1.1rem;padding-bottom:3rem;max-width:1560px;}
[data-testid="stHeader"]{background:transparent;}
[data-testid="stToolbar"],[data-testid="stDecoration"],#MainMenu,footer{display:none;}
*{scrollbar-width:thin;scrollbar-color:#0e7490 #070f18;}
::-webkit-scrollbar{width:10px;height:10px;}
::-webkit-scrollbar-track{background:#070f18;border-radius:8px;}
::-webkit-scrollbar-thumb{background:linear-gradient(180deg,#22d3ee,#0e7490);border-radius:8px;border:2px solid #070f18;}
::-webkit-scrollbar-thumb:hover{background:linear-gradient(180deg,#67e8f9,#22d3ee);}
section[data-testid="stSidebar"]{background:linear-gradient(180deg,#081120,#060d18);border-right:1px solid rgba(34,211,238,.22);}
@media (min-width:900px){section[data-testid="stSidebar"]{width:330px !important;}}
.sb-h{font-size:11px;letter-spacing:.16em;text-transform:uppercase;color:var(--cy);border-left:3px solid var(--cy);padding-left:8px;margin:16px 0 6px;font-weight:700;}
.sb-brand{font-weight:800;font-size:19px;letter-spacing:.04em;background:linear-gradient(90deg,#67e8f9,#34d399,#a78bfa);-webkit-background-clip:text;background-clip:text;color:transparent;}
.sb-not{font-size:11.5px;color:#fca5a5;background:rgba(251,113,133,.08);border:1px solid rgba(251,113,133,.35);border-radius:10px;padding:10px 12px;line-height:1.55;margin-top:14px;}
.mg-hero{position:relative;overflow:hidden;border:1px solid rgba(34,211,238,.30);border-radius:18px;padding:20px 24px 18px;background:linear-gradient(135deg,rgba(34,211,238,.10),rgba(167,139,250,.08) 55%,rgba(52,211,153,.07));}
.mg-hero::before{content:"";position:absolute;inset:-40%;background:radial-gradient(420px 200px at 22% 20%,rgba(34,211,238,.20),transparent),radial-gradient(460px 240px at 82% 85%,rgba(167,139,250,.18),transparent);animation:mgAurora 16s ease-in-out infinite alternate;pointer-events:none;}
.mg-hero::after{content:"";position:absolute;inset:0;background:repeating-linear-gradient(0deg,rgba(34,211,238,.05) 0 1px,transparent 1px 44px),repeating-linear-gradient(90deg,rgba(34,211,238,.05) 0 1px,transparent 1px 44px);pointer-events:none;}
@keyframes mgAurora{from{transform:translate3d(-2%,-1%,0) rotate(0deg);filter:hue-rotate(0deg);}to{transform:translate3d(2%,2%,0) rotate(2deg);filter:hue-rotate(22deg);}}
.mg-brand{position:relative;z-index:1;font-size:34px;font-weight:800;letter-spacing:.03em;line-height:1.05;background:linear-gradient(92deg,#67e8f9 5%,#34d399 45%,#a78bfa 95%);-webkit-background-clip:text;background-clip:text;color:transparent;}
.mg-sub{position:relative;z-index:1;color:var(--mut);font-size:12px;letter-spacing:.22em;text-transform:uppercase;margin-top:4px;}
.mg-chips{position:relative;z-index:1;display:flex;flex-wrap:wrap;gap:8px;margin-top:12px;}
.chip{display:inline-flex;align-items:center;gap:6px;font-family:Consolas,"Cascadia Mono",Menlo,monospace;font-size:11px;letter-spacing:.05em;padding:4px 10px;border-radius:999px;border:1px solid var(--ln);background:rgba(11,22,38,.8);color:var(--ink);}
.chip .dot{width:7px;height:7px;border-radius:50%;background:var(--cy);box-shadow:0 0 8px currentColor;}
.chip.ok{border-color:rgba(52,211,153,.5);color:#a7f3d0;}.chip.ok .dot{background:var(--gr);}
.chip.warn{border-color:rgba(251,191,36,.55);color:#fde68a;}.chip.warn .dot{background:var(--am);}
.chip.fail{border-color:rgba(251,113,133,.6);color:#fecdd3;}.chip.fail .dot{background:var(--rd);animation:mgPulse 1s infinite;}
.chip.vi{border-color:rgba(167,139,250,.55);color:#ddd6fe;}.chip.vi .dot{background:var(--vi);}
.chip.cy{border-color:rgba(34,211,238,.5);color:#a5f3fc;}.chip.cy .dot{background:var(--cy);}
@keyframes mgPulse{0%,100%{box-shadow:0 0 4px currentColor;}50%{box-shadow:0 0 14px currentColor;}}
.mg-pipe{display:flex;flex-wrap:wrap;gap:6px;margin:14px 0 4px;position:relative;}
.pnode{flex:1 1 120px;min-width:118px;border:1px solid var(--ln);border-radius:12px;padding:8px 10px;background:linear-gradient(180deg,rgba(15,30,48,.9),rgba(9,18,31,.9));position:relative;}
.pnode .pn-idx{font-family:Consolas,monospace;font-size:10px;color:var(--mut);letter-spacing:.14em;}
.pnode .pn-name{font-size:11.5px;font-weight:700;letter-spacing:.02em;margin:2px 0;color:var(--ink);}
.pnode .pn-meta{font-family:Consolas,monospace;font-size:10.5px;display:flex;align-items:center;gap:6px;}
.pnode .dot{width:8px;height:8px;border-radius:50%;box-shadow:0 0 8px currentColor;}
.feed{position:relative;border:1px solid rgba(34,211,238,.35);border-radius:14px;overflow:hidden;background:#04070d;box-shadow:0 0 0 1px rgba(0,0,0,.5),0 12px 40px rgba(2,8,16,.6);}
.feed img{display:block;width:100%;height:auto;}
.feed .scan{position:absolute;left:0;right:0;height:2px;background:linear-gradient(90deg,transparent,rgba(34,211,238,.9),transparent);box-shadow:0 0 14px rgba(34,211,238,.8);animation:mgScan 2.4s linear infinite;}
.feed.paused .scan{display:none;}
@keyframes mgScan{from{top:-2px;}to{top:100%;}}
.feed .gridlay{position:absolute;inset:0;background:repeating-linear-gradient(0deg,rgba(34,211,238,.13) 0 1px,transparent 1px 48px),repeating-linear-gradient(90deg,rgba(34,211,238,.13) 0 1px,transparent 1px 48px);pointer-events:none;}
.feed .ret{position:absolute;left:50%;top:50%;width:64px;height:64px;margin:-32px 0 0 -32px;border:1px solid rgba(34,211,238,.55);border-radius:50%;pointer-events:none;}
.feed .ret::before,.feed .ret::after{content:"";position:absolute;background:rgba(34,211,238,.55);}
.feed .ret::before{left:50%;top:-14px;bottom:-14px;width:1px;}
.feed .ret::after{top:50%;left:-14px;right:-14px;height:1px;}
.feed .corner{position:absolute;width:18px;height:18px;border:2px solid rgba(34,211,238,.8);pointer-events:none;}
.feed .c1{left:8px;top:8px;border-right:none;border-bottom:none;}
.feed .c2{right:8px;top:8px;border-left:none;border-bottom:none;}
.feed .c3{left:8px;bottom:8px;border-right:none;border-top:none;}
.feed .c4{right:8px;bottom:8px;border-left:none;border-top:none;}
.feed .hud{position:absolute;left:12px;bottom:10px;font-family:Consolas,monospace;font-size:10.5px;color:#a5f3fc;background:rgba(4,10,18,.72);padding:3px 8px;border-radius:6px;border:1px solid rgba(34,211,238,.3);letter-spacing:.06em;}
.feed .badge{position:absolute;right:12px;top:10px;font-family:Consolas,monospace;font-size:10.5px;padding:3px 9px;border-radius:6px;letter-spacing:.1em;border:1px solid rgba(52,211,153,.6);color:#a7f3d0;background:rgba(4,10,18,.72);}
.feed .badge .blink{display:inline-block;width:7px;height:7px;border-radius:50%;background:#34d399;margin-right:5px;animation:mgPulse 1s infinite;}
.feed.paused .badge{border-color:rgba(251,191,36,.6);color:#fde68a;}
.feed.paused .badge .blink{background:#fbbf24;animation:none;}
.feed .cap{position:absolute;left:12px;top:10px;font-family:Consolas,monospace;font-size:10.5px;color:#8fa3b8;background:rgba(4,10,18,.72);padding:3px 8px;border-radius:6px;letter-spacing:.12em;}
.readouts{display:flex;flex-wrap:wrap;gap:10px;margin:12px 0 4px;}
.ro{flex:1 1 150px;border:1px solid var(--ln);border-left:4px solid var(--cy);border-radius:12px;padding:10px 14px;background:linear-gradient(180deg,#0d1c2e,#0a1524);}
.ro .ro-l{font-size:10px;letter-spacing:.18em;color:var(--mut);text-transform:uppercase;}
.ro .ro-v{font-family:Consolas,"Cascadia Mono",monospace;font-size:23px;font-weight:700;color:#eafcff;margin-top:2px;}
.ro .ro-s{font-family:Consolas,monospace;font-size:11px;color:var(--mut);margin-top:2px;}
.ro.pass{border-left-color:var(--gr);}.ro.review{border-left-color:var(--am);}.ro.fail{border-left-color:var(--rd);}
.ro.verdict .ro-v{letter-spacing:.06em;}
.ro.fail .ro-v{color:#fecdd3;animation:mgPulse 1.2s infinite;}
.ro.review .ro-v{color:#fde68a;}
.ro.pass .ro-v{color:#a7f3d0;}
.legend{display:flex;flex-wrap:wrap;gap:10px;font-size:11px;color:var(--mut);margin:6px 0 2px;font-family:Consolas,monospace;}
.legend .sw{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:5px;vertical-align:-1px;}
[data-testid="stTabs"] [role="tablist"]{position:sticky;top:0;z-index:40;background:rgba(5,11,20,.88);backdrop-filter:blur(8px);gap:4px;border-bottom:1px solid var(--ln);padding-top:4px;}
[data-testid="stTabs"] button[role="tab"]{letter-spacing:.06em;font-weight:700;font-size:13px;color:var(--mut);}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{color:var(--cy);border-bottom:2px solid var(--cy);text-shadow:0 0 14px rgba(34,211,238,.6);}
.stButton>button,.stDownloadButton>button{background:linear-gradient(180deg,#0f2233,#0b1929);border:1px solid rgba(34,211,238,.35);color:#d9f6ff;border-radius:10px;font-weight:600;letter-spacing:.03em;transition:all .15s ease;}
.stButton>button:hover,.stDownloadButton>button:hover{border-color:var(--cy);transform:translateY(-1px);box-shadow:0 4px 18px rgba(34,211,238,.25);color:#fff;}
.stButton>button[kind="primary"]{background:linear-gradient(90deg,#22d3ee,#34d399);color:#04222b;border:none;font-weight:800;}
.stButton>button:disabled,.stDownloadButton>button:disabled{opacity:.45;transform:none;box-shadow:none;}
[data-testid="stMetric"]{background:var(--surface);border:1px solid var(--ln);border-radius:12px;padding:10px 14px;}
[data-testid="stMetricValue"]{font-family:Consolas,monospace;color:#eafcff;}
[data-testid="stDataFrame"]{border:1px solid var(--ln);border-radius:12px;overflow:hidden;}
[data-testid="stAlert"]{border-radius:12px;border:1px solid var(--ln);}
[data-testid="stExpander"]{border:1px solid var(--ln);border-radius:12px;background:rgba(11,22,38,.5);}
[data-testid="stFileUploader"]{border:1px dashed rgba(34,211,238,.4);border-radius:12px;padding:6px;background:rgba(11,22,38,.5);}
[data-testid="stSlider"] [role="slider"]{background:var(--cy);box-shadow:0 0 10px rgba(34,211,238,.8);}
.rpt{position:relative;border:1px solid var(--ln);border-radius:14px;padding:18px 20px;background:linear-gradient(180deg,#0d1a2b,#091320);overflow:hidden;}
.rpt h3{margin:0 0 4px;font-size:16px;letter-spacing:.05em;color:#a5f3fc;}
.rpt .meta{font-family:Consolas,monospace;font-size:11.5px;color:var(--mut);line-height:1.7;}
.stamp{position:absolute;right:18px;top:16px;transform:rotate(-7deg);border:3px solid var(--gr);color:var(--gr);border-radius:8px;padding:6px 14px;font-weight:800;font-size:20px;letter-spacing:.14em;opacity:.92;text-transform:uppercase;}
.stamp small{display:block;font-size:9px;letter-spacing:.2em;font-weight:600;}
.stamp.fail{border-color:var(--rd);color:var(--rd);}
.stamp.review,.stamp.unverified{border-color:var(--am);color:var(--am);}
.panel{border:1px solid var(--ln);border-radius:14px;padding:16px 18px;background:rgba(11,22,38,.6);height:100%;}
.panel h4{margin:0 0 8px;font-size:13px;letter-spacing:.12em;text-transform:uppercase;}
.panel.red{border-color:rgba(251,113,133,.4);}.panel.red h4{color:#fda4af;}
.panel.green{border-color:rgba(52,211,153,.4);}.panel.green h4{color:#6ee7b7;}
.panel.cy h4{color:#67e8f9;}
.panel ul{margin:0;padding-left:18px;line-height:1.75;font-size:13px;color:#c7d6e4;}
.evalchip{display:inline-block;font-family:Consolas,monospace;font-size:12px;border-radius:10px;padding:8px 12px;margin:0 8px 8px 0;border:1px solid var(--ln);background:#0d1c2e;}
.evalchip b{font-size:15px;}
.evalchip.ok{border-color:rgba(52,211,153,.5);}.evalchip.ok b{color:#6ee7b7;}
.evalchip.bad{border-color:rgba(251,113,133,.55);}.evalchip.bad b{color:#fda4af;}
hr{border-color:var(--ln);}
</style>
"""


# ----------------------------------------------------------------------------- helpers
def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def sha_short(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:12]


def params_hash(p: dict) -> str:
    return hashlib.sha1(json.dumps({k: p[k] for k in ANALYSIS_KEYS},
                                   sort_keys=True, default=str).encode()).hexdigest()[:12]


def png_b64(rgb: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise InvalidImageError("PNG encoding failed.")
    return base64.b64encode(buf.tobytes()).decode("ascii")


def bilinear(img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Vectorized bilinear sampling of a float image at floating coordinates."""
    h, w = img.shape
    x0 = np.clip(np.floor(xs).astype(int), 0, w - 2)
    y0 = np.clip(np.floor(ys).astype(int), 0, h - 2)
    fx = np.clip(xs - x0, 0, 1)
    fy = np.clip(ys - y0, 0, 1)
    a = img[y0, x0]; b = img[y0, x0 + 1]; c = img[y0 + 1, x0]; d = img[y0 + 1, x0 + 1]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def edge_profiles(img: np.ndarray, pts: np.ndarray, normals: np.ndarray,
                  half: float = 3.0, step: float = 0.25):
    """Sample intensity profiles along edge normals; return profiles and t-axis."""
    ts = np.arange(-half, half + 1e-9, step)
    xs = pts[:, 0, None] + normals[:, 0, None] * ts[None, :]
    ys = pts[:, 1, None] + normals[:, 1, None] * ts[None, :]
    return bilinear(img, xs, ys), ts


def profile_widths(prof: np.ndarray, ts: np.ndarray) -> np.ndarray:
    """10–90% rise distance (px) per profile — a direct defocus/edge-width estimate."""
    lo = prof.min(1); hi = prof.max(1); span = np.maximum(hi - lo, 1e-6)
    lvl_hi = (lo + 0.9 * span)[:, None]; lvl_lo = (lo + 0.1 * span)[:, None]
    i_hi = np.argmax(prof <= lvl_hi, 1); i_lo = np.argmax(prof <= lvl_lo, 1)
    w = np.abs(ts[np.clip(i_lo, 0, len(ts) - 1)] - ts[np.clip(i_hi, 0, len(ts) - 1)])
    return np.maximum(w, 0.3)


def refine_subpixel(img: np.ndarray, pts: np.ndarray):
    """Subpixel contour localization: parabolic interpolation of the gradient-magnitude
    peak along each edge normal. Returns refined points, widths, rejected count."""
    p = pts.astype(np.float64)
    tang = np.roll(p, -1, axis=0) - np.roll(p, 1, axis=0)
    n = np.stack([-tang[:, 1], tang[:, 0]], 1)
    n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)
    pa = bilinear(img, p[:, 0] + 2 * n[:, 0], p[:, 1] + 2 * n[:, 1])
    pb = bilinear(img, p[:, 0] - 2 * n[:, 0], p[:, 1] - 2 * n[:, 1])
    n[pa > pb] *= -1  # orient bright -> dark
    prof, ts = edge_profiles(img, p, n)
    g = np.abs(np.gradient(prof, axis=1))
    k = np.argmax(g[:, 1:-1], axis=1) + 1
    rows = np.arange(len(p))
    gm, g0, gp = g[rows, k - 1], g[rows, k], g[rows, k + 1]
    den = gm - 2 * g0 + gp
    safe = np.abs(den) > 1e-9
    delta = np.clip(np.where(safe, 0.5 * (gm - gp) / np.where(safe, den, 1.0), 0.0), -1, 1)
    tref = ts[k] + delta * 0.25
    widths = profile_widths(prof, ts)
    ok = (g0 > 6.0) & (np.abs(tref) < 2.2)
    ref = p + n * tref[:, None]
    return ref[ok], widths[ok], int((~ok).sum())


def fit_circle(p: np.ndarray, robust: bool = True):
    """Kåsa algebraic circle fit; optional 2-pass 2.5σ trimming for burr/dust robustness."""
    x, y = p[:, 0], p[:, 1]
    A = np.stack([x, y, np.ones_like(x)], 1); b = x * x + y * y
    sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = sol[0] / 2, sol[1] / 2
    r = math.sqrt(max(sol[2] + cx * cx + cy * cy, 1e-9))
    if robust:
        for _ in range(2):
            res = np.hypot(x - cx, y - cy) - r
            s = res.std() + 1e-9
            keep = np.abs(res - res.mean()) < 2.5 * s
            if keep.sum() < 24:
                break
            x2, y2 = x[keep], y[keep]
            A2 = np.stack([x2, y2, np.ones_like(x2)], 1); b2 = x2 * x2 + y2 * y2
            sol, *_ = np.linalg.lstsq(A2, b2, rcond=None)
            cx, cy = sol[0] / 2, sol[1] / 2
            r = math.sqrt(max(sol[2] + cx * cx + cy * cy, 1e-9))
    res = np.hypot(x - cx, y - cy) - r
    return float(cx), float(cy), float(r), float(np.sqrt(np.mean(res ** 2))), res


# ----------------------------------------------------------------------------- audit chain
def audit_init() -> None:
    if "_audit" not in st.session_state:
        st.session_state["_audit"] = []
        audit_log("GENESIS", version=VERSION, note="Demo session initialized — synthetic data only")


def audit_log(event: str, **payload: Any) -> None:
    chain = st.session_state.setdefault("_audit", [])
    prev = chain[-1]["hash"] if chain else "0" * 64
    seq = len(chain)
    ts = now_iso()
    body = json.dumps({"event": event, **payload}, sort_keys=True, default=str)
    h = hashlib.sha256((prev + body + str(seq) + ts).encode()).hexdigest()
    chain.append({"seq": seq, "ts": ts, "event": event, "payload": payload,
                  "prev": prev, "hash": h})


def audit_verify() -> tuple[bool, int, str]:
    """Recompute the full hash chain; return (ok, break_seq, message)."""
    chain = st.session_state.get("_audit", [])
    prev = "0" * 64
    for e in chain:
        body = json.dumps({"event": e["event"], **e["payload"]}, sort_keys=True, default=str)
        h = hashlib.sha256((prev + body + str(e["seq"]) + e["ts"]).encode()).hexdigest()
        if e["prev"] != prev or e["hash"] != h:
            return False, e["seq"], f"Integrity break at entry #{e['seq']} ({e['event']})."
        prev = e["hash"]
    return True, -1, f"Chain verified — {len(chain)} entries, head {prev[:12]}…"


# ----------------------------------------------------------------------------- scene generator
def render_scene(scen_label: str, seed: int, idx: int, size: int,
                 upp: float, live: bool, od_process: float | None = None,
                 hole_process: float | None = None):
    """Seeded synthetic micrograph of an annular precision part + scale bar.
    Same (scenario, seed, idx) -> identical pixels. Returns (gray uint8, truth dict).

    NOTE: OpenCV drawing that includes text (putText) requires 8-bit images, so the
    float32 compositing canvas is converted to uint8 before any text/shape drawing.
    Photometric operations (illumination, noise) are done in float32 and re-clipped.
    """
    sc = SCENARIOS[scen_label]
    rng = np.random.default_rng(seed * 100003 + idx)
    S = size
    bar_um = CONFIG["bar_true_um"]
    bar_len = int(round(bar_um / upp))
    upp_true = bar_um / bar_len
    od = (od_process if od_process is not None else 360.0) + sc.get("od_delta", 0.0)
    hole = (hole_process if hole_process is not None else 140.0) + sc.get("hole_delta", 0.0)
    ecc = sc.get("ecc", 0.0); burr = sc.get("burr", 0.0)
    blur = sc.get("blur", 0.7)
    if live:
        blur = blur + 0.45 * (1 + math.sin(idx * 0.05))
    R = od / 2 / upp_true; Rh = hole / 2 / upp_true
    Rb = CONFIG["bolt_nom_um"] / 2 / upp_true; Rbc = 175.0 * (0.8 / upp_true)
    cx = S / 2 + (9 * math.sin(idx * 0.11) if live else float(rng.normal(0, 3)))
    cy = S / 2 + (7 * math.cos(idx * 0.083) if live else float(rng.normal(0, 3)))
    rot = idx * 0.002 if live else float(rng.uniform(0, 6.28))
    SS = 2
    canvas = np.full((S * SS, S * SS), 58.0, np.float32)
    th = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    dth = np.angle(np.exp(1j * (th - 0.8)))
    r_out = R * (1 + ecc * np.cos(2 * th)) + burr / upp_true * np.exp(-dth ** 2 / (2 * 0.12 ** 2))
    poly = np.stack([cx + r_out * np.cos(th + rot), cy + r_out * np.sin(th + rot)], 1) * SS
    cv2.fillPoly(canvas, [poly.astype(np.int32)], 185.0)
    polyh = np.stack([cx + Rh * np.cos(th), cy + Rh * np.sin(th)], 1) * SS
    cv2.fillPoly(canvas, [polyh.astype(np.int32)], 42.0)
    for k in range(4):
        a = rot + k * math.pi / 2 + math.pi / 4
        bx, by = cx + Rbc * math.cos(a), cy + Rbc * math.sin(a)
        cv2.circle(canvas, (int(bx * SS), int(by * SS)), int(Rb * SS), 42.0, -1)
    img = cv2.resize(canvas, (S, S), interpolation=cv2.INTER_AREA)  # float32, anti-aliased
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    rr = np.hypot(xx - cx, yy - cy)
    part_ring = ((rr < R * (1 + ecc + 0.1)) & (rr > Rh + 2)).astype(np.float32)
    img += part_ring * (4.0 * np.sin(rr * 0.55) + rng.normal(0, 1.6, (S, S)).astype(np.float32))

    # --- convert to uint8 for all OpenCV text/shape drawing ---
    img = np.clip(img, 0, 255).astype(np.uint8)
    bx0, by0 = 24, S - 36
    cv2.rectangle(img, (bx0, by0), (bx0 + bar_len, by0 + 9), 235, -1)
    cv2.putText(img, f"{int(bar_um)} um", (bx0, by0 - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, 235, 1, cv2.LINE_AA)
    if sc.get("occl"):
        cv2.ellipse(img, (bx0 + int(bar_len * 0.70), by0 + 4),
                    (int(bar_len * 0.13), 15), 0, 0, 360, 30, -1)
    if blur > 0.05:
        img = cv2.GaussianBlur(img, (0, 0), blur)  # uint8 -> uint8

    # --- illumination field in float32 ---
    img = img.astype(np.float32)
    gx, gy = sc.get("grad", (0.06, -0.04))
    X = xx / S - 0.5; Y = yy / S - 0.5
    field = 1 + gx * X + gy * Y - 0.18 * (X * X + Y * Y)
    hs = sc.get("hotspot", 0.0)
    if hs:
        field += hs * np.exp(-((X - 0.22) ** 2 + (Y + 0.18) ** 2) / (2 * 0.18 ** 2))
    if live:
        field *= 1 + 0.03 * math.sin(idx * 0.21)
    img *= field

    # --- dust / scratches / drifting mote drawn on uint8 ---
    img = np.clip(img, 0, 255).astype(np.uint8)
    for _ in range(int(sc.get("dust", 5))):
        dx, dy = int(rng.integers(10, S - 10)), int(rng.integers(10, S - 60))
        cv2.circle(img, (dx, dy), int(rng.integers(2, 6)),
                   int(58 + rng.choice([-28, 34])), -1)
    for _ in range(int(sc.get("scratches", 0))):
        x1, y1 = int(rng.integers(0, S)), int(rng.integers(0, S))
        a = rng.uniform(0, 3.14); L = S * 0.5
        cv2.line(img, (x1, y1), (int(x1 + L * math.cos(a)), int(y1 + L * math.sin(a))), 76, 1)
    if live:
        mx = int(S * 0.18 + (idx * 1.3) % (S * 0.62))
        my = int(S * 0.24 + 30 * math.sin(idx * 0.07))
        cv2.circle(img, (mx, my), 9, 36, -1)
        img = cv2.GaussianBlur(img, (0, 0), 0.4)

    # --- sensor noise in float32, final clip to uint8 ---
    img = img.astype(np.float32) + rng.normal(0, sc.get("noise", 3.0), (S, S)).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    if sc.get("jpeg"):
        ok, enc = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
        if ok:
            img = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    roundness_true = 2 * ecc * (od / 2) + burr
    truth = dict(od_um=od, hole_um=hole, bolt_um=CONFIG["bolt_nom_um"],
                 roundness_um=roundness_true, upp=upp_true, bar_um=bar_um,
                 wall_um=(od - hole) / 2, scenario=sc["code"])
    return img, truth


# ----------------------------------------------------------------------------- pipeline stages
def detect_scale_bar(gray: np.ndarray, bar_nominal_um: float) -> dict:
    """Stage 1 capability: scale calibration from the printed scale bar, with
    subpixel endpoint crossing and occlusion bridging."""
    S = gray.shape[0]
    top, bot = S - 60, S - 14
    strip = gray[top:bot, 8:S - 8].astype(np.float32)
    thr = 0.5 * (float(np.percentile(strip, 20)) + float(strip.max()))
    best_rows = []
    for r in range(strip.shape[0]):
        row = strip[r] > thr
        d = np.diff(np.concatenate(([0], row.astype(int), [0])))
        starts = np.where(d == 1)[0]; ends = np.where(d == -1)[0]
        runs = [(int(a), int(b)) for a, b in zip(starts, ends) if b - a >= 25]
        if runs:
            best_rows.append(r)
    if not best_rows:
        return dict(status="failed", upp=None, conf=0.0, box=None,
                    warnings=["Scale bar not found — auto calibration impossible."])
    mid = best_rows[len(best_rows) // 2]
    prof = strip[mid]
    row = prof > thr
    d = np.diff(np.concatenate(([0], row.astype(int), [0])))
    starts = np.where(d == 1)[0]; ends = np.where(d == -1)[0]
    runs = sorted([(int(a), int(b)) for a, b in zip(starts, ends) if b - a >= 25])
    longest = max(b - a for a, b in runs)
    bridged = False
    if len(runs) >= 2 and all(runs[i + 1][0] - runs[i][1] <= 110 for i in range(len(runs) - 1)):
        span = runs[-1][1] - runs[0][0]
        if span > longest * 1.08:
            bridged = True
    a0, b0 = (runs[0][0], runs[-1][1]) if bridged else max(runs, key=lambda t: t[1] - t[0])
    half = 0.5 * (float(np.percentile(prof, 30)) + float(np.percentile(prof, 98)))

    def cross(idx: int) -> float:
        lo_i, hi_i = max(idx - 4, 0), min(idx + 5, len(prof))
        seg = prof[lo_i:hi_i]
        for j in range(len(seg) - 1):
            a, b = seg[j], seg[j + 1]
            if (a - half) * (b - half) <= 0 and a != b:
                return lo_i + j + (half - a) / (b - a)
        return float(idx)

    left, right = cross(a0), cross(b0)
    length = right - left
    if not (30 <= length <= strip.shape[1] * 0.96):
        return dict(status="failed", upp=None, conf=0.0, box=None,
                    warnings=["Scale bar length implausible — calibration refused."])
    upp = bar_nominal_um / length
    if not (0.05 <= upp <= 20):
        return dict(status="failed", upp=None, conf=0.0, box=None,
                    warnings=["Derived µm/px outside sane range — calibration refused."])
    u_rel = 0.45 / length * (2.6 if bridged else 1.0)
    warns = []
    status = "ok"
    if bridged:
        status = "needs_review"
        warns.append("Scale bar partially occluded — span bridged across the occluder. "
                     "Uncertainty ×2.6; verify calibration manually before acceptance.")
    box = (int(left) + 8, top + mid - 6, int(length), 14)
    return dict(status=status, upp=float(upp), u_rel=float(u_rel), length_px=float(length),
                conf=0.55 if bridged else 0.95, box=box, bridged=bridged, warnings=warns,
                source="scale bar (auto)")


def flat_field(gray: np.ndarray):
    """Stage 2: quadratic illumination model fitted on background pixels; division
    normalizes gradient + vignette + hotspot. Returns corrected image, non-uniformity, model."""
    g = gray.astype(np.float32)
    thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    bg = gray < thr * 0.92
    S = gray.shape[0]; stride = 8
    ys, xs = np.mgrid[0:S:stride, 0:S:stride]
    m = bg[::stride, ::stride]
    if m.sum() < 60:
        return gray, 0.0, np.full_like(g, float(g.mean()))
    X = xs[m] / S - 0.5; Y = ys[m] / S - 0.5
    D = np.stack([np.ones_like(X), X, Y, X * X, Y * Y, X * Y], 1)
    z = g[::stride, ::stride][m]
    coef, *_ = np.linalg.lstsq(D, z, rcond=None)
    Xf = (xs / S - 0.5).astype(np.float32); Yf = (ys / S - 0.5).astype(np.float32)
    Df = np.stack([np.ones_like(Xf), Xf, Yf, Xf * Xf, Yf * Yf, Xf * Yf], -1)
    model_small = (Df @ coef).astype(np.float32)
    model = np.maximum(cv2.resize(model_small, (S, S), interpolation=cv2.INTER_LINEAR), 8.0)
    nu = float(model.std() / model.mean())
    corr = np.clip(g * float(model.mean()) / model, 0, 255).astype(np.uint8)
    return corr, nu, model


def preprocess_img(corr: np.ndarray, p: dict):
    """Stage 3: denoise -> CLAHE -> unsharp; Sobel evidence map + defocus estimate."""
    g = corr
    if p["denoise"] > 0.05:
        g = cv2.GaussianBlur(g, (0, 0), float(p["denoise"]))
    prep = cv2.createCLAHE(clipLimit=float(p["clahe"]), tileGridSize=(8, 8)).apply(g)
    if p["enhance"] > 0.02:
        soft = cv2.GaussianBlur(prep, (0, 0), 1.2)
        prep = cv2.addWeighted(prep, 1 + p["enhance"], soft, -p["enhance"], 0)
    gx = cv2.Sobel(prep, cv2.CV_32F, 1, 0); gy = cv2.Sobel(prep, cv2.CV_32F, 0, 1)
    mag = cv2.magnitude(gx, gy)
    ys, xs = np.where(mag > np.percentile(mag, 99.3))
    sel = np.arange(0, len(xs), max(1, len(xs) // 90))
    pts = np.stack([xs[sel], ys[sel]], 1).astype(np.float64)
    n = -np.stack([gx[ys[sel], xs[sel]], gy[ys[sel], xs[sel]]], 1)
    n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)
    if len(pts) > 8:
        prof, ts = edge_profiles(g.astype(np.float32), pts, n)
        width = float(np.median(profile_widths(prof, ts)))
    else:
        width = 6.0
    return prep, g.astype(np.float32), mag, width


def segment_part(prep: np.ndarray, p: dict) -> dict:
    """Stage 4: Otsu(+offset) -> morphology -> contour hierarchy => outer edge,
    bore, bolt holes; distance-transform confidence map."""
    thr = cv2.threshold(prep, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    thr = int(np.clip(thr + p["thr_off"], 5, 250))
    mask = (prep > thr).astype(np.uint8) * 255
    k = int(p["morph"])
    if k > 0:
        el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, el)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, el)
    cnts, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        raise SegmentationError("No regions found. Lower the threshold offset or load a demo specimen.")
    outer_i, outer_a = -1, 0.0
    for i, c in enumerate(cnts):
        if hier[0][i][3] == -1:
            a = cv2.contourArea(c)
            if a > outer_a:
                outer_i, outer_a = i, a
    if outer_i < 0 or outer_a < 2000:
        raise SegmentationError("No part-like region detected (largest bright region < 2000 px). "
                                "Adjust threshold / min area, or return to the demo specimen.")
    outer = cnts[outer_i].reshape(-1, 2).astype(np.float64)
    per = cv2.arcLength(cnts[outer_i], True) + 1e-9
    circ = 4 * math.pi * outer_a / (per * per)
    children = []
    for i, c in enumerate(cnts):
        if hier[0][i][3] == outer_i:
            a = cv2.contourArea(c)
            if a >= p["min_area"]:
                pp = cv2.arcLength(c, True) + 1e-9
                children.append((a, 4 * math.pi * a / (pp * pp), c.reshape(-1, 2).astype(np.float64)))
    if not children:
        raise SegmentationError("Part found but no bore/hole contours above min area. "
                                "Reduce 'Min hole area' in the sidebar.")
    children.sort(key=lambda t: -t[0])
    hole_a, hole_circ, hole = children[0]
    bolts = [c for a, cc, c in children[1:] if cc > 0.6 and a < hole_a * 0.45]
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
    conf_map = np.where(mask > 0, np.clip(dist / 10, 0, 1) * 0.7 + 0.25, 0.15).astype(np.float32)
    warns = []
    status = "ok"
    if circ < 0.35:
        status = "needs_review"
        warns.append(f"Outer boundary irregular (circularity {circ:.2f}) — check segmentation.")
    seg_conf = float(np.clip(0.55 + 0.45 * circ, 0.3, 0.99))
    return dict(outer=outer, hole=hole, bolts=bolts, mask=mask, conf_map=conf_map,
                circularity=circ, conf=seg_conf, status=status, warnings=warns, thr=thr)


def measure_geometry(photo: np.ndarray, seg: dict, cal: dict | None, p: dict) -> dict:
    """Stage 5: subpixel refinement + circle fitting; metric conversion goes through
    require_calibration() only. Uncertainty propagated (localization + fit + calibration)."""
    robust = p["fit_method"].startswith("Trimmed")
    feats: dict[str, dict] = {}
    geom: dict[str, Any] = {"fits": {}, "subpix": {}, "defects": {}, "widths": {}}
    rejected_total = 0

    def proc(name: str, pts: np.ndarray, key: str):
        nonlocal rejected_total
        if p["subpix"]:
            ref, widths, rej = refine_subpixel(photo, pts)
            rejected_total += rej
        else:
            ref = pts
            tang = np.roll(pts, -1, axis=0) - np.roll(pts, 1, axis=0)
            n = np.stack([-tang[:, 1], tang[:, 0]], 1)
            n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-9)
            prof, ts = edge_profiles(photo, pts, n)
            widths = profile_widths(prof, ts)
        if len(ref) < 24:
            raise SegmentationError(f"Too few reliable edge points on {name} ({len(ref)}). "
                                    "Image may be too blurred — review required.")
        cx, cy, r, rms, res = fit_circle(ref, robust)
        width = float(np.median(widths))
        geom["fits"][key] = (cx, cy, r)
        geom["subpix"][key] = ref
        geom["widths"][key] = width
        thr_def = max(2.5 * rms, 3.0)
        geom["defects"][key] = np.where(np.abs(res) > thr_def)[0]
        u_loc = 0.12 + 0.18 * width
        feats[name] = dict(px=2 * r, u_px=2 * math.hypot(u_loc, rms), rms=rms,
                           width=width, n=len(ref), center=(cx, cy), r=r)
        return cx, cy, r, res

    ocx, ocy, orad, ores = proc("Outer Ø", seg["outer"], "outer")
    hcx, hcy, hrad, hres = proc("Bore Ø", seg["hole"], "hole")
    bolt_ds, bolt_us = [], []
    for i, b in enumerate(seg["bolts"][:4]):
        try:
            _, _, br, _ = proc(f"_bolt{i}", b, f"bolt{i}")
            bolt_ds.append(2 * br)
            bolt_us.append(feats[f"_bolt{i}"]["u_px"])
        except SegmentationError:
            continue
    if bolt_ds:
        feats["Bolt Ø ×%d (mean)" % len(bolt_ds)] = dict(
            px=float(np.mean(bolt_ds)), u_px=float(np.mean(bolt_us)),
            rms=float(np.mean(bolt_us)) / 2, width=geom["widths"]["outer"],
            n=len(bolt_ds), center=None, r=None)
    roundness_px = float(ores.max() - ores.min())
    feats["Roundness (TIR)"] = dict(px=roundness_px, u_px=feats["Outer Ø"]["u_px"],
                                    rms=feats["Outer Ø"]["rms"],
                                    width=feats["Outer Ø"]["width"],
                                    n=feats["Outer Ø"]["n"], center=None, r=None)
    center_off = math.hypot(ocx - hcx, ocy - hcy)
    feats["Wall thickness (min)"] = dict(px=orad - hrad - center_off,
                                         u_px=math.hypot(feats["Outer Ø"]["u_px"],
                                                         feats["Bore Ø"]["u_px"]) / 2,
                                         rms=feats["Outer Ø"]["rms"],
                                         width=feats["Outer Ø"]["width"],
                                         n=feats["Outer Ø"]["n"], center=None, r=None)
    metric_ok = cal is not None and cal.get("upp") is not None
    rule1_msg = None
    if metric_ok:
        s = cal["upp"]; rel = cal.get("u_rel", 0.01)
        for f in feats.values():
            val = f["px"] * s
            u = 2 * math.hypot(f["u_px"] * s, f["px"] * s * rel)  # k=2 expanded
            f.update(value=val, u=u, unit="µm")
    else:
        try:
            require_calibration(cal)
        except CalibrationRequiredError as e:
            rule1_msg = str(e)
        for f in feats.values():
            f.update(value=None, u=None, unit="px")
    geom.update(feats=feats, rejected=rejected_total, center_off=center_off)
    return dict(geom=geom, metric_ok=metric_ok, rule1_msg=rule1_msg)


def evaluate_tolerances(meas: dict, cal: dict | None, seg: dict, p: dict,
                        edge_width: float) -> dict:
    """Stage 6: nominal ± tolerance with guard-band (ISO-style) acceptance and an
    explicit needs_review route when confidence is low."""
    noms = {"Outer Ø": (p["nom_od"], p["tol"]),
            "Bore Ø": (p["nom_hole"], p["tol"]),
            "Roundness (TIR)": (0.0, p["tol"] / 2),
            "Wall thickness (min)": ((p["nom_od"] - p["nom_hole"]) / 2, p["tol"])}
    for k in meas["geom"]["feats"]:
        if k.startswith("Bolt"):
            noms[k] = (p["nom_bolt"], max(4.0, p["tol"] / 2))
    rows, rules = [], []
    focus_factor = float(np.clip(1 - max(0.0, edge_width - 2.6) / 6, 0.30, 1.0))
    cal_conf = cal["conf"] if cal else 0.0
    for name, f in meas["geom"]["feats"].items():
        if name.startswith("_"):
            continue  # internal per-bolt fits feed the mean row only
        nom, tol = noms.get(name, (None, None))
        conf = float(np.clip(seg["conf"] * max(cal_conf, 0.4) * focus_factor *
                             np.clip(1 - f["rms"] / 4, 0.4, 1), 0.05, 0.99))
        row = dict(feature=name, nominal=nom, tol=tol, px=f["px"],
                   value=f["value"], u=f["u"], unit=f["unit"], conf=conf,
                   evidence=f"{f['n']} pts · RMS {f['rms']:.2f}px · edge {f['width']:.1f}px")
        if not meas["metric_ok"] or nom is None:
            row.update(dev=None, status="UNVERIFIED")
            rules.append(f"R1-UNIT [{name}]: calibration missing → µm withheld, px reported.")
        else:
            dev = f["value"] - nom
            row["dev"] = dev
            if abs(dev) > tol:
                st_ = "FAIL"
                rules.append(f"R-TOL [{name}]: |{dev:+.1f}| > {tol:.0f} µm → FAIL.")
            elif p["guard"] and abs(dev) + f["u"] > tol:
                st_ = "REVIEW"
                rules.append(f"R-GUARD [{name}]: |{dev:+.1f}| + U {f['u']:.1f} > {tol:.0f} µm → REVIEW (guard band).")
            elif conf < CONFIG["review_conf"]:
                st_ = "REVIEW"
                rules.append(f"R-CONF [{name}]: confidence {conf:.0%} < {CONFIG['review_conf']:.0%} → REVIEW.")
            else:
                st_ = "PASS"
                rules.append(f"R-TOL [{name}]: |{dev:+.1f}| + U {f['u']:.1f} ≤ {tol:.0f} µm → PASS.")
            row["status"] = st_
    order = {"FAIL": 3, "REVIEW": 2, "UNVERIFIED": 1, "PASS": 0}
    verdict = max((r["status"] for r in rows), key=lambda s: order[s]) if rows else "UNVERIFIED"
    return dict(rows=rows, rules=rules, verdict=verdict)


def analyze(img: np.ndarray, p: dict, truth: dict | None, spec_id: str,
            label: str) -> dict:
    """Run the full 7-stage pipeline on one image. Every stage reports
    status / confidence / evidence / warnings / timing (ms)."""
    if img is None or img.ndim != 2 or img.dtype != np.uint8:
        raise InvalidImageError("Expected a 2-D uint8 grayscale image.")
    h, w = img.shape
    if max(h, w) > CONFIG["upload_max_px"] or min(h, w) < 64:
        raise InvalidImageError(f"Image size {w}×{h}px outside limits (64–{CONFIG['upload_max_px']} px).")
    stages: list[dict] = []
    warnings_all: list[str] = []

    def stage(i: int, t0: float, status: str, conf: float, evidence: str, warns: list[str]):
        ms = (time.perf_counter() - t0) * 1000
        stages.append(dict(name=STAGE_NAMES[i], status=status, conf=conf,
                           ms=ms, evidence=evidence, warnings=warns))
        warnings_all.extend(warns)

    engine_used = "Classical CV (Level 1)"
    engine_note = None
    t = time.perf_counter()
    if p["engine"].startswith("U-Net"):
        weights = os.path.join("models", "unet_microgauge.npz")
        if os.path.exists(weights):
            try:
                with np.load(weights, allow_pickle=False) as z:
                    if "conv1" not in z:
                        raise ValueError("invalid weights")
                engine_used = "U-Net hybrid (Level 2)"
            except Exception:
                engine_note = "U-Net weights present but unreadable — automatic fallback to classical engine (Level 3)."
        else:
            engine_note = "U-Net weights not bundled offline — automatic fallback to classical engine (Level 3)."
        if engine_note:
            warnings_all.append(engine_note)

    # Stage 1 — microscope input / scale calibration
    if p["cal_mode"] == "Auto · scale bar":
        cal = detect_scale_bar(img, float(p["bar_um"]))
    elif p["cal_mode"] == "Manual µm/px":
        cal = dict(status="ok", upp=float(p["manual_upp"]), u_rel=0.01, conf=0.80,
                   box=None, bridged=False, source="manual entry",
                   warnings=["Manual calibration — traceability not verified against a reference."])
    else:
        cal = dict(status="needs_review", upp=None, conf=0.0, box=None,
                   warnings=["Calibration disabled — RULE 1 active: pixel units only."])
    if cal.get("upp") is None:
        cal = None if p["cal_mode"] == "None (unsafe)" else cal
        if cal is not None and cal.get("status") == "failed":
            cal = dict(cal, upp=None)
    cal_ev = (f"{cal['upp']:.4f} µm/px ±{cal.get('u_rel', 0) * 100:.2f}% · {cal.get('source', '')}"
              if cal and cal.get("upp") else "no valid calibration")
    stage(0, t, cal["status"] if cal else "needs_review", cal["conf"] if cal else 0.0,
          cal_ev, list(cal["warnings"]) if cal else ["RULE 1: µm values withheld."])
    cal_valid = cal if (cal and cal.get("upp")) else None

    # Stage 2 — image calibration (flat field)
    t = time.perf_counter()
    if p["illum"]:
        corr, nu, model = flat_field(img)
        w2 = []
        st2 = "ok"
        if nu > 0.08:
            w2.append(f"Illumination non-uniformity {nu:.0%} corrected by flat-field model.")
        if nu > CONFIG["illum_review"]:
            st2 = "needs_review"
            w2.append("Extreme shading — flat-field residual may bias edges; review.")
        stage(1, t, st2, float(np.clip(1 - nu, 0.3, 0.99)), f"non-uniformity {nu:.1%} → flat-field applied", w2)
    else:
        corr, nu, model = img, 0.0, img.astype(np.float32)
        stage(1, t, "ok", 0.7, "flat-field disabled by user", [])

    # Stage 3 — preprocessing
    t = time.perf_counter()
    prep, photo, mag, edge_width = preprocess_img(corr, p)
    st3 = "ok"; w3 = []
    if edge_width > CONFIG["review_edge_width_px"]:
        st3 = "needs_review"
        w3.append(f"Defocus detected — edge width {edge_width:.1f}px (> {CONFIG['review_edge_width_px']}px). "
                  "Uncertainty inflated; human review routed.")
    stage(2, t, st3, float(np.clip(1 - edge_width / 8, 0.3, 0.98)),
          f"CLAHE {p['clahe']:.1f} · denoise σ{p['denoise']:.1f} · edge width {edge_width:.1f}px", w3)

    # Stage 4 — segmentation
    t = time.perf_counter()
    seg = segment_part(prep, p)
    stage(3, t, seg["status"], seg["conf"],
          f"Otsu {seg['thr']}{'+' if p['thr_off'] >= 0 else ''}{p['thr_off']} · outer + bore + {len(seg['bolts'])} bolt holes · circ {seg['circularity']:.2f}",
          seg["warnings"])

    # Stage 5 — geometric measurement
    t = time.perf_counter()
    meas = measure_geometry(photo, seg, cal_valid, p)
    w5 = [meas["rule1_msg"]] if meas["rule1_msg"] else []
    stage(4, t, "ok" if meas["metric_ok"] else "needs_review",
          float(np.clip(1 - edge_width / 8, 0.3, 0.98)),
          f"{'subpixel' if p['subpix'] else 'pixel'} contours · {p['fit_method'].split(' ')[0]} fit · "
          f"{meas['geom']['rejected']} pts rejected", w5)

    # Stage 6 — tolerance evaluation
    t = time.perf_counter()
    tolres = evaluate_tolerances(meas, cal_valid, seg, p, edge_width)
    st6 = {"PASS": "ok", "REVIEW": "needs_review", "FAIL": "ok", "UNVERIFIED": "needs_review"}[tolres["verdict"]]
    stage(5, t, st6, 0.9 if tolres["verdict"] != "UNVERIFIED" else 0.3,
          f"verdict {tolres['verdict']} · {len(tolres['rules'])} rules fired · guard band {'on' if p['guard'] else 'off'}", [])

    # Stage 7 — reporting dashboard payload
    t = time.perf_counter()
    total_ms = sum(s["ms"] for s in stages)
    over = total_ms > CONFIG["latency_budget_ms"]
    stage(6, t, "ok" if not over else "needs_review", 0.95,
          f"dashboard payload · {len(tolres['rows'])} measurement rows · latency {total_ms:.0f}ms",
          ["Latency budget exceeded."] if over else [])
    total_ms = sum(s["ms"] for s in stages)
    return dict(img=img, truth=truth, spec_id=spec_id, label=label,
                stages=stages, cal=cal_valid, cal_raw=cal, rows=tolres["rows"],
                rules=tolres["rules"], verdict=tolres["verdict"],
                geom=meas["geom"], metric_ok=meas["metric_ok"],
                rule1_msg=meas["rule1_msg"], seg=seg, photo=photo, mag=mag,
                illum_model=model, edge_width=edge_width, engine=engine_used,
                engine_note=engine_note, warnings=warnings_all,
                total_ms=total_ms, version=VERSION, pkey=params_hash(p),
                sha=sha_short(img.tobytes()), ts=now_iso(), params=dict(p))


# ----------------------------------------------------------------------------- cached frames / batch
@st.cache_data(show_spinner=False, max_entries=48)
def compute_frame(scenario: str, seed: int, idx: int, pkey: str, params: dict) -> dict:
    img, truth = render_scene(scenario, seed, idx, CONFIG["canvas_demo"],
                              CONFIG["upp_demo"], live=True)
    code = SCENARIOS[scenario]["code"]
    return analyze(img, params, truth, f"{code}-{seed:04d}-F{idx:05d}", "SIMULATED")


def run_batch(n: int, lot_seed: int, drift: bool, defects: bool, p: dict) -> list[dict]:
    out = []
    prog = st.progress(0.0, text=f"Running 7-stage pipeline on lot of {n} specimens…")
    rng = np.random.default_rng(lot_seed)
    for i in range(n):
        od_proc = 360.0 + float(rng.normal(0, 3.0)) + (10.0 * i / max(n - 1, 1) if drift else 0.0)
        hole_proc = 140.0 + float(rng.normal(0, 1.5))
        scen = SCEN_LABELS[0]
        if defects and i == n // 4:
            scen = SCEN_LABELS[1]
        elif defects and i == n // 2:
            scen = SCEN_LABELS[2]
        elif defects and i == (3 * n) // 4:
            scen = SCEN_LABELS[3]
        img, truth = render_scene(scen, lot_seed * 1000 + i, 0, CONFIG["canvas_batch"],
                                  CONFIG["upp_batch"], live=False,
                                  od_process=od_proc, hole_process=hole_proc)
        res = analyze(img, p, truth, f"LOT{lot_seed}-S{i:02d}", "SIMULATED")
        tp = (abs(truth["od_um"] - p["nom_od"]) <= p["tol"] and
              abs(truth["hole_um"] - p["nom_hole"]) <= p["tol"] and
              truth["roundness_um"] <= p["tol"] / 2)
        od_val = res["geom"]["feats"]["Outer Ø"]["value"]
        hole_val = res["geom"]["feats"]["Bore Ø"]["value"]
        round_val = res["geom"]["feats"]["Roundness (TIR)"]["value"]
        out.append(dict(id=res["spec_id"], verdict=res["verdict"], truth_pass=tp,
                        od=od_val, od_u=res["geom"]["feats"]["Outer Ø"]["u"],
                        hole=hole_val, round_=round_val,
                        od_true=truth["od_um"], hole_true=truth["hole_um"],
                        err=(abs(od_val - truth["od_um"]) if od_val is not None else float("nan")),
                        ms=res["total_ms"], scen=SCENARIOS[scen]["code"]))
        prog.progress((i + 1) / n, text=f"Pipeline · specimen {i + 1}/{n} · {res['total_ms']:.0f} ms each")
    prog.empty()
    return out


# ----------------------------------------------------------------------------- overlay + feed HTML
def build_overlay(res: dict, layers: list[str]) -> np.ndarray:
    if "Illumination field" in layers:
        m = res["illum_model"]
        mn = cv2.normalize(m, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        base = cv2.applyColorMap(mn, cv2.COLORMAP_VIRIDIS)[:, :, ::-1].copy()
    else:
        base = cv2.cvtColor(res["img"], cv2.COLOR_GRAY2RGB)
    out = base.copy()
    g = res["geom"]
    if "Confidence heat" in layers:
        cm = (res["seg"]["conf_map"] * 255).astype(np.uint8)
        heat = cv2.applyColorMap(cm, cv2.COLORMAP_TURBO)[:, :, ::-1]
        out = cv2.addWeighted(out, 0.62, heat, 0.38, 0)

    def hexc(h: str) -> tuple:
        h = h.lstrip("#")
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))

    if "Contours" in layers:
        cv2.polylines(out, [g["subpix"].get("outer", res["seg"]["outer"]).astype(np.int32)],
                      True, hexc(C["cyan"]), 2)
        cv2.polylines(out, [g["subpix"].get("hole", res["seg"]["hole"]).astype(np.int32)],
                      True, hexc(C["green"]), 2)
        for i in range(min(4, len(res["seg"]["bolts"]))):
            if f"bolt{i}" in g["subpix"]:
                cv2.polylines(out, [g["subpix"][f"bolt{i}"].astype(np.int32)], True, hexc(C["violet"]), 2)
    if "Fit circles" in layers:
        for key in ["outer", "hole"]:
            if key in g["fits"]:
                cx, cy, r = g["fits"][key]
                th = np.linspace(0, 2 * np.pi, 240)
                pts = np.stack([cx + r * np.cos(th), cy + r * np.sin(th)], 1)
                for k in range(0, 238, 2):
                    a = (int(pts[k][0]), int(pts[k][1]))
                    b = (int(pts[k + 1][0]), int(pts[k + 1][1]))
                    cv2.line(out, a, b, (232, 242, 250), 1, cv2.LINE_AA)
    if "Subpixel points" in layers:
        for key in ["outer", "hole"]:
            pts = g["subpix"].get(key)
            if pts is not None:
                for pt in pts[::6]:
                    cv2.circle(out, (int(pt[0]), int(pt[1])), 1, hexc(C["magenta"]), -1)
    if "Defect zones" in layers:
        for key in ["outer", "hole"]:
            pts = g["subpix"].get(key)
            idxs = g["defects"].get(key, np.array([], int))
            if pts is not None and len(idxs):
                for j in idxs:
                    a, b = pts[j], pts[(j + 1) % len(pts)]
                    cv2.line(out, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                             hexc(C["red"]), 4, cv2.LINE_AA)
    if "Scale-bar lock" in layers and res.get("cal_raw") and res["cal_raw"].get("box"):
        x, y, w, h = res["cal_raw"]["box"]
        col = hexc(C["amber"])
        cv2.rectangle(out, (x - 3, y - 3), (x + w + 3, y + h + 3), col, 1)
        txt = (f"CAL {res['cal']['upp']:.3f} um/px" if res["cal"] else "CAL LOST")
        if res["cal_raw"].get("bridged"):
            txt += " [REVIEW]"
        cv2.putText(out, txt, (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    return out


def feed_html(rgb: np.ndarray, cap: str, hud: str, live: bool, paused: bool,
              reticle: bool, badge: str) -> str:
    b64 = png_b64(rgb)
    cls = "feed paused" if paused else "feed"
    grid = '<div class="gridlay"></div><div class="ret"></div>' if reticle else ""
    return (f'<div class="{cls}"><img src="data:image/png;base64,{b64}" alt="{cap}"/>'
            f'<div class="scan"></div>{grid}'
            '<span class="corner c1"></span><span class="corner c2"></span>'
            '<span class="corner c3"></span><span class="corner c4"></span>'
            f'<div class="cap">{cap}</div>'
            f'<div class="badge"><span class="blink"></span>{badge}</div>'
            f'<div class="hud">{hud}</div></div>')


def readouts_html(res: dict) -> str:
    f = res["geom"]["feats"]
    cards = []
    mapping = [("Outer Ø", "OUTER DIAMETER"), ("Bore Ø", "BORE DIAMETER"),
               ("Roundness (TIR)", "ROUNDNESS TIR")]
    rowstat = {r["feature"]: r["status"] for r in res["rows"]}
    for key, lab in mapping:
        d = f.get(key)
        if d is None:
            continue
        stt = rowstat.get(key, "UNVERIFIED").lower()
        if d["value"] is not None:
            val = f"{d['value']:.1f}<span style='font-size:13px;color:#8fa3b8'> µm</span>"
            sub = f"± {d['u']:.1f} µm (k=2) · {rowstat.get(key, '')}"
        else:
            val = f"{d['px']:.1f}<span style='font-size:13px;color:#8fa3b8'> px</span>"
            sub = "µm withheld · RULE 1"
        cards.append(f'<div class="ro {stt}"><div class="ro-l">{lab}</div>'
                     f'<div class="ro-v">{val}</div><div class="ro-s">{sub}</div></div>')
    v = res["verdict"]
    cards.append(f'<div class="ro verdict {v.lower()}"><div class="ro-l">LOT VERDICT</div>'
                 f'<div class="ro-v">{v}</div><div class="ro-s">{res["spec_id"]} · {res["label"]}</div></div>')
    return '<div class="readouts">' + "".join(cards) + "</div>"


def style_fig(fig: go.Figure, height: int = 300, title: str = "") -> go.Figure:
    fig.update_layout(height=height, paper_bgcolor="#0b1626", plot_bgcolor="#0d1a29",
                      font=dict(color="#c7d6e4", family="Consolas, Menlo, monospace", size=11),
                      margin=dict(l=48, r=18, t=36 if title else 14, b=36),
                      title=dict(text=title, font=dict(size=13, color="#67e8f9")),
                      legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h", y=1.12),
                      hoverlabel=dict(bgcolor="#0b1626", font=dict(color="#e8f2fa")))
    fig.update_xaxes(gridcolor=C["grid"], zerolinecolor=C["grid"])
    fig.update_yaxes(gridcolor=C["grid"], zerolinecolor=C["grid"])
    return fig


PLOT_CFG = {"displaylogo": False, "toImageButtonOptions": {"format": "png", "scale": 2}}


def spark_fig(hist: list, p: dict) -> go.Figure:
    fig = go.Figure()
    tol = p["tol"]
    fig.add_hrect(y0=-tol, y1=tol, fillcolor=C["green"], opacity=0.08, line_width=0)
    fig.add_hline(y=0, line_color=C["green"], line_dash="dot", line_width=1)
    if hist:
        ys = [h[1] - p["nom_od"] for h in hist]
        xs = list(range(len(ys)))
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=C["cyan"], width=2),
                                 fill="tozeroy", fillcolor="rgba(34,211,238,0.10)", name="OD dev"))
        bad = [(i, y) for i, y in enumerate(ys) if abs(y) > tol]
        if bad:
            fig.add_trace(go.Scatter(x=[b[0] for b in bad], y=[b[1] for b in bad],
                                     mode="markers", marker=dict(color=C["red"], symbol="x", size=9),
                                     name="out of tol"))
    fig.update_yaxes(range=[-tol * 1.7, tol * 1.7], title="OD dev (µm)")
    fig.update_xaxes(title="live frames")
    fig.update_layout(uirevision="live")
    return style_fig(fig, 170)


# ----------------------------------------------------------------------------- exports
def rows_dataframe(res: dict) -> pd.DataFrame:
    recs = []
    for r in res["rows"]:
        recs.append({
            "Feature": r["feature"],
            "Nominal (µm)": r["nominal"],
            "Measured (µm)": round(r["value"], 2) if r["value"] is not None else "— (RULE 1)",
            "Measured (px)": round(r["px"], 2),
            "± U k=2 (µm)": round(r["u"], 2) if r["u"] is not None else "—",
            "Deviation (µm)": round(r["dev"], 2) if r["dev"] is not None else "—",
            "Tol ± (µm)": r["tol"],
            "Status": {"PASS": "✔ PASS", "FAIL": "✖ FAIL", "REVIEW": "⚠ REVIEW",
                       "UNVERIFIED": "⚠ UNVERIFIED"}[r["status"]],
            "Confidence": f"{r['conf']:.0%}",
            "Evidence": r["evidence"],
        })
    return pd.DataFrame(recs)


def result_json(res: dict) -> bytes:
    payload = dict(specimen=res["spec_id"], timestamp=res["ts"], version=res["version"],
                   label=res["label"], image_sha256_12=res["sha"], verdict=res["verdict"],
                   engine=res["engine"], params_hash=res["pkey"],
                   calibration=(dict(upp=res["cal"]["upp"], u_rel=res["cal"]["u_rel"],
                                     source=res["cal"]["source"]) if res["cal"] else None),
                   measurements=[{k: (float(v) if isinstance(v, (np.floating, float)) else v)
                                  for k, v in r.items()} for r in res["rows"]],
                   rules_fired=res["rules"],
                   stages=[{k: v for k, v in s.items()} for s in res["stages"]],
                   warnings=res["warnings"], total_ms=res["total_ms"],
                   ground_truth=res["truth"],
                   audit_head=(st.session_state["_audit"][-1]["hash"]
                               if st.session_state.get("_audit") else None),
                   disclaimer="SIMULATED synthetic data. Estimated values. Not for production acceptance.")
    return json.dumps(payload, indent=2, default=str).encode("utf-8")


def build_pdf(res: dict, rgb: np.ndarray, approval: dict | None) -> bytes | None:
    try:
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
        from reportlab.lib.units import inch
        from reportlab.platypus import (Image as RLImage, Paragraph, SimpleDocTemplate,
                                        Spacer, Table, TableStyle)
    except Exception:
        return None
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=0.55 * inch, rightMargin=0.55 * inch,
                            topMargin=0.55 * inch, bottomMargin=0.55 * inch)
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=colors.HexColor("#0e7490"), fontSize=18)
    small = ParagraphStyle("sm", parent=ss["Normal"], fontSize=8, textColor=colors.HexColor("#555555"))
    story = [Paragraph("MICROGAUGE VISION AI — Inspection Report", h1),
             Paragraph(f"Pipeline v{res['version']} · {res['ts']} · Specimen <b>{res['spec_id']}</b> · "
                       f"Label: <b>{res['label']}</b> · Engine: {res['engine']}", small),
             Spacer(1, 8)]
    vc = {"PASS": "#059669", "FAIL": "#e11d48", "REVIEW": "#d97706", "UNVERIFIED": "#d97706"}[res["verdict"]]
    story.append(Paragraph(f'<font size="15" color="{vc}"><b>VERDICT: {res["verdict"]}</b></font>'
                           + (f' &nbsp;·&nbsp; Human approval: {approval["role"]} @ {approval["ts"]}'
                              if approval else " &nbsp;·&nbsp; <b>NOT human-approved</b>"), ss["Normal"]))
    story.append(Spacer(1, 6))
    if res["cal"]:
        story.append(Paragraph(f"Calibration: {res['cal']['upp']:.4f} µm/px "
                               f"(±{res['cal']['u_rel'] * 100:.2f}%, {res['cal']['source']}) · "
                               f"image sha {res['sha']}", small))
    else:
        story.append(Paragraph("<b>RULE 1 ACTIVE — no valid calibration. Metric values withheld; "
                               "pixel values only.</b>", small))
    ok, enc = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if ok:
        story += [Spacer(1, 8), RLImage(io.BytesIO(enc.tobytes()), width=4.3 * inch, height=4.3 * inch)]
    data = [["Feature", "Nom µm", "Meas µm", "±U(k2)", "Dev µm", "Tol ±", "Status"]]
    for r in res["rows"]:
        data.append([r["feature"],
                     f"{r['nominal']:.1f}" if r["nominal"] is not None else "—",
                     f"{r['value']:.2f}" if r["value"] is not None else f"{r['px']:.1f}px",
                     f"{r['u']:.2f}" if r["u"] is not None else "—",
                     f"{r['dev']:+.2f}" if r["dev"] is not None else "—",
                     f"{r['tol']:.0f}" if r["tol"] is not None else "—",
                     r["status"]])
    tab = Table(data, colWidths=[1.75 * inch, 0.75 * inch, 0.95 * inch, 0.7 * inch,
                                 0.8 * inch, 0.55 * inch, 0.9 * inch])
    tab.setStyle(TableStyle([
        ("FONT", (0, 0), (-1, -1), "Courier", 8),
        ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0e7490")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#9db8c8")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#eef6fa")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    story += [Spacer(1, 10), tab, Spacer(1, 8)]
    story.append(Paragraph("<b>Rules fired:</b> " + "<br/>".join(res["rules"][:10]), small))
    story.append(Spacer(1, 6))
    head = st.session_state["_audit"][-1]["hash"][:16] if st.session_state.get("_audit") else "—"
    story.append(Paragraph(f"Audit chain head: {head}… · params hash {res['pkey']} · "
                           f"latency {res['total_ms']:.0f} ms", small))
    story.append(Spacer(1, 6))
    story.append(Paragraph("<b>DISCLAIMER:</b> Synthetic demonstration data; estimated values with k=2 "
                           "expanded uncertainty. Measurements valid only with traceable calibration. "
                           "This report does not authorize production acceptance — human approval required.", small))
    doc.build(story)
    return buf.getvalue()


def html_report(res: dict, rgb: np.ndarray, approval: dict | None) -> bytes:
    df = rows_dataframe(res)
    table = df.to_html(index=False, border=0)
    vcol = {"PASS": "#059669", "FAIL": "#e11d48", "REVIEW": "#d97706", "UNVERIFIED": "#d97706"}[res["verdict"]]
    caltxt = (f"{res['cal']['upp']:.4f} µm/px ±{res['cal']['u_rel'] * 100:.2f}% ({res['cal']['source']})"
              if res["cal"] else "NONE — RULE 1 active, pixel units only")
    html = ("<!doctype html><html><head><meta charset='utf-8'><title>MicroGauge Report</title><style>"
            "body{font-family:Segoe UI,Arial,sans-serif;margin:32px;color:#0b2233;max-width:900px}"
            "h1{color:#0e7490;font-size:22px}table{border-collapse:collapse;width:100%;font-size:12px}"
            "td,th{border:1px solid #9db8c8;padding:5px 8px}th{background:#0e7490;color:#fff}"
            "tr:nth-child(even){background:#eef6fa}.stamp{display:inline-block;border:3px solid "
            + vcol + ";color:" + vcol + ";padding:6px 16px;font-weight:800;font-size:20px;"
            "transform:rotate(-4deg);border-radius:8px;letter-spacing:.1em}"
            "img{max-width:460px;border:1px solid #9db8c8;border-radius:8px}"
            ".meta{font-family:Consolas,monospace;font-size:12px;color:#456;line-height:1.7}"
            "@media print{.noprint{display:none}}</style></head><body>"
            "<button class='noprint' onclick='window.print()'>🖨 Print this report</button>"
            "<h1>MICROGAUGE VISION AI — Inspection Report</h1>"
            f"<div class='stamp'>{res['verdict']}<br><small style='font-size:9px'>{res['label']}</small></div>"
            f"<p class='meta'>Specimen {res['spec_id']} · {res['ts']} · v{res['version']} · {res['engine']}<br>"
            f"Calibration: {caltxt}<br>Image sha {res['sha']} · params {res['pkey']} · "
            f"latency {res['total_ms']:.0f} ms<br>Human approval: "
            + (f"{approval['role']} @ {approval['ts']}" if approval else "NOT APPROVED") + "</p>"
            f"<img src='data:image/png;base64,{png_b64(rgb)}'/>"
            + table +
            "<p class='meta'><b>Rules:</b><br>" + "<br>".join(res["rules"]) + "</p>"
            "<p class='meta'><b>Disclaimer:</b> synthetic demonstration data, estimated values, "
            "k=2 uncertainty. Not for production acceptance. Human oversight required.</p>"
            "</body></html>")
    return html.encode("utf-8")


# ----------------------------------------------------------------------------- session / callbacks
def init_state() -> None:
    for k, v in DEFAULTS.items():
        st.session_state.setdefault(k, v if not isinstance(v, list) else list(v))
    st.session_state.setdefault("_hist", [])
    st.session_state.setdefault("_captures", [])
    st.session_state.setdefault("_batch_cache", {})
    st.session_state.setdefault("_upload", None)
    st.session_state.setdefault("_upload_res", None)
    st.session_state.setdefault("_approved", None)
    st.session_state.setdefault("_tamper_backup", None)
    st.session_state.setdefault("_toasted", False)
    st.session_state.setdefault("_upl_epoch", 0)
    audit_init()


def read_params() -> dict:
    return {k: st.session_state[k] for k in ANALYSIS_KEYS}


def _reset_hist() -> None:
    st.session_state["_hist"] = []
    st.session_state["frame_idx"] = 0


def cb_preset() -> None:
    name = st.session_state["preset"]
    for k, v in DEFAULTS.items():
        if k in ANALYSIS_KEYS or k == "speed":
            st.session_state[k] = v if not isinstance(v, list) else list(v)
    for k, v in PRESETS.get(name, {}).items():
        st.session_state[k] = v
    audit_log("PRESET", preset=name)
    st.toast(f"Preset applied: {name}", icon="🎛️")


def cb_reset() -> None:
    for k, v in DEFAULTS.items():
        st.session_state[k] = v if not isinstance(v, list) else list(v)
    st.session_state["_hist"] = []
    st.session_state["_captures"] = []
    st.session_state["_upload"] = None
    st.session_state["_upload_res"] = None
    st.session_state["_approved"] = None
    st.session_state["_tamper_backup"] = None
    st.session_state["frame_idx"] = 0
    st.session_state["_upl_epoch"] = st.session_state.get("_upl_epoch", 0) + 1
    compute_frame.clear()
    audit_log("RESET", note="Full session reset to factory defaults")
    st.toast("Session reset — demo lot reloaded", icon="♻️")


def cb_randomize() -> None:
    st.session_state["seed"] = random.randint(1, 99999)
    _reset_hist()
    audit_log("RANDOMIZE", seed=st.session_state["seed"])


def cb_scenario() -> None:
    _reset_hist()
    audit_log("SCENARIO", scenario=st.session_state["scenario"])


def cb_seed() -> None:
    _reset_hist()
    audit_log("SEED", seed=st.session_state["seed"])


def cb_role() -> None:
    audit_log("ROLE", role=st.session_state["role"])


def cb_clear_upload() -> None:
    st.session_state["_upload"] = None
    st.session_state["_upload_res"] = None
    st.session_state["_upl_sig"] = None
    st.session_state["_upl_epoch"] = st.session_state.get("_upl_epoch", 0) + 1
    audit_log("UPLOAD_CLEARED")


def sanitize_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", os.path.basename(name))[:80]


def _upl_key() -> str:
    return f"upl_{st.session_state.get('_upl_epoch', 0)}"


def handle_upload() -> None:
    up = st.session_state.get(_upl_key())
    if up is None:
        st.session_state["_upl_sig"] = None
        return
    sig = (up.name, up.size)
    if st.session_state.get("_upl_sig") == sig:
        return
    st.session_state["_upl_sig"] = sig
    try:
        if up.size > CONFIG["upload_max_mb"] * 1024 * 1024:
            raise InvalidImageError(f"File exceeds {CONFIG['upload_max_mb']} MB limit.")
        raw = up.getvalue()
        arr = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
        if arr is None:
            raise InvalidImageError("Could not decode image — use PNG / JPG / BMP / TIFF.")
        if max(arr.shape) > CONFIG["upload_max_px"]:
            scale = CONFIG["upload_max_px"] / max(arr.shape)
            arr = cv2.resize(arr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if min(arr.shape) < 64:
            raise InvalidImageError("Image too small (min 64 px).")
        name = sanitize_name(up.name)
        st.session_state["_upload"] = dict(img=arr, name=name, sha=sha_short(raw))
        st.session_state["_upload_res"] = None
        audit_log("UPLOAD", name=name, sha=sha_short(raw))
        st.toast(f"Specimen loaded: {name}", icon="📥")
    except MicroGaugeError as e:
        st.session_state["_upload"] = None
        st.session_state["_upload_res"] = None
        st.session_state["_upl_err"] = str(e)
    except Exception:
        st.session_state["_upload"] = None
        st.session_state["_upload_res"] = None
        st.session_state["_upl_err"] = "Unexpected file problem — the image was rejected safely."


# ----------------------------------------------------------------------------- sidebar
def sidebar() -> dict:
    with st.sidebar:
        st.markdown('<div class="sb-brand">🔬 MICROGAUGE</div>'
                    f'<div style="font-family:Consolas,monospace;font-size:10.5px;color:#8fa3b8">'
                    f'VISION AI · v{VERSION} · CPU · OFFLINE</div>', unsafe_allow_html=True)
        st.markdown('<div class="sb-h">Presets & session</div>', unsafe_allow_html=True)
        st.selectbox("Parameter preset", list(PRESETS.keys()), key="preset",
                     on_change=cb_preset, help="One-click parameter sets. Applied instantly.")
        c1, c2 = st.columns(2)
        c1.button("♻️ Reset all", on_click=cb_reset, use_container_width=True,
                  help="Factory defaults, clear captures, reload demo lot.")
        c2.button("🎲 Randomize", on_click=cb_randomize, use_container_width=True,
                  help="New random specimen seed.")
        st.markdown('<div class="sb-h">Specimen · demo mode</div>', unsafe_allow_html=True)
        st.selectbox("Scenario", SCEN_LABELS, key="scenario", on_change=cb_scenario,
                     help="Synthetic specimen + injected condition. Each has a ground-truth expectation.")
        st.number_input("Specimen seed", 1, 99999, key="seed", step=1, on_change=cb_seed,
                        help="Same seed → identical pixels (deterministic generator).")
        st.markdown('<div class="sb-h">Calibration · Rule 1</div>', unsafe_allow_html=True)
        st.selectbox("Calibration source", ["Auto · scale bar", "Manual µm/px", "None (unsafe)"],
                     key="cal_mode", help="µm values are ONLY released through a valid calibration.")
        st.slider("Scale-bar nominal length (µm)", 50, 500, key="bar_um", step=10,
                  help="The length printed on the physical bar. A wrong value miscalibrates everything — try it.")
        st.number_input("Manual µm per pixel", 0.05, 20.0, key="manual_upp", step=0.01,
                        format="%.3f", help="Used when source = Manual. Traceability not verified.")
        st.markdown('<div class="sb-h">Optics · preprocessing</div>', unsafe_allow_html=True)
        st.slider("Denoise σ (px)", 0.0, 2.5, key="denoise", step=0.1,
                  help="Gaussian pre-smoothing before CLAHE.")
        st.slider("CLAHE clip limit", 1.0, 4.0, key="clahe", step=0.1,
                  help="Contrast-limited adaptive histogram equalization.")
        st.toggle("Flat-field illumination correction", key="illum",
                  help="Fit a quadratic shading model on background and divide it out.")
        st.slider("Edge enhance (unsharp)", 0.0, 1.0, key="enhance", step=0.05,
                  help="Unsharp masking strength on the segmentation image.")
        st.markdown('<div class="sb-h">Segmentation engine</div>', unsafe_allow_html=True)
        st.selectbox("Engine", ["Classical CV (Level 1)", "U-Net neural (Level 2)"], key="engine",
                     help="U-Net slot falls back to classical automatically when weights are absent — with a visible notice.")
        st.slider("Threshold offset", -40, 40, key="thr_off", step=1,
                  help="Shift the Otsu threshold. Watch contours react live.")
        st.slider("Min hole area (px)", 20, 600, key="min_area", step=10,
                  help="Reject dust and specks below this contour area.")
        st.slider("Morphology kernel", 0, 5, key="morph", step=1,
                  help="Open+close ellipse radius; cleans mask boundaries.")
        st.markdown('<div class="sb-h">Measurement</div>', unsafe_allow_html=True)
        st.toggle("Subpixel contour localization", key="subpix",
                  help="Parabolic gradient-peak interpolation along edge normals (~0.1 px).")
        st.selectbox("Circle fit", ["Trimmed least-squares (robust)", "Least-squares (Kåsa)"],
                     key="fit_method", help="Trimmed fit rejects burr/dust outliers at 2.5σ.")
        st.markdown('<div class="sb-h">Tolerance evaluation</div>', unsafe_allow_html=True)
        st.number_input("Nominal outer Ø (µm)", 100.0, 800.0, key="nom_od", step=1.0)
        st.number_input("Nominal bore Ø (µm)", 20.0, 500.0, key="nom_hole", step=1.0)
        st.number_input("Nominal bolt Ø (µm)", 5.0, 200.0, key="nom_bolt", step=1.0)
        st.slider("Tolerance ± (µm)", 2.0, 30.0, key="tol", step=1.0,
                  help="Roundness & bolt tolerance = half of this value.")
        st.toggle("Guard-band acceptance", key="guard",
                  help="Accept only if |dev| + U(k=2) ≤ tol — uncertainty-aware pass/fail.")
        st.markdown('<div class="sb-h">Live simulation</div>', unsafe_allow_html=True)
        st.selectbox("Feed rate", list(SPEEDS.keys()), key="speed",
                     help="Auto-refresh interval of the live microscope feed.")
        st.markdown('<div class="sb-h">Governance</div>', unsafe_allow_html=True)
        st.selectbox("Operator role", ["viewer", "analyst", "approver", "admin"], key="role",
                     on_change=cb_role, help="Approvals need approver; tamper demo needs admin. Enforced in the service layer.")
        st.markdown('<div class="sb-not"><b>THIS SYSTEM WILL NOT:</b><br>'
                    '· report µm without calibration<br>'
                    '· accept parts autonomously<br>'
                    '· use real personal / patient data<br>'
                    '· replace human approval<br>'
                    '· claim accuracy on real optics<br>(synthetic demo only)</div>',
                    unsafe_allow_html=True)
    return read_params()


# ----------------------------------------------------------------------------- live fragment
def _live_feed_body() -> None:
    p = read_params()
    upload = st.session_state.get("_upload")
    layers = st.multiselect("Evidence layers", LAYER_OPTIONS, key="layers",
                            help="Toggle overlay evidence drawn from the actual pipeline result.")
    c1, c2, c3 = st.columns([1, 1, 3])
    if c1.button("⏭ Step frame", key="btn_step", help="Advance one simulated frame (works while paused)."):
        st.session_state["frame_idx"] += 1
    if c2.button("📸 Capture", key="btn_cap", help="Freeze this frame's measurements into the report captures list."):
        res = st.session_state.get("_last_res")
        if res:
            f = res["geom"]["feats"]
            st.session_state["_captures"].append(dict(
                id=res["spec_id"], ts=now_iso(), scenario=SCENARIOS[st.session_state["scenario"]]["code"],
                od=f["Outer Ø"]["value"], hole=f["Bore Ø"]["value"],
                verdict=res["verdict"], upp=res["cal"]["upp"] if res["cal"] else None))
            audit_log("CAPTURE", specimen=res["spec_id"], verdict=res["verdict"])
            st.toast("Frame captured → Reports & Audit", icon="📸")
            st.rerun()
    live = bool(st.session_state["live"]) and upload is None
    if upload is not None:
        res = st.session_state.get("_upload_res")
        if res is None:
            st.error("Upload analysis unavailable — return to the demo specimen.")
            return
        paused = True
    else:
        if live:
            st.session_state["frame_idx"] += 1
        idx = st.session_state["frame_idx"]
        try:
            res = compute_frame(st.session_state["scenario"], int(st.session_state["seed"]),
                                idx, params_hash(p), p)
        except MicroGaugeError as e:
            st.error("⚠️ Pipeline paused safely: " + str(e))
            return
        paused = not live
        if live:
            od = res["geom"]["feats"]["Outer Ø"]["value"]
            ho = res["geom"]["feats"]["Bore Ø"]["value"]
            if od is not None:
                hist = st.session_state["_hist"]
                if not hist or hist[-1][0] != idx:
                    hist.append((idx, od, ho if ho is not None else 0.0, res["verdict"]))
                    del hist[:-60]
    st.session_state["_last_res"] = res
    rgb = build_overlay(res, layers)
    raw_rgb = cv2.cvtColor(res["img"], cv2.COLOR_GRAY2RGB)
    iv = SPEEDS[st.session_state["speed"]]
    hud = (f"FIELD {res['img'].shape[0] * (res['cal']['upp'] if res['cal'] else CONFIG['upp_demo']):.0f} µm · "
           f"OBJ 20× · {res['total_ms']:.0f} ms · T+{st.session_state['frame_idx'] * iv:.1f}s · SIM")
    badge = ("HOLD" if paused else "LIVE") + f" · {iv:.2f}s"
    ret = "Reticle & grid" in layers
    col1, col2 = st.columns(2, gap="small")
    with col1:
        st.markdown(feed_html(raw_rgb, "ORIGINAL · SENSOR FRAME", "RAW · 8-BIT MONO", live, paused,
                              ret, badge), unsafe_allow_html=True)
    with col2:
        st.markdown(feed_html(rgb, "ANNOTATED · EVIDENCE OVERLAY", hud, live, paused, ret, badge),
                    unsafe_allow_html=True)
    st.markdown('<div class="legend">'
                f'<span><span class="sw" style="background:{C["cyan"]}"></span>outer contour</span>'
                f'<span><span class="sw" style="background:{C["green"]}"></span>bore contour</span>'
                f'<span><span class="sw" style="background:{C["violet"]}"></span>bolt holes</span>'
                f'<span><span class="sw" style="background:{C["magenta"]}"></span>subpixel points</span>'
                f'<span><span class="sw" style="background:{C["red"]}"></span>defect zone</span>'
                f'<span><span class="sw" style="background:{C["amber"]}"></span>scale-bar lock</span>'
                '<span>┅ white dash = fitted circle</span></div>', unsafe_allow_html=True)
    if res.get("engine_note"):
        st.warning("🧠 " + res["engine_note"])
    if res["rule1_msg"]:
        st.error("🛑 " + res["rule1_msg"])
    st.markdown(readouts_html(res), unsafe_allow_html=True)
    if upload is None:
        cA, cB = st.columns([2, 1], gap="small")
        with cA:
            st.plotly_chart(spark_fig(st.session_state["_hist"], p), use_container_width=True,
                            config={"displayModeBar": False}, key="spark")
        with cB:
            v = res["verdict"]
            st.markdown(f'<div class="panel cy"><h4>Frame evidence</h4><ul>'
                        f'<li>Specimen <b>{res["spec_id"]}</b></li>'
                        f'<li>Edge width {res["edge_width"]:.1f}px</li>'
                        f'<li>Rejected pts {res["geom"]["rejected"]}</li>'
                        f'<li>Engine {res["engine"].split(" (")[0]}</li>'
                        f'<li>Verdict <b style="color:{STATUS_COLOR[v]}">{v}</b></li>'
                        f'<li>Label {res["label"]} · v{res["version"]}</li></ul></div>',
                        unsafe_allow_html=True)
    with st.expander("🔎 Stage evidence · rules fired · warnings", expanded=False):
        sdf = pd.DataFrame([{"Stage": f"{i + 1:02d} {s['name']}", "Status": s["status"],
                             "Conf": f"{s['conf']:.0%}", "ms": round(s["ms"], 1),
                             "Evidence": s["evidence"],
                             "Warnings": " · ".join(s["warnings"]) or "—"}
                            for i, s in enumerate(res["stages"])])
        st.dataframe(sdf, use_container_width=True, hide_index=True, height=290)
        st.code("\n".join(res["rules"]), language="text")
        st.caption(f"params hash {res['pkey']} · image sha {res['sha']} · {res['ts']}")


def render_live_feed() -> None:
    upload = st.session_state.get("_upload")
    live = bool(st.session_state["live"]) and upload is None
    iv = SPEEDS[st.session_state["speed"]] if live else None
    if hasattr(st, "fragment"):
        try:
            st.fragment(run_every=iv)(_live_feed_body)()
            return
        except TypeError:
            pass
    _live_feed_body()
    st.info("Auto-refresh needs a newer Streamlit — use ⏭ Step frame to advance the simulation.")


# ----------------------------------------------------------------------------- pages
def page_inspector() -> None:
    with st.expander("📥 Load your own micrograph (optional — demo runs without hardware)", expanded=False):
        st.file_uploader("PNG / JPG / BMP / TIFF · ≤ 8 MB · never executed, only decoded",
                         type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"], key=_upl_key(),
                         help="Your image is validated, size-capped and analyzed locally. Nothing leaves this machine.")
        if st.session_state.get("_upl_err"):
            st.error("⚠️ " + st.session_state["_upl_err"])
            st.session_state["_upl_err"] = None
        if st.session_state.get("_upload"):
            st.success(f"User specimen active: {st.session_state['_upload']['name']} — live drift paused. "
                       "Auto scale-bar detection will likely fail on foreign images: switch calibration to "
                       "Manual µm/px in the sidebar to release metric values (Rule 1).")
            st.button("↩ Return to synthetic demo", on_click=cb_clear_upload)
    render_live_feed()


def page_measurements(res: dict) -> None:
    st.markdown("#### 📐 Measurement table — current specimen")
    st.caption(f"Snapshot of {res['spec_id']} · sortable columns · U = expanded uncertainty (k=2) · "
               "any control change or ⟳ sync refreshes to the live frame.")
    if st.button("⟳ Sync to live frame", key="sync_meas"):
        st.rerun()
    if res["rule1_msg"]:
        st.error("🛑 " + res["rule1_msg"])
    st.dataframe(rows_dataframe(res), use_container_width=True, hide_index=True, height=252)
    if res["metric_ok"]:
        fig = go.Figure()
        names, devs, us, stats, tolL = [], [], [], [], []
        for i, r in enumerate(res["rows"]):
            if r["dev"] is None:
                continue
            names.append(r["feature"]); devs.append(r["dev"]); us.append(r["u"])
            stats.append(r["status"]); tolL.append(r["tol"])
            fig.add_shape(type="rect", x0=-r["tol"], x1=r["tol"], y0=i - 0.30, y1=i + 0.30,
                          fillcolor=C["green"], opacity=0.12, line_width=0)
            fig.add_shape(type="line", x0=0, x1=r["dev"], y0=i, y1=i,
                          line=dict(color=STATUS_COLOR[r["status"]], width=5))
        fig.add_trace(go.Scatter(x=devs, y=list(range(len(devs))), mode="markers+text",
                                 marker=dict(color=[STATUS_COLOR[s] for s in stats], size=11,
                                             symbol="diamond"),
                                 error_x=dict(type="data", array=us, color="#8fa3b8", thickness=1.5),
                                 text=[f"{d:+.1f}" for d in devs], textposition="middle right",
                                 textfont=dict(color="#e8f2fa", size=11), name="deviation ±U"))
        fig.update_yaxes(tickvals=list(range(len(names))), ticktext=names)
        fig.update_xaxes(title="Deviation from nominal (µm) · green band = tolerance")
        fig.add_vline(x=0, line_color=C["green"], line_dash="dot")
        st.plotly_chart(style_fig(fig, 260, "Tolerance bullet chart — deviation vs acceptance band"),
                        use_container_width=True, config=PLOT_CFG, key="bullet")
    c1, c2 = st.columns(2)
    c1.download_button("⬇ Measurements CSV", rows_dataframe(res).to_csv(index=False).encode(),
                       f"microgauge_{res['spec_id']}.csv", "text/csv", use_container_width=True,
                       on_click=lambda: audit_log("EXPORT", kind="csv", specimen=res["spec_id"]))
    c2.download_button("⬇ Full result JSON (evidence + stages)", result_json(res),
                       f"microgauge_{res['spec_id']}.json", "application/json",
                       use_container_width=True,
                       on_click=lambda: audit_log("EXPORT", kind="json", specimen=res["spec_id"]))


def batch_charts(df: pd.DataFrame, p: dict) -> None:
    nom, tol = p["nom_od"], p["tol"]
    od = df["od"].astype(float)
    mu, sd = float(od.mean()), float(od.std() or 1e-6)
    fig = go.Figure()
    xs = list(range(len(df)))
    okmask = df["verdict"] == "PASS"
    fig.add_trace(go.Scatter(x=xs, y=od, mode="lines", line=dict(color=C["cyan"], width=1.5),
                             name="OD measured"))
    fig.add_trace(go.Scatter(x=[i for i in xs if okmask.iloc[i]], y=od[okmask], mode="markers",
                             marker=dict(color=C["cyan"], size=7), name="PASS"))
    bad = df[~okmask]
    fig.add_trace(go.Scatter(x=bad.index.tolist(), y=bad["od"], mode="markers",
                             marker=dict(color=[STATUS_COLOR[v] for v in bad["verdict"]],
                                         symbol="x", size=11, line_width=2), name="REVIEW / FAIL"))
    for y, lab, col, dash in [(mu, "CL", C["green"], "dash"),
                              (mu + 3 * sd, "UCL", C["amber"], "dash"),
                              (mu - 3 * sd, "LCL", C["amber"], "dash"),
                              (nom + tol, "USL", C["red"], "dashdot"),
                              (nom - tol, "LSL", C["red"], "dashdot")]:
        fig.add_hline(y=y, line_color=col, line_dash=dash, line_width=1.2,
                      annotation_text=lab, annotation_font_color=col,
                      annotation_position="top left")
    fig.update_xaxes(title="specimen #")
    fig.update_yaxes(title="Outer Ø (µm)")
    st.plotly_chart(style_fig(fig, 320, "Individuals control chart — outer Ø (±3σ limits vs spec limits)"),
                    use_container_width=True, config=PLOT_CFG, key="cc")
    c1, c2 = st.columns(2)
    with c1:
        h = go.Figure()
        h.add_vrect(x0=nom - tol, x1=nom + tol, fillcolor=C["green"], opacity=0.10, line_width=0,
                    annotation_text="TOL BAND", annotation_font_color=C["green"])
        h.add_trace(go.Histogram(x=od, nbinsx=18, marker_color=C["cyan"],
                                 marker_line_color=C["teal"], marker_line_width=1, name="lot OD"))
        h.add_vline(x=nom, line_color=C["green"], line_dash="dot",
                    annotation_text="nominal", annotation_font_color=C["green"])
        h.update_xaxes(title="Outer Ø (µm)")
        st.plotly_chart(style_fig(h, 280, "Distribution vs tolerance band"),
                        use_container_width=True, config=PLOT_CFG, key="hist")
    with c2:
        t = go.Figure()
        t.add_trace(go.Scatter(x=xs, y=df["hole"], mode="lines+markers",
                               line=dict(color=C["violet"], width=1.5),
                               marker=dict(size=5), name="bore Ø"))
        t.add_hline(y=p["nom_hole"], line_color=C["green"], line_dash="dot",
                    annotation_text="nominal", annotation_font_color=C["green"])
        t.add_hrect(y0=p["nom_hole"] - tol, y1=p["nom_hole"] + tol,
                    fillcolor=C["green"], opacity=0.07, line_width=0)
        t.update_xaxes(title="specimen #")
        t.update_yaxes(title="Bore Ø (µm)")
        st.plotly_chart(style_fig(t, 280, "Bore Ø trend — process drift watch"),
                        use_container_width=True, config=PLOT_CFG, key="trend")


def page_batch(p: dict) -> None:
    st.markdown("#### 📊 Batch analytics — synthetic production lot")
    c1, c2, c3, c4, c5 = st.columns([1.2, 1.2, 1, 1, 1.2])
    n = c1.slider("Lot size", 12, 48, 24, step=4, key="lot_n", help="Specimens in the simulated lot.")
    lot_seed = c2.number_input("Lot seed", 1, 9999, 11, key="lot_seed")
    drift = c3.toggle("Process drift", True, key="lot_drift", help="+10 µm ramp across the lot.")
    defects = c4.toggle("Inject defects", True, key="lot_def", help="3 known out-of-tolerance specimens.")
    rerun = c5.button("🔁 Regenerate lot", use_container_width=True)
    key = f"{params_hash(p)}|{n}|{lot_seed}|{drift}|{defects}"
    cache = st.session_state["_batch_cache"]
    if rerun or key not in cache:
        cache.clear()
        with st.spinner(""):
            cache[key] = run_batch(int(n), int(lot_seed), bool(drift), bool(defects), p)
        audit_log("BATCH", n=n, seed=lot_seed)
    res_list = cache[key]
    df = pd.DataFrame(res_list)
    yield_pct = float((df["verdict"] == "PASS").mean())
    cdf = df.dropna(subset=["od"]).reset_index(drop=True)

    def ev(lab, val, ok):
        cls = "ok" if ok else "bad"
        return f'<span class="evalchip {cls}">{lab}<br><b>{val}</b></span>'

    if len(cdf):
        decided = cdf[cdf["verdict"].isin(["PASS", "FAIL"])]
        acc = float((decided["verdict"].eq("PASS") == decided["truth_pass"]).mean()) if len(decided) else 0.0
        coverage = len(decided) / len(cdf)
        tp = cdf[cdf["truth_pass"]]
        fpr = float((tp["verdict"] == "FAIL").mean()) if len(tp) else 0.0
        errs = cdf["err"].to_numpy()
        mae = float(errs.mean())
        rng = np.random.default_rng(CONFIG["seed_bootstrap"])
        boots = np.array([errs[rng.integers(0, len(errs), len(errs))].mean() for _ in range(500)])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        od = cdf["od"].astype(float)
        cpk = min(p["nom_od"] + p["tol"] - od.mean(), od.mean() - (p["nom_od"] - p["tol"])) / (3 * (od.std() or 1e-6))
        st.markdown(
            ev(f"MAE vs truth (target ≤ {CONFIG['accept_mae_um']:.0f} µm)",
               f"{mae:.2f} µm [{lo:.2f}–{hi:.2f}]", mae <= CONFIG["accept_mae_um"]) +
            ev(f"Verdict accuracy (≥ {CONFIG['accept_accuracy']:.0%})", f"{acc:.0%}", acc >= CONFIG["accept_accuracy"]) +
            ev(f"False-FAIL rate (≤ {CONFIG['accept_fpr']:.0%})", f"{fpr:.0%}", fpr <= CONFIG["accept_fpr"]) +
            ev("Coverage (decided / total)", f"{coverage:.0%}", True) +
            ev("Cpk (outer Ø)", f"{cpk:.2f}", cpk >= 1.0) +
            ev("Lot yield", f"{yield_pct:.0%}", True), unsafe_allow_html=True)
        st.caption("Locked synthetic evaluation · bootstrap 95% CI (500 resamples, seed 42) · "
                   "REVIEW verdicts abstain and are excluded from accuracy, reported as coverage. "
                   "Synthetic-only — no real-world accuracy claim.")
        batch_charts(cdf, p)
    else:
        st.error("🛑 RULE 1 — this lot has no valid calibration. Metric analytics (MAE, Cpk, control "
                 "charts) are withheld and every verdict is UNVERIFIED. Restore calibration in the sidebar.")
    cA, cB = st.columns([1, 2])
    with cA:
        vcounts = df["verdict"].value_counts()
        donut = go.Figure(go.Pie(labels=vcounts.index.tolist(), values=vcounts.values.tolist(),
                                 hole=0.62, marker=dict(colors=[STATUS_COLOR[v] for v in vcounts.index]),
                                 textinfo="label+value"))
        donut.add_annotation(text=f"{yield_pct:.0%}<br>yield", showarrow=False,
                             font=dict(size=18, color="#e8f2fa"))
        st.plotly_chart(style_fig(donut, 280, "Verdict mix"), use_container_width=True,
                        config=PLOT_CFG, key="donut")
    with cB:
        if len(cdf):
            worst = cdf.sort_values("err", ascending=False).head(5)[
                ["id", "scen", "od", "od_true", "err", "verdict"]].rename(columns={
                "id": "Specimen", "scen": "Scenario", "od": "OD meas (µm)",
                "od_true": "OD truth (µm)", "err": "|error| (µm)", "verdict": "Verdict"})
            st.markdown("**Worst-5 localization errors** (error analysis feed)")
            st.dataframe(worst.round(2), use_container_width=True, hide_index=True, height=210)
        else:
            st.caption("Localization-error analysis requires calibration.")
    show = df[["id", "scen", "od", "od_u", "hole", "round_", "od_true", "verdict", "truth_pass", "ms"]].rename(
        columns={"id": "Specimen", "scen": "Scenario", "od": "OD (µm)", "od_u": "±U", "hole": "Bore (µm)",
                 "round_": "TIR (µm)", "od_true": "OD truth", "verdict": "Verdict",
                 "truth_pass": "Truth pass", "ms": "ms"})
    st.dataframe(show.round(2), use_container_width=True, hide_index=True, height=300)
    st.download_button("⬇ Batch CSV (measurements + ground truth)", show.to_csv(index=False).encode(),
                       f"microgauge_lot{lot_seed}.csv", "text/csv",
                       on_click=lambda: audit_log("EXPORT", kind="batch_csv", seed=int(lot_seed)))


def page_reports(res: dict) -> None:
    st.markdown("#### 📄 Reports & audit")
    role = st.session_state["role"]
    approval = st.session_state.get("_approved")
    rgb = build_overlay(res, ["Contours", "Fit circles", "Scale-bar lock", "Defect zones"])
    c1, c2 = st.columns([1.5, 1], gap="medium")
    with c1:
        v = res["verdict"]
        caltxt = (f"{res['cal']['upp']:.4f} µm/px ±{res['cal']['u_rel'] * 100:.2f}% · {res['cal']['source']}"
                  if res["cal"] else "NONE — RULE 1 active (pixel units only)")
        st.markdown(
            f'<div class="rpt"><div class="stamp {v.lower()}">{v}<small>{res["label"]}</small></div>'
            f'<h3>INSPECTION REPORT · {res["spec_id"]}</h3>'
            f'<div class="meta">v{res["version"]} · {res["ts"]} · {res["engine"]}<br>'
            f'Calibration: {caltxt}<br>Image sha {res["sha"]} · params {res["pkey"]} · '
            f'{res["total_ms"]:.0f} ms<br>Human approval: '
            + (f'<b style="color:#6ee7b7">{approval["role"]} @ {approval["ts"]}</b>'
               if approval else '<b style="color:#fde68a">NOT APPROVED — oversight required</b>')
            + '</div></div>', unsafe_allow_html=True)
        st.dataframe(rows_dataframe(res), use_container_width=True, hide_index=True, height=230)
        if role in ("approver", "admin"):
            if st.button("🖊 Approve this report (human oversight)", type="primary"):
                st.session_state["_approved"] = dict(role=role, ts=now_iso(), specimen=res["spec_id"])
                audit_log("APPROVE", specimen=res["spec_id"], role=role, verdict=v)
                st.toast("Report approved and hash-chained.", icon="🖊")
                st.rerun()
        else:
            st.button("🖊 Approve this report", disabled=True,
                      help="Role gate: switch to approver or admin in the sidebar. Enforced here, not just hidden.")
            st.caption("🔒 Approval requires the approver role — enforced in the service layer.")
    with c2:
        st.markdown("**Export — every artifact carries evidence, confidence, version & label**")
        pdf = build_pdf(res, rgb, approval)
        if pdf:
            st.download_button("⬇ PDF report (printable)", pdf, f"microgauge_{res['spec_id']}.pdf",
                               "application/pdf", use_container_width=True,
                               on_click=lambda: audit_log("EXPORT", kind="pdf", specimen=res["spec_id"]))
        else:
            st.button("⬇ PDF report", disabled=True, help="reportlab missing — pip install -r requirements.txt")
        st.download_button("⬇ Printable HTML report", html_report(res, rgb, approval),
                           f"microgauge_{res['spec_id']}.html", "text/html", use_container_width=True,
                           on_click=lambda: audit_log("EXPORT", kind="html", specimen=res["spec_id"]))
        st.download_button("⬇ Result JSON", result_json(res), f"microgauge_{res['spec_id']}.json",
                           "application/json", use_container_width=True,
                           on_click=lambda: audit_log("EXPORT", kind="json", specimen=res["spec_id"]))
        st.download_button("⬇ Measurements CSV", rows_dataframe(res).to_csv(index=False).encode(),
                           f"microgauge_{res['spec_id']}.csv", "text/csv", use_container_width=True,
                           on_click=lambda: audit_log("EXPORT", kind="csv", specimen=res["spec_id"]))
        caps = st.session_state["_captures"]
        st.markdown(f"**📸 Captured frames ({len(caps)})**")
        if caps:
            cdf = pd.DataFrame(caps)
            st.dataframe(cdf, use_container_width=True, hide_index=True, height=150)
            st.download_button("⬇ Captures CSV", cdf.to_csv(index=False).encode(),
                               "microgauge_captures.csv", "text/csv", use_container_width=True)
        else:
            st.caption("No captures yet — press 📸 Capture on the live feed to freeze frames here.")
    st.markdown("---")
    st.markdown("**🔗 Append-only audit log — SHA-256 hash chain**")
    chain = st.session_state.get("_audit", [])
    adf = pd.DataFrame([{"#": e["seq"], "time": e["ts"], "event": e["event"],
                         "hash": e["hash"][:14] + "…", "prev": e["prev"][:10] + "…"}
                        for e in chain[-12:]])
    cA, cB, cC, cD = st.columns([1, 1, 1, 2])
    if cA.button("✅ Verify chain", use_container_width=True):
        ok, seq, msg = audit_verify()
        if ok:
            st.success(msg)
            audit_log("VERIFY", result="ok")
        else:
            st.error(f"🚨 TAMPER DETECTED — {msg}")
    if role == "admin":
        if cB.button("🧪 Simulate tampering", use_container_width=True,
                     help="Admin demo: mutate one entry without rehashing, then Verify to see detection."):
            if len(chain) > 3 and st.session_state["_tamper_backup"] is None:
                st.session_state["_tamper_backup"] = json.dumps(chain, default=str)
                chain[len(chain) // 2]["payload"]["injected"] = "malicious edit"
                st.warning("Entry mutated. Press ✅ Verify chain — the break will be pinpointed.")
        if st.session_state["_tamper_backup"] is not None:
            if cC.button("🩹 Restore chain", use_container_width=True):
                st.session_state["_audit"] = json.loads(st.session_state["_tamper_backup"])
                st.session_state["_tamper_backup"] = None
                audit_log("RESTORE", note="Chain restored from pre-tamper backup")
                st.rerun()
    else:
        cB.button("🧪 Simulate tampering", disabled=True, help="Admin role required.", use_container_width=True)
    cD.caption(f"{len(chain)} entries · every run, export, approval and role change is chained. "
               "Viewer/analyst cannot alter history; verification recomputes every link.")
    st.dataframe(adf, use_container_width=True, hide_index=True, height=260)


def page_safety() -> None:
    st.markdown("#### 🛡️ Safety, governance & limits")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="panel red"><h4>What this system will NOT do</h4><ul>'
                    '<li><b>Rule 1:</b> report physical µm values without valid calibration — enforced by '
                    '<code>require_calibration()</code>; refusal path returns pixel units + banner.</li>'
                    '<li><b>Rule 2:</b> require microscope hardware — demo mode is fully synthetic, offline, CPU-only.</li>'
                    '<li>Accept or reject production parts autonomously — every verdict needs human approval.</li>'
                    '<li>Process real personal, patient or proprietary data — synthetic specimens only.</li>'
                    '<li>Claim real-world accuracy: results are validated on synthetic ground truth only.</li>'
                    '<li>Measure depth, roughness or 3-D form — single 2-D projection only.</li>'
                    '</ul></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="panel green"><h4>What it does — with evidence</h4><ul>'
                    '<li>Scale-bar calibration with subpixel endpoints, occlusion bridging & uncertainty.</li>'
                    '<li>Flat-field illumination correction with non-uniformity reporting.</li>'
                    '<li>Subpixel contour localization + robust circle fitting (Kåsa / trimmed).</li>'
                    '<li>Guard-band tolerance pass/fail with an explicit REVIEW (abstain) route.</li>'
                    '<li>Every output: status, confidence, evidence, timing, pipeline version, '
                    'SIMULATED / ESTIMATED label.</li>'
                    '<li>Hash-chained audit log, role gates, CSV / JSON / PDF / print exports.</li>'
                    '</ul></div>', unsafe_allow_html=True)
    st.markdown("**Output labels** — "
                f'<span class="chip warn"><span class="dot"></span>SIMULATED · synthetic specimen</span> '
                f'<span class="chip vi"><span class="dot"></span>ESTIMATED · user image, measured</span> '
                f'<span class="chip ok"><span class="dot"></span>VERIFIED · calibrated + human-approved</span>',
                unsafe_allow_html=True)
    st.markdown("**Scenario manifest (ground truth expectations)**")
    mdf = pd.DataFrame([{"Scenario": k, "Code": v["code"], "Expected outcome": v["expect"]}
                        for k, v in SCENARIOS.items()])
    st.dataframe(mdf, use_container_width=True, hide_index=True, height=330)
    c3, c4 = st.columns(2)
    with c3:
        st.markdown('<div class="panel cy"><h4>Model registry</h4><ul>'
                    '<li><b>classical-cv v1.4.3</b> — Otsu + morphology + hierarchy contours, subpixel gradient-peak '
                    'localization, trimmed Kåsa fit. Input: uint8 gray ≤ 4096 px. Trained: none (deterministic rules). '
                    'Limitation: bright-part-on-dark-field scenes.</li>'
                    '<li><b>unet-micro (slot)</b> — weights not bundled → Level-3 automatic fallback to classical, '
                    'with visible notice. No silent degradation.</li>'
                    '<li>Confidence routes: guard band + conf &lt; 60% → REVIEW (abstain). Coverage vs accuracy '
                    'reported on Batch Analytics.</li></ul></div>', unsafe_allow_html=True)
    with c4:
        st.markdown('<div class="panel cy"><h4>Known limits & oversight</h4><ul>'
                    '<li>Domain gap: synthetic → real optics untested (blur / JPEG / lighting stress included).</li>'
                    '<li>No lens-distortion correction; orthographic projection assumed.</li>'
                    '<li>Defocus &gt; 3.2 px edge width and occluded bars route to human review.</li>'
                    f'<li>Memory ceiling: uploads ≤ {CONFIG["upload_max_mb"]} MB / {CONFIG["upload_max_px"]} px, '
                    '48-frame cache, lots ≤ 48 — safe on an 8 GB laptop, no GPU.</li>'
                    '<li>Oversight flow: analyst inspects evidence → approver signs → admin audits the chain.</li>'
                    f'<li>Acceptance gates: MAE ≤ {CONFIG["accept_mae_um"]:.0f} µm, accuracy ≥ {CONFIG["accept_accuracy"]:.0%}, '
                    f'false-FAIL ≤ {CONFIG["accept_fpr"]:.0%}, latency ≤ {CONFIG["latency_budget_ms"]} ms/item.</li>'
                    '</ul></div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ensure_theme()
    st.set_page_config(page_title="MicroGauge Vision AI", page_icon="🔬", layout="wide",
                       initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    p = sidebar()
    handle_upload()
    current = None
    if st.session_state.get("_upload") is not None:
        up = st.session_state["_upload"]
        try:
            current = analyze(up["img"], p, None, f"USR-{up['sha'][:6].upper()}", "ESTIMATED")
            st.session_state["_upload_res"] = current
        except MicroGaugeError as e:
            st.session_state["_upl_err"] = str(e)
            st.session_state["_upload"] = None
            st.session_state["_upload_res"] = None
            current = None
    if current is None:
        try:
            current = compute_frame(st.session_state["scenario"], int(st.session_state["seed"]),
                                    st.session_state["frame_idx"], params_hash(p), p)
        except MicroGaugeError as e:
            st.error("⚠️ " + str(e) + " — adjust the sidebar parameters or press ♻️ Reset all.")
            st.stop()
    cal = current["cal"]
    cal_chip = (f'<span class="chip ok"><span class="dot"></span>CAL LOCKED {cal["upp"]:.3f} µm/px</span>'
                if cal else '<span class="chip fail"><span class="dot"></span>CAL NONE · RULE 1 ACTIVE</span>')
    data_chip = ('<span class="chip vi"><span class="dot"></span>USER IMAGE · ESTIMATED</span>'
                 if st.session_state.get("_upload") else
                 '<span class="chip warn"><span class="dot"></span>SIMULATED DATA · DEMO MODE</span>')
    lat_cls = "ok" if current["total_ms"] <= CONFIG["latency_budget_ms"] else "warn"
    eng_cls = "vi" if current["engine"].startswith("U-Net") else "cy"
    st.markdown(
        '<div class="mg-hero"><div class="mg-brand">MICROGAUGE <span style="font-weight:300">/</span> VISION AI</div>'
        '<div class="mg-sub">Microscopic precision measurement · OpenCV · subpixel contours · geometric fitting</div>'
        f'<div class="mg-chips"><span class="chip cy"><span class="dot"></span>PIPELINE v{VERSION}</span>'
        f'<span class="chip {eng_cls}"><span class="dot"></span>ENGINE {current["engine"].split(" (")[0].upper()}</span>'
        f'{cal_chip}{data_chip}'
        f'<span class="chip {lat_cls}"><span class="dot"></span>{current["total_ms"]:.0f} ms / ITEM</span>'
        f'<span class="chip"><span class="dot"></span>OFFLINE · CPU · NO KEYS</span></div></div>',
        unsafe_allow_html=True)
    nodes = []
    for i, s in enumerate(current["stages"]):
        col = STATUS_COLOR[s["status"]]
        nodes.append(f'<div class="pnode"><div class="pn-idx">STAGE {i + 1:02d}/07</div>'
                     f'<div class="pn-name">{s["name"]}</div>'
                     f'<div class="pn-meta"><span class="dot" style="background:{col};color:{col}"></span>'
                     f'<span style="color:{col}">{s["status"]}</span>'
                     f'<span style="color:#8fa3b8">{s["ms"]:.0f}ms · {s["conf"]:.0%}</span></div></div>')
    st.markdown('<div class="mg-pipe">' + "".join(nodes) + "</div>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1.1, 1.3, 3])
    c1.toggle("🔴 LIVE FEED", key="live",
              disabled=st.session_state.get("_upload") is not None,
              help="Auto-advancing simulated microscope stage: drift, focus breathing, illumination flicker.")
    c2.caption(f"Lot {SCENARIOS[st.session_state['scenario']]['code']} · seed {st.session_state['seed']} · "
               f"role {st.session_state['role']} · frame {st.session_state['frame_idx']}")
    if not st.session_state["_toasted"]:
        st.session_state["_toasted"] = True
        st.toast("Demo lot loaded — live simulation running. Switch scenarios in the sidebar.", icon="🔬")
    tabs = st.tabs(["🔬 Live Inspector", "📐 Measurements", "📊 Batch Analytics",
                    "📄 Reports & Audit", "🛡️ Safety & Limits"])
    with tabs[0]:
        page_inspector()
    with tabs[1]:
        page_measurements(current)
    with tabs[2]:
        page_batch(p)
    with tabs[3]:
        page_reports(current)
    with tabs[4]:
        page_safety()


if __name__ == "__main__":
    main()