"""
Shared infrastructure for the Streamlit application.

Everything the UI displays comes from artefacts on disk:
    models/*.pt                trained weights
    experiments/results.json   every metric, written by ml/evaluate.py
    experiments/benchmarks.json published numbers, written by ml/benchmarks.py

No metric is hardcoded anywhere in the UI. If results.json is missing, the
pages say so plainly instead of showing placeholder numbers.
"""
from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from ml.benchmarks import BENCHMARKS_JSON
from ml.config import (CLASS_NAMES, CLASS_SHORT, CLASSES, MALIGNANT, MODELS_DIR,
                       PRECANCEROUS, RESULTS_JSON)
from ml.palette import (INK, INK_SECOND, PILLS_DARK, PILLS_LIGHT, SERIES,
                        STATUS, UI, UI_DARK, UI_LIGHT)

APP_TITLE = "Pre-Trained Models for Classification of Skin Lesion Images"
APP_TITLE_SHORT = "Pre-Trained Models · Skin Lesions"      # the full title is too long for a browser tab
APP_CAPTION = "HAM10000 · seven classes · BMSCE CSE mini-project"


# ── Page setup ───────────────────────────────────────────────────────────
def setup_page(title: str, icon: str = "🔬") -> None:
    st.set_page_config(page_title=f"{title} · {APP_TITLE_SHORT}", page_icon=icon,
                       layout="wide", initial_sidebar_state="expanded")
    _inject_css()


def _resolved_theme_type() -> str | None:
    """'light', 'dark', or None if Streamlit cannot tell.

    st.context.theme.type reflects whatever theme is ACTUALLY active, however
    it was set — a .streamlit/config.toml default, the visitor's OS/browser
    preference, or a manual toggle in Streamlit's own Settings menu — so this
    is the one source of truth that covers every way "dark mode" can happen,
    rather than guessing from any single one of them.
    """
    try:
        return st.context.theme.type
    except Exception:
        return None


def _css_vars(ui: dict, pills: dict) -> str:
    """CSS custom-property declarations for one palette (light or dark)."""
    return (
        f"--app-bg: {ui['slate_bg']}; --app-surface: {ui['slate_surface']}; "
        f"--app-border: {ui['slate_border']}; --app-text: {ui['slate_text']}; "
        f"--app-text-2: {ui['slate_text_2']}; --app-text-3: {ui['slate_text_3']}; "
        + "; ".join(f"--pill-{k}-bg: {v[0]}; --pill-{k}-fg: {v[1]}"
                    for k, v in pills.items())
    )


def _inject_css() -> None:
    """Professional chrome, readable in both light and dark Streamlit themes.

    The ruleset below is written ONCE, entirely in terms of CSS custom
    properties (--app-*, --pill-*). Only the :root declaration of those
    properties differs between light and dark — so the two palettes can never
    drift out of sync with each other the way two separate copies of the same
    ruleset eventually would.

    Previously every colour here was a single light-mode hex value with no
    background of its own (h1/h2/h3, .page-sub): on Streamlit's actual dark
    theme that put dark, near-black text directly onto a dark page with
    nothing to lift it — exactly the unreadable contrast this fixes.
    """
    theme_type = _resolved_theme_type()

    light_vars = _css_vars(UI_LIGHT, PILLS_LIGHT)
    dark_vars = _css_vars(UI_DARK, PILLS_DARK)

    if theme_type == "dark":
        # Streamlit told us definitively: use dark, unconditionally.
        root_block = f":root {{ {dark_vars} }}"
    elif theme_type == "light":
        # Streamlit told us definitively: use light, and do NOT let an OS
        # dark-mode preference override an explicit light choice below.
        root_block = f":root {{ {light_vars} }}"
    else:
        # Streamlit could not tell us (st.context.theme unavailable or mid
        # toggle): default to light, fall back to the OS/browser signal.
        root_block = (
            f":root {{ {light_vars} }}\n"
            f"      @media (prefers-color-scheme: dark) {{ :root {{ {dark_vars} }} }}"
        )

    st.markdown(f"""
    <style>
      {root_block}

      .block-container {{ padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1180px; }}
      h1, h2, h3 {{ color: var(--app-text); letter-spacing: -0.015em; }}
      h1 {{ font-size: 1.75rem !important; font-weight: 700; }}
      h2 {{ font-size: 1.22rem !important; font-weight: 650; margin-top: 1.9rem; }}
      h3 {{ font-size: 1.02rem !important; font-weight: 600; }}

      .page-sub {{ color: var(--app-text-2); font-size: 0.94rem;
                   margin: -0.35rem 0 1.5rem 0; line-height: 1.55; }}

      /* Rule above a section, instead of heavy card borders */
      .sec {{ border-top: 1px solid var(--app-border); margin: 2.1rem 0 0.9rem 0;
              padding-top: 1.1rem; }}

      div[data-testid="stMetric"] {{
        background: var(--app-surface); border: 1px solid var(--app-border);
        border-radius: 10px; padding: 0.85rem 1rem; }}
      div[data-testid="stMetricValue"] {{ font-size: 1.5rem; font-weight: 650;
        color: var(--app-text); }}
      div[data-testid="stMetricLabel"] {{ color: var(--app-text-2);
        font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.045em; }}

      .pill {{ display: inline-block; padding: 0.16rem 0.6rem; border-radius: 999px;
               font-size: 0.73rem; font-weight: 650; letter-spacing: 0.03em; }}
      .pill-good {{ background: var(--pill-good-bg); color: var(--pill-good-fg); }}
      .pill-warn {{ background: var(--pill-warn-bg); color: var(--pill-warn-fg); }}
      .pill-crit {{ background: var(--pill-crit-bg); color: var(--pill-crit-fg); }}
      .pill-info {{ background: var(--pill-info-bg); color: var(--pill-info-fg); }}

      .note {{ background: var(--app-bg); border-left: 3px solid var(--app-border);
               padding: 0.75rem 1rem; border-radius: 0 8px 8px 0;
               font-size: 0.86rem; color: var(--app-text-2); line-height: 1.6; }}
      .src {{ font-size: 0.78rem; color: var(--app-text-3); font-style: italic; }}

      footer, #MainMenu {{ visibility: hidden; }}
      [data-testid="stSidebarNav"] {{ padding-top: 0.5rem; }}
      .stDataFrame {{ font-size: 0.86rem; }}
    </style>
    """, unsafe_allow_html=True)


def page_header(title: str, subtitle: str) -> None:
    st.markdown(f"# {title}")
    st.markdown(f'<div class="page-sub">{subtitle}</div>', unsafe_allow_html=True)


def section(title: str) -> None:
    st.markdown(f'<div class="sec"></div>', unsafe_allow_html=True)
    st.markdown(f"## {title}")


def note(text: str) -> None:
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def source_line(text: str) -> None:
    st.markdown(f'<div class="src">{text}</div>', unsafe_allow_html=True)


def pill(text: str, kind: str = "info") -> str:
    return f'<span class="pill pill-{kind}">{text}</span>'


# ── Cached loaders ───────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading trained model…")
def get_predictor():
    """Load model weights once per session (cache_resource, not cache_data)."""
    from ml.inference import load_predictor
    return load_predictor()


@st.cache_data(show_spinner=False)
def get_results() -> dict | None:
    p = Path(RESULTS_JSON)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except json.JSONDecodeError:
        return None


@st.cache_data(show_spinner=False)
def get_benchmarks() -> dict | None:
    p = Path(BENCHMARKS_JSON)
    if not p.exists():
        from ml.benchmarks import write_benchmarks
        write_benchmarks()
    try:
        return json.loads(Path(BENCHMARKS_JSON).read_text())
    except (json.JSONDecodeError, FileNotFoundError):
        return None


# ── Shared states ────────────────────────────────────────────────────────
def pipeline_status() -> dict:
    ckpts = sorted(Path(MODELS_DIR).glob("*.pt"))
    results = get_results()
    return {
        "has_models": bool(ckpts),
        "model_files": [c.name for c in ckpts],
        "has_results": results is not None,
        "results": results,
    }


def require_results(what: str = "this page") -> dict | None:
    """Show an honest empty state when evaluation has not run yet."""
    results = get_results()
    if results is None:
        st.warning(
            f"**No evaluation results yet** — {what} reads "
            "`experiments/results.json`, which is written by `ml/evaluate.py`.",
            icon="⚠️")
        note(
            "Nothing on this page is hardcoded, so there is nothing to show "
            "until the pipeline has run. To produce it:"
            "<ol style='margin:0.5rem 0 0 1.1rem;padding:0'>"
            "<li>run <code>notebooks/train_ham10000_colab.ipynb</code> on Colab</li>"
            "<li>download <code>ham10000_results_bundle.zip</code></li>"
            "<li><code>unzip -o ~/Downloads/ham10000_results_bundle.zip -d .</code></li>"
            "</ol>")
        return None
    return results


def sidebar_status() -> None:
    status = pipeline_status()
    with st.sidebar:
        st.markdown("### Pipeline status")
        if status["has_models"]:
            st.markdown(f"{pill('models loaded', 'good')}", unsafe_allow_html=True)
            for m in status["model_files"]:
                st.caption(f"· {m}")
        else:
            st.markdown(f"{pill('no model yet', 'warn')}", unsafe_allow_html=True)

        if status["has_results"]:
            r = status["results"]
            sel = r.get("selected_model", {})
            st.markdown(f"{pill('results loaded', 'good')}", unsafe_allow_html=True)
            if sel:
                st.caption(f"· best: {sel.get('key','?')}")
                st.caption(f"· test accuracy: {sel.get('accuracy',0)*100:.2f}%")
        else:
            st.markdown(f"{pill('no results yet', 'warn')}", unsafe_allow_html=True)

        st.markdown("---")
        st.caption(
            "**Educational research prototype.** Not a medical device and not "
            "clinically validated. Confidence scores are model outputs, not "
            "diagnostic certainty."
        )


def class_badge(cls: str) -> tuple[str, str]:
    """(label, pill-kind) for a class code."""
    if cls in MALIGNANT:
        return "malignant", "crit"
    if cls in PRECANCEROUS:
        return "pre-cancerous", "warn"
    return "benign", "good"


DISCLAIMER = (
    "This application is an **educational research prototype** built for a "
    "university mini-project. It is **not** a medical device, it has not been "
    "clinically validated, and it must not be used to make any health "
    "decision. The model was trained on HAM10000, whose images are "
    "overwhelmingly from lighter skin tones, so its behaviour on darker skin "
    "is untested and likely worse. Always consult a qualified dermatologist."
)
