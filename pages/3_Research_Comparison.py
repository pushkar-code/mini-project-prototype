"""
Research Comparison page.

Two sources of numbers appear here and they are never mixed silently:

  * OUR results        — measured by ml/evaluate.py on our own held-out test
                         set, read from experiments/results.json
  * PUBLISHED results  — quoted from the papers' own text, read from
                         experiments/benchmarks.json. We did not re-run any
                         of that code.

Every table marks which is which, and every published row carries the
caveats that decide whether it can be compared with ours at all.
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app_common import (get_benchmarks, note, page_header, pill, require_results,
                        section, setup_page, sidebar_status, source_line)
from ml.palette import INK, INK_SECOND, SERIES, STATUS

setup_page("Research Comparison", "📚")
sidebar_status()

page_header(
    "Research Comparison",
    "Our measured result placed beside published HAM10000 benchmarks, with "
    "the differences in experimental protocol stated rather than hidden.",
)

results = require_results("the research comparison")
if results is None:
    st.stop()

bench = get_benchmarks()
if bench is None:
    st.error("experiments/benchmarks.json is missing.", icon="🚫")
    st.stop()

rc = results["research_comparison"]

# ── The headline question ────────────────────────────────────────────────
section("Was the +0.5 percentage-point target met?")

ours = rc["our_result"]
bm = rc["benchmark"]
met = rc["target_met"]
gain = rc["achieved_improvement_pp"]

c = st.columns(4)
c[0].metric("Our best model", f"{ours['accuracy']*100:.2f}%", help=ours["model"])
c[1].metric("Published benchmark", f"{bm['accuracy']*100:.2f}%", help=bm["citation"])
c[2].metric("Target", f"{rc['target_accuracy']*100:.2f}%",
            help=f"benchmark + {rc['target_improvement_pp']} pp")
c[3].metric("Difference", f"{gain:+.2f} pp",
            delta=f"{gain:+.2f} pp", delta_color="normal")

if met:
    st.success(
        f"**Target met.** Our best model reaches "
        f"{ours['accuracy']*100:.2f}% accuracy against the benchmark's "
        f"{bm['accuracy']*100:.2f}%, a difference of {gain:+.2f} percentage "
        f"points — at or above the {rc['target_improvement_pp']} pp target. "
        "Read the protocol differences below before quoting this.",
        icon="✅")
else:
    st.error(
        f"**Target not met.** Our best model reaches "
        f"{ours['accuracy']*100:.2f}% against the benchmark's "
        f"{bm['accuracy']*100:.2f}%, a difference of {gain:+.2f} percentage "
        f"points, short of the {rc['target_improvement_pp']} pp target. "
        "This is the measured result and it is reported as it stands.",
        icon="📉")

note(
    "<b>Percentage points, not percent.</b> Moving from 84.00% to 84.50% is a "
    "+0.5 <i>percentage-point</i> gain and a +0.6% <i>relative</i> gain. The "
    "target in this project is the former."
)

# ── Our own experiments ──────────────────────────────────────────────────
section("Our experiments")
st.caption("All measured by this project on the same held-out test set. "
           f"{pill('our results', 'info')}", unsafe_allow_html=True)

rows = []
for tag, m in results.get("single_models", {}).items():
    rows.append({"Model": tag, "Kind": "single backbone",
                 "Accuracy": m["accuracy"], "Balanced acc.": m["balanced_accuracy"],
                 "Macro F1": m["f1_macro"]})
for name, m in results.get("ensembles", {}).items():
    rows.append({"Model": name,
                 "Kind": "ensemble — " + ("proposed" if "entropy" in name else "baseline method"),
                 "Accuracy": m["accuracy"], "Balanced acc.": m["balanced_accuracy"],
                 "Macro F1": m["f1_macro"]})
ours_df = pd.DataFrame(rows)
st.dataframe(ours_df.round(4), hide_index=True, width='stretch')

base_acc = rc.get("our_internal_baseline_accuracy")
if base_acc is not None:
    st.caption(
        f"Our own internal baseline (weakest single backbone) is "
        f"{base_acc*100:.2f}%; our best is {ours['accuracy']*100:.2f}%, an "
        f"internal improvement of {(ours['accuracy']-base_acc)*100:+.2f} "
        "percentage points. This internal comparison is exactly like-for-like "
        "— same data, same split, same metric — unlike the comparison with "
        "published work."
    )

# ── The fusion study ─────────────────────────────────────────────────────
ens = results.get("ensembles", {})
if "entropy_weighted" in ens and "simple_average" in ens:
    section("Our contribution: entropy-weighted fusion")

    ew, avg = ens["entropy_weighted"], ens["simple_average"]
    delta_acc = (ew["accuracy"] - avg["accuracy"]) * 100
    delta_f1 = (ew["f1_macro"] - avg["f1_macro"]) * 100
    beta = ew.get("beta", 0.0)

    st.markdown(
        """
The papers we compare against fuse their networks with an **unweighted mean**
of the softmax outputs. That gives a network which is sure (one class at 0.95)
exactly the same say as one which is guessing (all seven near 0.14). We weight
each network by its predictive Shannon entropy on *that particular image*:

$$w_m = \\frac{\\exp(-\\beta \\cdot H_{\\text{norm}}(p_m))}{\\sum_k \\exp(-\\beta \\cdot H_{\\text{norm}}(p_k))}
\\qquad
H_{\\text{norm}}(p) = \\frac{-\\sum_c p(c)\\log p(c)}{\\log C}$$

β was tuned **on the validation set only**, over a grid that includes β = 0 —
at which the weights are uniform and the method is *exactly* simple averaging.
So "no improvement" was a reachable, reportable outcome, not something the
design ruled out.
        """
    )

    c = st.columns(3)
    c[0].metric("Simple averaging (baseline)", f"{avg['accuracy']*100:.2f}%",
                help="unweighted soft voting — what the published papers do")
    c[1].metric("Entropy-weighted (proposed)", f"{ew['accuracy']*100:.2f}%",
                delta=f"{delta_acc:+.3f} pp")
    c[2].metric("Selected β", f"{beta:.3f}",
                help="0 would mean entropy weighting reduced to simple averaging")

    if beta == 0:
        st.info(
            "**β\\* = 0, so entropy weighting reduced to simple averaging on "
            "this dataset.** Validation did not find a setting that beat the "
            "unweighted mean, so there is no gain to claim from this "
            "component. The honest conclusion is that on HAM10000, with these "
            "two backbones, the idea did not help.", icon="ℹ️")
    elif delta_acc <= 0:
        st.warning(
            f"**Entropy weighting was selected on validation (β = {beta:.3f}) "
            f"but did not improve test accuracy** ({delta_acc:+.3f} pp). That "
            "gap between validation and test is itself the finding, and it is "
            "reported as measured.", icon="⚠️")
    else:
        st.success(
            f"**Entropy weighting improved test accuracy by {delta_acc:+.3f} "
            f"percentage points** and macro-F1 by {delta_f1:+.3f} points over "
            "simple averaging, with β chosen on validation alone.", icon="✅")

    tuning = ew.get("tuning", {})
    if tuning:
        with st.expander("Validation tuning detail"):
            st.json(tuning)

    figs = results.get("figures", {})
    if "beta_sweep" in figs:
        from pathlib import Path
        if Path(figs["beta_sweep"]).exists():
            st.image(figs["beta_sweep"], width='stretch')
            st.caption("Validation score against β. β = 0 is simple averaging. "
                       "The test set plays no part in this curve.")

# ── Published benchmarks ─────────────────────────────────────────────────
section("Published benchmarks")
st.caption(
    f"{pill('reported by other authors', 'warn')} &nbsp; These numbers are "
    "quoted from the papers. We did not re-run their code and have not "
    "reproduced them.", unsafe_allow_html=True)

papers = bench["papers"]
summary = []
for p in papers:
    if p["headline_value"] is None:
        continue
    summary.append({
        "Paper": p["citation"].split("(")[0].strip()[:38],
        "Year": p["year"],
        "Dataset": p["dataset"][:26],
        "Classes": p["n_classes"],
        "Reported accuracy": p["headline_value"],
        "Lesion-grouped split": {True: "yes", False: "no", None: "—"}[p["lesion_grouped"]],
        "Comparable to ours": "yes" if p["comparable"] else "no",
    })
st.dataframe(pd.DataFrame(summary), hide_index=True, width='stretch')

st.markdown("##### Why only one of these is used as our benchmark")
for p in papers:
    comparable = p["comparable"]
    icon = "✅" if comparable else "⚠️"
    with st.expander(
            f"{icon}  {p['citation']} — {p['title'][:72]}"
            + ("…" if len(p["title"]) > 72 else "")):
        meta = st.columns(2)
        with meta[0]:
            st.markdown(f"**Venue** {p['venue']}")
            st.markdown(f"**Dataset** {p['dataset']} · {p['n_classes'] or '—'} classes")
            st.markdown(f"**Models** {p['models'] or '—'}")
        with meta[1]:
            st.markdown(f"**Fusion** {p['fusion'] or '—'}")
            st.markdown(f"**Split** {p['split'] or '—'}")
            st.markdown(f"**Input size** {p['input_size'] or '—'}")

        if p["results"]:
            st.markdown("**Reported results**")
            st.dataframe(
                pd.DataFrame([{"Configuration": k, "Accuracy": v}
                              for k, v in p["results"].items()]),
                hide_index=True, width='stretch')

        st.markdown(f"**Our assessment** — {p['why_chosen']}")
        if p["caveats"]:
            st.markdown("**Caveats**")
            for cav in p["caveats"]:
                st.markdown(f"- {cav}")

# ── Protocol differences ─────────────────────────────────────────────────
section("Differences in experimental conditions")
st.markdown(
    "A like-for-like claim needs identical data, identical splits and "
    "identical metrics. Those conditions are only partly met, so this is a "
    "comparison **under stated differences**, not a reproduction."
)
for d in rc["methodological_differences"]:
    st.markdown(f"- {d}")

note(
    "<b>The direction of the bias matters.</b> Our split groups images by "
    "<code>lesion_id</code>; the benchmark's does not. On HAM10000 a naive "
    "image-level split puts photographs of the same physical lesion on both "
    "sides of the split, which inflates the measured score. Our protocol is "
    "therefore the stricter one, so if anything this comparison understates "
    "our result rather than flattering it."
)

with st.expander("Full machine-readable comparison record"):
    st.json(rc)
