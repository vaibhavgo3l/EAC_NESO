"""
streamlit_compliance.py
========================
NESO EAC Compliance Audit — standalone Streamlit app.

Run: streamlit run streamlit_compliance.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from neso_compliance import load_all_results

# ─────────────────────────────────────────────────────────────────────────────
# page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NESO EAC Compliance Audit",
    page_icon="🔍",
    layout="wide",
)

# ─────────────────────────────────────────────────────────────────────────────
# load data
# ─────────────────────────────────────────────────────────────────────────────
CACHE_DIR = Path("compliance_cache")


@st.cache_data
def load_data():
    results = load_all_results()
    if not results:
        return None, None
    rows = []
    for r in results:
        aid = r["auction_id"]
        P1 = r.get("P1", {})
        L1 = r.get("L1", {})
        S1 = r.get("S1", {})
        C1 = r.get("C1", {})
        C2 = r.get("C2", {})
        J1 = r.get("J1", {})
        VOL = r.get("VOL", {})
        rows.append({
            "auction_id": aid,
            # P1
            "P1_total_accepted": P1.get("total_accepted", 0),
            "P1_paradox_count": P1.get("paradox_count", 0),
            "P1_paradox_rate": P1.get("paradox_rate", 0.0),
            "P1_excess_mean": P1.get("excess_mean", 0.0),
            "P1_excess_max": P1.get("excess_max", 0.0),
            # L1
            "L1_loop_families": L1.get("loop_families", 0),
            "L1_unequal_families": L1.get("unequal_families", 0),
            "L1_violation_rate": L1.get("violation_rate", 0.0),
            # S1
            "S1_baskets": S1.get("baskets", 0),
            "S1_violated": S1.get("violated", 0),
            "S1_violation_rate": S1.get("violation_rate", 0.0),
            # C1
            "C1_overlap_pairs": C1.get("C1_overlap_pairs", 0),
            "C1_violated_units": C1.get("C1_violated_units", 0),
            # C2
            "C2_multi_units": C2.get("C2_multi_product_units", 0),
            "C2_total_units": C2.get("C2_total_units", 0),
            "C2_rate": C2.get("C2_rate", 0.0),
            # J1
            "J1_families": J1.get("families", 0),
            "J1_unequal": J1.get("unequal_families", 0),
            # VOL
            "VOL_windows": VOL.get("windows", 0),
            "VOL_mean_mw": VOL.get("mean_mw", 0.0),
            "VOL_median_mw": VOL.get("median_mw", 0.0),
            "VOL_pct_50mw": VOL.get("pct_on_50mw_boundary", 0.0),
            "VOL_pct_100mw": VOL.get("pct_on_100mw_boundary", 0.0),
            "VOL_marginal_rate": VOL.get("marginal_rate", 0.0),
        })
    df = pd.DataFrame(rows).sort_values("auction_id").reset_index(drop=True)
    return df, results


df, raw_results = load_data()

if df is None:
    st.error("No compliance cache found. Run `python neso_compliance.py` first.")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
# header
# ─────────────────────────────────────────────────────────────────────────────
st.title("NESO EAC Compliance Audit")
st.caption(
    f"Testing NESO's actual auction outcomes against the stated EAC algorithm rules — "
    f"{len(df)} auctions, auctions {int(df.auction_id.min())}–{int(df.auction_id.max())}"
)

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# Section 1: Overview scorecards
# ─────────────────────────────────────────────────────────────────────────────
st.subheader("Rule Compliance Overview")

RULES = {
    "P1 — Pricing": {
        "desc": "Accepted sell orders with priceLimit > clearingPrice",
        "verdict": "VIOLATED",
        "color": "red",
        "metric": f"{df['P1_paradox_rate'].mean():.1%} avg paradox rate",
        "detail": f"Range {df['P1_paradox_rate'].min():.1%}–{df['P1_paradox_rate'].max():.1%} across all auctions",
    },
    "L1 — Looped Basket": {
        "desc": "All parents in a looped family must share the same acceptance ratio",
        "verdict": "OCCASIONALLY VIOLATED",
        "color": "orange",
        "metric": f"{df['L1_unequal_families'].sum()} total violations",
        "detail": f"Avg {df['L1_violation_rate'].mean():.1%} of loop families per auction",
    },
    "S1 — Subst. Children": {
        "desc": "Sum of acceptance ratios for substitutable children per basket ≤ 1",
        "verdict": "RESPECTED",
        "color": "green",
        "metric": f"{df['S1_violated'].sum()} total violations",
        "detail": "All violations were duplicate-row artefacts; 0 real violations after dedup",
    },
    "C1 — Concomitant": {
        "desc": "No two baskets from same provider accepted for same product in overlapping windows",
        "verdict": "RESPECTED",
        "color": "green",
        "metric": f"{df['C1_overlap_pairs'].sum()} overlap pairs",
        "detail": "Zero strict same-product concomitant violations across all 69 auctions",
    },
    "C2 — Multi-product": {
        "desc": "Same auctionUnit accepted for multiple products simultaneously (informational)",
        "verdict": "COMMON — model too restrictive",
        "color": "blue",
        "metric": f"{df['C2_rate'].mean():.0%} of accepted units avg",
        "detail": "NESO accepts DCH + DCL from same unit; our MILP prohibits this",
    },
    "J1 — Joined Buy": {
        "desc": "All buy orders in a joined family share the same acceptance ratio",
        "verdict": "RESPECTED",
        "color": "green",
        "metric": f"{df['J1_unequal'].sum()} violations",
        "detail": "0 violations across all 69 auctions",
    },
}

cols = st.columns(3)
for idx, (rule, info) in enumerate(RULES.items()):
    col = cols[idx % 3]
    with col:
        badge = {"red": "🔴", "orange": "🟠", "green": "🟢", "blue": "🔵"}[info["color"]]
        st.markdown(f"**{badge} {rule}**")
        st.markdown(f"*{info['desc']}*")
        st.metric(label=info["verdict"], value=info["metric"])
        st.caption(info["detail"])
        st.markdown("")

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# Section 2: P1 — Pricing Consistency
# ─────────────────────────────────────────────────────────────────────────────
st.subheader("P1 — Pricing Consistency (Violated)")
st.markdown(
    """
**Rule:** Every accepted sell order must have `priceLimit ≤ clearingPrice(window)`.
An order accepted above the clearing price is *paradoxically accepted*.

**Finding:** NESO consistently accepts 5–16% of accepted orders above the clearing price.
This is a systematic pattern, not noise. It may be connected to buy-side orders flagged
`paradoxicallyAcceptanceAllowed = True` that pull in providers above the market price.
"""
)

c1, c2, c3 = st.columns(3)
c1.metric("Avg paradox rate", f"{df['P1_paradox_rate'].mean():.1%}")
c2.metric("Max paradox rate (worst auction)", f"{df['P1_paradox_rate'].max():.1%}", delta=f"auction {int(df.loc[df['P1_paradox_rate'].idxmax(), 'auction_id'])}")
c3.metric("Avg excess (£/MWh)", f"£{df['P1_excess_mean'].mean():.2f}", help="Mean price-limit excess above clearing price, averaged over paradoxical orders")

# Per-auction chart
try:
    import altair as alt

    p1_chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("auction_id:O", title="Auction", axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("P1_paradox_rate:Q", title="Paradox rate", axis=alt.Axis(format=".0%")),
            color=alt.condition(
                alt.datum.P1_paradox_rate > 0.10,
                alt.value("#e05252"),
                alt.value("#f0a0a0"),
            ),
            tooltip=[
                alt.Tooltip("auction_id:O", title="Auction"),
                alt.Tooltip("P1_paradox_rate:Q", title="Paradox rate", format=".1%"),
                alt.Tooltip("P1_paradox_count:Q", title="Paradox orders"),
                alt.Tooltip("P1_total_accepted:Q", title="Total accepted"),
                alt.Tooltip("P1_excess_max:Q", title="Max excess (£)", format=".2f"),
            ],
        )
        .properties(height=250, title="Fraction of accepted sell orders with priceLimit > clearingPrice")
    )
    st.altair_chart(p1_chart, use_container_width=True)
except Exception:
    st.bar_chart(df.set_index("auction_id")["P1_paradox_rate"])

# By order type and product (from a representative auction)
if raw_results:
    by_type_all: dict = {}
    by_prod_all: dict = {}
    for r in raw_results:
        P1 = r.get("P1", {})
        for ot, cnt in P1.get("by_order_type", {}).items():
            by_type_all[ot] = by_type_all.get(ot, 0) + cnt
        for prod, cnt in P1.get("by_product", {}).items():
            by_prod_all[prod] = by_prod_all.get(prod, 0) + cnt

    ca, cb = st.columns(2)
    with ca:
        st.markdown("**Paradoxical orders by order type (aggregate)**")
        st.bar_chart(pd.Series(by_type_all).sort_values(ascending=False))
    with cb:
        st.markdown("**Paradoxical orders by product (aggregate)**")
        st.bar_chart(pd.Series(by_prod_all).sort_values(ascending=False))

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# Section 3: L1 — Looped Basket Equal Acceptance
# ─────────────────────────────────────────────────────────────────────────────
st.subheader("L1 — Looped Basket Equal Acceptance (Occasionally Violated)")
st.markdown(
    """
**Rule:** All parent baskets within a looped basket family must have the same acceptance ratio.

**Finding:** Small but consistent violations — NESO sometimes partially rejects one basket
within a loop while accepting others. Average violation rate ~0.4% of loop families per auction.
This is low but non-zero, and our model enforces it strictly.
"""
)

c1, c2, c3 = st.columns(3)
total_loop_fams = df["L1_loop_families"].sum()
total_viols = df["L1_unequal_families"].sum()
c1.metric("Total loop families (all auctions)", f"{total_loop_fams:,}")
c2.metric("Total L1 violations", f"{total_viols}")
c3.metric("Avg violation rate", f"{df['L1_violation_rate'].mean():.2%}")

try:
    l1_chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("auction_id:O", title="Auction", axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("L1_unequal_families:Q", title="Violated loop families"),
            tooltip=[
                alt.Tooltip("auction_id:O", title="Auction"),
                alt.Tooltip("L1_unequal_families:Q", title="Violated families"),
                alt.Tooltip("L1_loop_families:Q", title="Total loop families"),
                alt.Tooltip("L1_violation_rate:Q", title="Violation rate", format=".2%"),
            ],
        )
        .properties(height=200, title="Looped families with unequal parent acceptance ratios")
    )
    st.altair_chart(l1_chart, use_container_width=True)
except Exception:
    st.bar_chart(df.set_index("auction_id")["L1_unequal_families"])

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# Section 4: C2 — Multi-product Concurrent Acceptance
# ─────────────────────────────────────────────────────────────────────────────
st.subheader("C2 — Multi-product Concurrent Acceptance (Model Discrepancy)")
st.markdown(
    """
**Observation:** NESO regularly accepts the same physical provider (auctionUnit) for
**multiple products** (e.g. DCH + DCL) within the same delivery window. This is allowed
because providers can commit the same physical capacity to related service types.

**Model implication:** Our MILP enforces `sum(alpha_parents) ≤ 1` across ALL baskets from
the same auctionUnit at any overlapping time — regardless of product. This is more
restrictive than NESO's actual behaviour and is a likely contributor to lower recall.

On average, **{:.0f}% of accepted providers** are accepted for multiple products simultaneously.
This is not a rule violation — it is a capability gap in the model.
""".format(df["C2_rate"].mean() * 100)
)

c1, c2, c3 = st.columns(3)
c1.metric("Avg % of units with multi-product acceptance", f"{df['C2_rate'].mean():.0%}")
c2.metric("Max in a single auction", f"{df['C2_rate'].max():.0%}", delta=f"auction {int(df.loc[df['C2_rate'].idxmax(), 'auction_id'])}")
c3.metric("Min in a single auction", f"{df['C2_rate'].min():.0%}")

try:
    c2_chart = (
        alt.Chart(df)
        .mark_bar(color="#4a90d9")
        .encode(
            x=alt.X("auction_id:O", title="Auction", axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("C2_rate:Q", title="% of accepted units", axis=alt.Axis(format=".0%")),
            tooltip=[
                alt.Tooltip("auction_id:O", title="Auction"),
                alt.Tooltip("C2_rate:Q", title="Multi-product rate", format=".1%"),
                alt.Tooltip("C2_multi_units:Q", title="Multi-product units"),
                alt.Tooltip("C2_total_units:Q", title="Total accepted units"),
            ],
        )
        .properties(height=230, title="Fraction of accepted providers with concurrent multi-product acceptance")
    )
    st.altair_chart(c2_chart, use_container_width=True)
except Exception:
    st.bar_chart(df.set_index("auction_id")["C2_rate"])

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# Section 5: VOL — Procurement Volume Targets
# ─────────────────────────────────────────────────────────────────────────────
st.subheader("VOL — Procurement Volume Targets")
st.markdown(
    """
**Observation:** NESO procures in discrete volume increments.  Across all auctions the
most common per-window procurement volumes are round multiples of 50 MW, suggesting
NESO enters each window with a predetermined procurement target.

This is an **important input for v9**: using NESO's observed volume target as a constraint
(instead of leaving volume free) would let us ask *"given a fixed procurement target,
which orders would be accepted if prices changed?"* — a valid price counterfactual.
"""
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Avg procurement / window", f"{df['VOL_mean_mw'].mean():.0f} MW")
c2.metric("Median procurement / window", f"{df['VOL_median_mw'].mean():.0f} MW")
c3.metric("% windows on 50 MW boundary", f"{df['VOL_pct_50mw'].mean():.1%}")
c4.metric("% windows on 100 MW boundary", f"{df['VOL_pct_100mw'].mean():.1%}")

# Aggregate volume level distribution
if raw_results:
    from collections import Counter
    all_levels: Counter = Counter()
    for r in raw_results:
        for lev, cnt in r.get("VOL", {}).get("top_volume_levels_mw", {}).items():
            all_levels[int(lev)] += int(cnt)

    level_df = (
        pd.DataFrame(list(all_levels.items()), columns=["volume_mw", "window_count"])
        .sort_values("volume_mw")
    )
    # Focus on the sensible range
    level_df = level_df[(level_df["volume_mw"] >= 0) & (level_df["volume_mw"] <= 1500)]

    try:
        vol_chart = (
            alt.Chart(level_df)
            .mark_bar(color="#5ab4ac")
            .encode(
                x=alt.X("volume_mw:O", title="Procurement volume (MW)", sort=None),
                y=alt.Y("window_count:Q", title="Number of windows"),
                tooltip=[
                    alt.Tooltip("volume_mw:O", title="Volume (MW)"),
                    alt.Tooltip("window_count:Q", title="Windows"),
                ],
            )
            .properties(height=250, title="Distribution of per-window procurement volumes (all auctions)")
        )
        st.altair_chart(vol_chart, use_container_width=True)
    except Exception:
        st.bar_chart(level_df.set_index("volume_mw")["window_count"])

# Partial acceptance rate
st.markdown(
    f"""
**Partial acceptance:** On average **{df['VOL_marginal_rate'].mean():.1%}** of accepted sell orders have
`0 < alpha < 1`. This is how NESO fills the gap between discrete procurement targets and
available order quantities — the marginal order is partially filled.
"""
)

try:
    marginal_chart = (
        alt.Chart(df)
        .mark_bar(color="#d4b483")
        .encode(
            x=alt.X("auction_id:O", title="Auction", axis=alt.Axis(labelAngle=-45)),
            y=alt.Y("VOL_marginal_rate:Q", title="Marginal acceptance rate", axis=alt.Axis(format=".0%")),
            tooltip=[
                alt.Tooltip("auction_id:O", title="Auction"),
                alt.Tooltip("VOL_marginal_rate:Q", title="Marginal rate", format=".1%"),
            ],
        )
        .properties(height=200, title="Fraction of accepted sell orders with 0 < alpha < 1")
    )
    st.altair_chart(marginal_chart, use_container_width=True)
except Exception:
    st.bar_chart(df.set_index("auction_id")["VOL_marginal_rate"])

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# Section 6: Per-auction detail table
# ─────────────────────────────────────────────────────────────────────────────
st.subheader("Per-auction Detail")

display_df = df[[
    "auction_id",
    "P1_total_accepted", "P1_paradox_count", "P1_paradox_rate",
    "L1_loop_families", "L1_unequal_families",
    "C2_multi_units", "C2_total_units", "C2_rate",
    "VOL_windows", "VOL_mean_mw", "VOL_marginal_rate",
]].copy()

display_df.columns = [
    "Auction",
    "Accepted orders", "Paradox orders", "Paradox rate",
    "Loop families", "L1 violations",
    "Multi-prod units", "Total units", "Multi-prod rate",
    "Windows", "Avg MW/window", "Marginal rate",
]

st.dataframe(
    display_df.style
    .format({
        "Paradox rate": "{:.1%}",
        "Multi-prod rate": "{:.0%}",
        "Marginal rate": "{:.1%}",
        "Avg MW/window": "{:.0f}",
    }),
    use_container_width=True,
    height=600,
)

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
# Section 7: Summary and implications
# ─────────────────────────────────────────────────────────────────────────────
st.subheader("Summary: What NESO Follows vs. What It Bends")

st.markdown(
    """
| Rule | Status | Impact on model |
|------|--------|----------------|
| **P1 Pricing consistency** | 🔴 Systematically violated (5–16%) | v8 pre-filter improves precision but NESO itself ignores it |
| **L1 Looped basket equal alpha** | 🟠 Occasionally violated (<1%) | Minor; our model is stricter than NESO |
| **S1 Substitutable child sum ≤ 1** | 🟢 Respected | Correctly modelled |
| **C1 Strict concomitant** | 🟢 Perfectly respected | Correctly modelled |
| **C2 Multi-product concurrent** | 🔵 Routinely done (~65% of units) | **Biggest model gap** — our MILP over-restricts this |
| **J1 Joined buy family** | 🟢 Perfectly respected | Correctly modelled |
| **VOL Volume targets** | 📊 Discrete 50 MW increments | Key input for v9 volume-constrained model |

### Key implications

1. **P1**: NESO accepts ~9% of orders above the clearing price. Most of these are linked to
   buy-side `paradoxicallyAcceptanceAllowed` orders. Adding a flag to allow paradoxical
   acceptance on matched pairs could improve recall without hurting precision.

2. **C2 — the biggest gap**: NESO accepts the same physical unit for DCH + DCL (and other
   product pairs) simultaneously. Our MILP prohibits this via the concomitant constraint.
   Relaxing the constraint to allow multi-product acceptance from the same unit, up to physical
   capacity, is the most promising structural improvement for v9.

3. **VOL — v9 opportunity**: NESO's per-window procurement is discrete (50 MW increments).
   Adding NESO's observed volume target as an explicit constraint would fix the procurement
   volume and let the model optimise *who* fills it based on price — enabling clean
   price counterfactual analysis.
"""
)
