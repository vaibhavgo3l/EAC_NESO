"""
streamlit_app.py  —  EAC Model v5 / v6 EDA
Converted from eda_v5.ipynb.
Each block is annotated with its source notebook cell(s): # ── CELL N ──
Run with:  streamlit run streamlit_app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path

# ── CELL 2 ── constants & page config ─────────────────────────────────────────
st.set_page_config(page_title="EAC Model — EDA (v5 / v6 / v7)", layout="wide")

EPS = 1e-4
CAT_COLOURS = {
    'Both':       '#2196F3',
    'NESO only':  '#FF9800',
    'Model only': '#F44336',
    'Neither':    '#9E9E9E',
}
CAT_ORDER    = ['Both', 'NESO only', 'Model only', 'Neither']
MODEL_CACHE    = Path('model_cache_v5')
MODEL_CACHE_V6 = Path('model_cache_v6')
MODEL_CACHE_V7 = Path('model_cache_v7')

# ── CELLS 0–1 ── title & intro ────────────────────────────────────────────────
st.title("EAC Model — Exploratory Data Analysis")
st.caption("v5 (volume only) · v6 (+ pricing/surplus stage) · v7 (+ looped-basket-aware surplus) — compared against NESO's actual auction results")

with st.expander("📖 Background — GB Ancillary Services Market", expanded=False):
    st.markdown("""
**Purpose:** Investigate why our MILP model disagrees with NESO's actual clearing results.
We ran our welfare-maximising MILP (model cache v5) across 69 auctions in the range 1200–1398.

**Services procured:**
- **Frequency Response** — DC (1 s), DM (10 s), DR (30 s) — each split into High / Low variants
- **Quick Reserve** — PQR and NQR, activated within 2 minutes

**Sell-side order types:**
- **PARENT** — binary (0 or 1), minimum commitment
- **CHILD** — curtailable, accepted only if parent is accepted
- **SUBSTITUTABLECHILD** — fractional; sum of acceptance ratios in a basket ≤ 1

**Buy side:**
- **Joined families** — must all be accepted at the same ratio
- **Substitutability families** — buyer is indifferent; sum of acceptance ratios ≤ 1

**Known model gaps:** no pricing stage, no surplus constraints, different tie-breaking,
possible overholding differences.
""")

st.divider()

# ── CELL 3 ── data loading ─────────────────────────────────────────────────────
@st.cache_data
def load_data():
    sell_parts, buy_parts = [], []
    for p in sorted(MODEL_CACHE.glob('milp_v3_solution_*.pkl')):
        obj  = pd.read_pickle(p)
        aid  = obj['auction_id']
        sell = obj['sell_all'].copy(); sell['auction_id'] = aid; sell_parts.append(sell)
        buy  = obj['buy_all'].copy();  buy['auction_id']  = aid; buy_parts.append(buy)

    sell = pd.concat(sell_parts, ignore_index=True)
    buy  = pd.concat(buy_parts,  ignore_index=True)

    for col in ['quantity', 'priceLimit', 'executedQuantity', 'acceptanceRatio', 'alpha_model', 'model_exec']:
        sell[col] = pd.to_numeric(sell[col], errors='coerce')
    for col in ['quantity', 'price', 'executedQuantity', 'acceptanceRatio', 'alpha_model', 'model_exec']:
        buy[col]  = pd.to_numeric(buy[col],  errors='coerce')

    sell['neso_exec']       = sell['executedQuantity'].fillna(0) > 0
    sell['model_exec_flag'] = sell['model_exec'].fillna(0) > EPS
    buy['neso_exec']        = buy['executedQuantity'].fillna(0) > 0
    buy['model_exec_flag']  = buy['model_exec'].fillna(0) > EPS

    def mismatch_cat(row):
        n, m = row['neso_exec'], row['model_exec_flag']
        if n and m:     return 'Both'
        if n and not m: return 'NESO only'
        if not n and m: return 'Model only'
        return 'Neither'

    sell['category'] = sell.apply(mismatch_cat, axis=1)
    buy['category']  = buy.apply(mismatch_cat,  axis=1)
    return sell, buy

with st.spinner("Loading auction data…"):
    sell, buy = load_data()

st.success(
    f"Loaded **{sell['auction_id'].nunique()}** auctions — "
    f"**{len(sell):,}** sell orders | **{len(buy):,}** buy orders"
)

# ── SECTION 2 ── High-Level Overview  (CELLS 4–6) ─────────────────────────────
st.header("2. High-Level Overview")
st.markdown(
    "Before looking at mismatches, let's understand the shape of what was submitted — "
    "how many orders of each type, across which products and services."
)

# CELL 5 — tabular breakdowns
with st.expander("📋 Cell 5 — order / service / product counts", expanded=True):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.write("**By order type**")
        st.dataframe(sell.groupby('orderType').size().rename('count').to_frame())
    with c2:
        st.write("**By service type**")
        st.dataframe(sell.groupby('serviceType').size().rename('count').to_frame())
    with c3:
        st.write("**By product**")
        st.dataframe(
            sell.groupby('auctionProduct').size()
            .rename('count').sort_values(ascending=False).to_frame()
        )

# CELL 6 — bar charts
fig = make_subplots(rows=1, cols=3, subplot_titles=[
    'By order type', 'By service type', 'By product',
])
for col_idx, (groupby_col, do_sort) in enumerate(
    [('orderType', False), ('serviceType', False), ('auctionProduct', True)], start=1
):
    counts = sell.groupby(groupby_col).size().reset_index(name='count')
    if do_sort:
        counts = counts.sort_values('count', ascending=False)
    fig.add_trace(
        go.Bar(x=counts[groupby_col], y=counts['count'], showlegend=False),
        row=1, col=col_idx,
    )
fig.update_layout(height=400, title_text='Sell order submission breakdown')
st.plotly_chart(fig, use_container_width=True)

# ── SECTION 3 ── Overall Mismatch Summary  (CELLS 7–9) ────────────────────────
st.header("3. Overall Mismatch Summary")
st.markdown("""
| Category | Meaning |
|---|---|
| **Both** | NESO executed it AND our model executed it — agreement |
| **NESO only** | NESO executed it but our model rejected it — we missed something |
| **Model only** | Our model executed it but NESO rejected it — we are over-accepting |
| **Neither** | Both NESO and our model rejected it — agreement |
""")

# CELL 8 — summary metrics
neso_total  = sell['neso_exec'].sum()
model_total = sell['model_exec_flag'].sum()
both_total  = (sell['neso_exec'] & sell['model_exec_flag']).sum()

c1, c2, c3, c4 = st.columns(4)
c1.metric("NESO executed",  f"{neso_total:,}")
c2.metric("Model executed", f"{model_total:,}")
c3.metric("Model recall",   f"{both_total / neso_total:.1%}",  help="Both / NESO executed")
c4.metric("Model precision", f"{both_total / model_total:.1%}", help="Both / Model executed")

# CELL 9 — bar chart
overall = sell['category'].value_counts().reindex(CAT_ORDER).fillna(0).reset_index()
overall.columns = ['category', 'orders']
fig = px.bar(
    overall, x='category', y='orders',
    color='category', color_discrete_map=CAT_COLOURS,
    category_orders={'category': CAT_ORDER},
    title='Sell order execution categories (all auctions, v5 model)',
    text='orders',
)
fig.update_traces(texttemplate='%{text:,}', textposition='outside')
fig.update_layout(showlegend=False, yaxis_title='Orders', xaxis_title='')
st.plotly_chart(fig, use_container_width=True)

# ── SECTION 4 ── Mismatch by Order Type  (CELLS 10–12) ────────────────────────
st.header("4. Mismatch by Order Type")
st.markdown("""
- **PARENT** — binary; disagreement here means different units selected entirely
- **CHILD** — mismatches often downstream of parent mismatches
- **SUBSTITUTABLECHILD** — mismatches suggest different capacity allocation within a basket
""")

# CELL 11 — count and % tables
by_type = (
    sell.groupby(['orderType', 'category']).size()
    .unstack(fill_value=0)
    .reindex(columns=CAT_ORDER, fill_value=0)
)
c1, c2 = st.columns(2)
with c1:
    st.write("**Counts**")
    st.dataframe(by_type)
with c2:
    st.write("**% of each order type**")
    st.dataframe((by_type.div(by_type.sum(axis=1), axis=0) * 100).round(1))

# CELL 12 — grouped bar chart
by_type_long = sell.groupby(['orderType', 'category']).size().reset_index(name='count')
fig = px.bar(
    by_type_long, x='orderType', y='count',
    color='category', color_discrete_map=CAT_COLOURS,
    barmode='group',
    category_orders={'category': CAT_ORDER},
    title='Execution category by order type',
    labels={'orderType': '', 'count': 'Orders'},
)
fig.update_layout(height=450)
st.plotly_chart(fig, use_container_width=True)

# ── SECTION 5 ── Mismatch by Service Type and Product  (CELLS 13–16) ──────────
st.header("5. Mismatch by Service Type and Product")
st.markdown("""
- **Quick Reserve** mismatches → reserve balance constraint issues
- **Response** mismatches → SUBSTITUTABLECHILD constraint or cross-product co-optimisation
""")

# CELLS 14–15 — tables
by_service = (
    sell.groupby(['serviceType', 'category']).size()
    .unstack(fill_value=0).reindex(columns=CAT_ORDER, fill_value=0)
)
by_product = (
    sell.groupby(['auctionProduct', 'category']).size()
    .unstack(fill_value=0).reindex(columns=CAT_ORDER, fill_value=0)
)

c1, c2 = st.columns(2)
with c1:
    st.write("**By service type — counts**")
    st.dataframe(by_service)
    st.write("**% of each service type**")
    st.dataframe((by_service.div(by_service.sum(axis=1), axis=0) * 100).round(1))
with c2:
    st.write("**By product — counts**")
    st.dataframe(by_product)
    st.write("**% of each product**")
    st.dataframe((by_product.div(by_product.sum(axis=1), axis=0) * 100).round(1))

# CELL 16 — side-by-side bar charts
by_service_long = sell.groupby(['serviceType', 'category']).size().reset_index(name='count')
by_product_long = sell.groupby(['auctionProduct', 'category']).size().reset_index(name='count')

fig = make_subplots(rows=1, cols=2, subplot_titles=[
    'By service type', 'By product',
])
for cat in CAT_ORDER:
    d = by_service_long[by_service_long['category'] == cat]
    fig.add_trace(go.Bar(name=cat, x=d['serviceType'], y=d['count'],
                         marker_color=CAT_COLOURS[cat], legendgroup=cat), row=1, col=1)
for cat in CAT_ORDER:
    d = by_product_long[by_product_long['category'] == cat]
    fig.add_trace(go.Bar(name=cat, x=d['auctionProduct'], y=d['count'],
                         marker_color=CAT_COLOURS[cat], legendgroup=cat, showlegend=False), row=1, col=2)
fig.update_layout(barmode='group', height=450, title_text='Mismatch by service type and product')
st.plotly_chart(fig, use_container_width=True)

# ── SECTION 6 ── Price Analysis  (CELLS 17–20) ────────────────────────────────
st.header("6. Price Analysis — Are Mismatches Price-Driven?")
st.markdown("""
- **Both** orders should be cheapest
- **Model only** may be slightly more expensive — NESO's surplus stage may screen them out
- A large price gap between **NESO only** and **Model only** → pricing stage is the key driver
""")

# CELL 18 — describe table
st.write("**priceLimit distribution by mismatch category**")
st.dataframe(sell.groupby('category')['priceLimit'].describe().round(3))

# CELL 19 — box plot
fig = go.Figure()
for cat in CAT_ORDER:
    vals = sell[sell['category'] == cat]['priceLimit'].dropna()
    fig.add_trace(go.Box(y=vals, name=cat, marker_color=CAT_COLOURS[cat], boxpoints=False))
fig.update_layout(
    title='priceLimit distribution by execution category (outliers hidden)',
    yaxis_title='priceLimit (£/MW/h)', height=450,
)
fig.add_hline(y=0, line_dash='dash', line_color='black', line_width=1)
st.plotly_chart(fig, use_container_width=True)

# CELL 20 — median by orderType × category
st.write("**Median priceLimit by orderType and category**")
st.dataframe(sell.groupby(['orderType', 'category'])['priceLimit'].median().unstack().round(3))

# ── SECTION 7 ── Basket and Looped Basket Analysis  (CELLS 21–24) ─────────────
st.header("7. Basket and Looped Basket Analysis")
st.markdown("""
**Looped baskets** allow participants to amortise start-up costs across multiple windows.
We expect looped basket orders to be **over-represented in Model-only** if the surplus
constraint is a key driver.
""")

# CELL 22 — loop share metrics
sell['has_loop'] = sell['loopedBasketID'].notna()
loop_stats = {
    'All orders': sell['has_loop'].mean(),
    'Both':       sell[sell['category'] == 'Both']['has_loop'].mean(),
    'NESO only':  sell[sell['category'] == 'NESO only']['has_loop'].mean(),
    'Model only': sell[sell['category'] == 'Model only']['has_loop'].mean(),
}
c1, c2, c3, c4 = st.columns(4)
for col, (label, val) in zip([c1, c2, c3, c4], loop_stats.items()):
    col.metric(f"Looped — {label}", f"{val:.1%}")

# CELL 23 — basket-level stats
basket_stats = sell.groupby('basketID').agg(
    total_orders=('orderID', 'count'),
    neso_exec_orders=('neso_exec', 'sum'),
    model_exec_orders=('model_exec_flag', 'sum'),
    has_loop=('has_loop', 'first'),
    orderTypes=('orderType', lambda x: ','.join(sorted(x.unique()))),
).reset_index()
basket_stats['neso_exec_rate']  = basket_stats['neso_exec_orders'] / basket_stats['total_orders']
basket_stats['model_exec_rate'] = basket_stats['model_exec_orders'] / basket_stats['total_orders']

st.write("**Basket execution rate summary**")
st.dataframe(basket_stats[['neso_exec_rate', 'model_exec_rate']].describe().round(3))

# CELL 24 — histograms
fig = make_subplots(rows=1, cols=2, subplot_titles=[
    'NESO execution rate per basket', 'Model execution rate per basket',
])
fig.add_trace(go.Histogram(x=basket_stats['neso_exec_rate'],  nbinsx=30,
                            marker_color='#2196F3', name='NESO'),  row=1, col=1)
fig.add_trace(go.Histogram(x=basket_stats['model_exec_rate'], nbinsx=30,
                            marker_color='#F44336', name='Model'), row=1, col=2)
fig.update_xaxes(title_text='Fraction of basket orders executed')
fig.update_yaxes(title_text='Number of baskets', col=1)
fig.update_layout(height=400, showlegend=False, title_text='Basket execution rate distributions')
st.plotly_chart(fig, use_container_width=True)

# ── SECTION 8 ── Acceptance Ratio Analysis  (CELLS 25–28) ─────────────────────
st.header("8. Acceptance Ratio Analysis")
st.markdown("""
For orders that **both** execute, how closely do the accepted quantities match?
NESO is expected to mostly fully accept (ratio ≈ 1). Many model partial-acceptances
can explain volume mismatches even when order-level flags agree.
""")

both_exec = sell[sell['category'] == 'Both'].copy()

# CELL 26 — describe tables
c1, c2 = st.columns(2)
with c1:
    st.write("**NESO acceptanceRatio — Both**")
    st.dataframe(both_exec['acceptanceRatio'].describe().round(4).to_frame())
with c2:
    st.write("**Model alpha_model — Both**")
    st.dataframe(both_exec['alpha_model'].describe().round(4).to_frame())

# CELL 27 — histograms
fig = make_subplots(rows=1, cols=2, subplot_titles=[
    'NESO acceptanceRatio — Both', 'Model alpha_model — Both',
])
fig.add_trace(go.Histogram(x=both_exec['acceptanceRatio'].dropna(), nbinsx=40,
                            marker_color='#2196F3', name='NESO'),  row=1, col=1)
fig.add_trace(go.Histogram(x=both_exec['alpha_model'].dropna(),    nbinsx=40,
                            marker_color='#F44336', name='Model'), row=1, col=2)
fig.update_xaxes(title_text='Acceptance ratio')
fig.update_yaxes(title_text='Count', col=1)
fig.update_layout(height=400, showlegend=False,
                  title_text='Acceptance ratio comparison (orders executed by both)')
st.plotly_chart(fig, use_container_width=True)

# CELL 28 — breakdown by orderType
c1, c2 = st.columns(2)
with c1:
    st.write("**NESO acceptanceRatio by order type (Both)**")
    st.dataframe(both_exec.groupby('orderType')['acceptanceRatio'].describe().round(4))
with c2:
    st.write("**Model alpha_model by order type (Both)**")
    st.dataframe(both_exec.groupby('orderType')['alpha_model'].describe().round(4))

# ── SECTION 9 ── Per-Auction Recall and Precision  (CELLS 29–31) ──────────────
st.header("9. Per-Auction Recall and Precision")
st.markdown("""
- **Recall** = Both / NESO executed — fraction of NESO's accepted orders our model also accepts
- **Precision** = Both / Model executed — fraction of our accepted orders that NESO also accepts
""")

# CELL 30 — per-auction computation (pandas 2.2+ compatible with include_groups=False)
per_auction = sell.groupby('auction_id').apply(lambda df: pd.Series({
    'neso_exec':  df['neso_exec'].sum(),
    'model_exec': df['model_exec_flag'].sum(),
    'both':       (df['neso_exec'] & df['model_exec_flag']).sum(),
    'neso_only':  (df['neso_exec'] & ~df['model_exec_flag']).sum(),
    'model_only': (~df['neso_exec'] & df['model_exec_flag']).sum(),
}), include_groups=False).reset_index()

per_auction['recall']    = per_auction['both'] / per_auction['neso_exec'].replace(0, np.nan)
per_auction['precision'] = per_auction['both'] / per_auction['model_exec'].replace(0, np.nan)

c1, c2 = st.columns(2)
c1.metric("Median recall",    f"{per_auction['recall'].median():.3f}")
c2.metric("Median precision", f"{per_auction['precision'].median():.3f}")

st.write("**Per-auction recall and precision — distribution**")
st.dataframe(per_auction[['recall', 'precision']].describe().round(3))

# CELL 31 — histograms with median lines (uses add_vline — no yref/row conflict)
recall_med    = per_auction['recall'].median()
precision_med = per_auction['precision'].median()

fig = make_subplots(rows=1, cols=2, subplot_titles=[
    f'Per-auction recall  (median: {recall_med:.2f})',
    f'Per-auction precision  (median: {precision_med:.2f})',
])
fig.add_trace(go.Histogram(x=per_auction['recall'].dropna(),    nbinsx=30,
                            marker_color='#2196F3', name='Recall'),     row=1, col=1)
fig.add_trace(go.Histogram(x=per_auction['precision'].dropna(), nbinsx=30,
                            marker_color='#F44336', name='Precision'),  row=1, col=2)
fig.add_vline(x=recall_med,    line_dash='dash', line_color='red', row=1, col=1)
fig.add_vline(x=precision_med, line_dash='dash', line_color='red', row=1, col=2)
fig.update_xaxes(title_text='Score')
fig.update_yaxes(title_text='Number of auctions', col=1)
fig.update_layout(height=400, showlegend=False, title_text='Per-auction model performance')
st.plotly_chart(fig, use_container_width=True)

# ── SECTION 10 ── v6 Pricing Stage — Impact  ──────────────────────────────────
st.header("10. v6 — Pricing / Surplus Stage")
st.markdown("""
**What the pricing stage does:**  after the volume MILP solves for which orders to accept, a
uniform clearing price P*(w) is established per (product, service, window).  Any sell order
with `priceLimit > P*(w)` is **paradoxically accepted** — it was welfare-optimal to include but
the seller would receive less than their stated minimum.  NESO filters these; v5 does not.

**v6 implementation:**  P*(w) is read from NESO's observed clearing price for each window.
Model-accepted sells with `priceLimit > P*(w)` are rejected, then parent rejections cascade to
their children.  The buy side is unchanged.  No re-solve of the MILP is needed.
""")

# ── v6 data loader ─────────────────────────────────────────────────────────────
@st.cache_data
def load_v6_data():
    """Load v6 cache (pricing-filtered). Returns (sell, buy) with both v5 and v6 columns."""
    if not MODEL_CACHE_V6.exists():
        return None, None
    sell_parts, buy_parts = [], []
    for p in sorted(MODEL_CACHE_V6.glob('milp_v6_solution_*.pkl')):
        obj  = pd.read_pickle(p)
        aid  = obj['auction_id']
        s    = obj['sell_all'].copy(); s['auction_id'] = aid; sell_parts.append(s)
        b    = obj['buy_all'].copy();  b['auction_id'] = aid; buy_parts.append(b)
    if not sell_parts:
        return None, None
    sell6 = pd.concat(sell_parts, ignore_index=True)
    buy6  = pd.concat(buy_parts,  ignore_index=True)
    for col in ['quantity', 'priceLimit', 'executedQuantity', 'alpha_model',
                'model_exec', 'alpha_v6', 'model_exec_v6']:
        if col in sell6.columns:
            sell6[col] = pd.to_numeric(sell6[col], errors='coerce')
    sell6['neso_exec']        = sell6['executedQuantity'].fillna(0) > 0
    sell6['model_exec_flag']  = sell6['model_exec'].fillna(0) > EPS          # v5 flag
    sell6['model_v6_flag']    = sell6['model_exec_v6'].fillna(0) > EPS       # v6 flag
    sell6['cat_v5'] = sell6.apply(
        lambda r: ('Both' if r['neso_exec'] and r['model_exec_flag'] else
                   'NESO only' if r['neso_exec'] else
                   'Model only' if r['model_exec_flag'] else 'Neither'), axis=1)
    sell6['cat_v6'] = sell6.apply(
        lambda r: ('Both' if r['neso_exec'] and r['model_v6_flag'] else
                   'NESO only' if r['neso_exec'] else
                   'Model only' if r['model_v6_flag'] else 'Neither'), axis=1)
    return sell6, buy6

with st.spinner("Loading v6 data…"):
    sell6, buy6 = load_v6_data()

if sell6 is None:
    st.warning("model_cache_v6 not found. Run `python pricing_stage.py` to generate it.")
else:
    # ── v5 vs v6 headline metrics ──────────────────────────────────────────────
    def recall_precision(s, cat_col):
        neso   = s['neso_exec'].sum()
        model  = s[cat_col].isin(['Both', 'Model only']).sum()
        both   = (s[cat_col] == 'Both').sum()
        return both / neso if neso else 0, both / model if model else 0

    rec5, pre5 = recall_precision(sell6, 'cat_v5')
    rec6, pre6 = recall_precision(sell6, 'cat_v6')

    st.subheader("Headline metrics: v5 vs v6")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("v5 Recall",    f"{rec5:.1%}")
    c2.metric("v5 Precision", f"{pre5:.1%}")
    c3.metric("v6 Recall",    f"{rec6:.1%}", delta=f"{rec6-rec5:+.1%}")
    c4.metric("v6 Precision", f"{pre6:.1%}", delta=f"{pre6-pre5:+.1%}")

    # ── category counts comparison ─────────────────────────────────────────────
    st.subheader("Category counts — v5 vs v6")
    counts_v5 = sell6['cat_v5'].value_counts().reindex(CAT_ORDER).fillna(0).rename('v5')
    counts_v6 = sell6['cat_v6'].value_counts().reindex(CAT_ORDER).fillna(0).rename('v6')
    cmp_df = pd.concat([counts_v5, counts_v6], axis=1).astype(int)
    cmp_df['delta'] = cmp_df['v6'] - cmp_df['v5']
    st.dataframe(cmp_df, use_container_width=False)

    fig = make_subplots(rows=1, cols=2, subplot_titles=['v5 (volume only)', 'v6 (+ pricing stage)'])
    for col_idx, (col, title) in enumerate([('cat_v5', 'v5'), ('cat_v6', 'v6')], start=1):
        d = sell6[col].value_counts().reindex(CAT_ORDER).fillna(0).reset_index()
        d.columns = ['category', 'orders']
        for _, row in d.iterrows():
            fig.add_trace(go.Bar(
                x=[row['category']], y=[row['orders']],
                name=row['category'], showlegend=(col_idx == 1),
                marker_color=CAT_COLOURS[row['category']],
                text=[f"{row['orders']:,.0f}"],
                textposition='outside',
            ), row=1, col=col_idx)
    fig.update_layout(height=420, barmode='group',
                      title_text='Execution categories before and after pricing stage')
    fig.update_yaxes(title_text='Orders', col=1)
    st.plotly_chart(fig, use_container_width=True)

    # ── what did the pricing filter remove? ───────────────────────────────────
    st.subheader("What the pricing filter removed")
    removed = sell6[sell6['model_exec_flag'] & ~sell6['model_v6_flag']].copy()
    st.markdown(
        f"The pricing filter removed **{len(removed):,}** model-accepted sell orders "
        f"({len(removed)/sell6['model_exec_flag'].sum():.1%} of all model-accepted)."
    )
    removed['was_neso'] = removed['neso_exec'].map({True: 'Both (NESO accepted)', False: 'Model only'})

    c1, c2 = st.columns(2)
    with c1:
        st.write("**Removed orders by mismatch category**")
        st.dataframe(removed['was_neso'].value_counts().rename('removed_count').to_frame())
    with c2:
        st.write("**Removed orders by order type**")
        st.dataframe(
            removed.groupby(['orderType', 'was_neso']).size()
            .unstack(fill_value=0).rename_axis(None, axis=1)
        )

    st.write("**Removed orders by product**")
    rem_prod = removed.groupby(['auctionProduct', 'was_neso']).size().unstack(fill_value=0)
    rem_prod.columns.name = None
    st.dataframe(rem_prod)

    # priceLimit distribution: removed vs retained model-accepted orders
    retained = sell6[sell6['model_v6_flag']].copy()
    fig = go.Figure()
    fig.add_trace(go.Box(
        y=retained['priceLimit'].dropna(), name='Retained by v6',
        marker_color='#2196F3', boxpoints=False,
    ))
    fig.add_trace(go.Box(
        y=removed['priceLimit'].dropna(), name='Removed by pricing filter',
        marker_color='#F44336', boxpoints=False,
    ))
    fig.add_hline(y=0, line_dash='dash', line_color='black', line_width=1)
    fig.update_layout(
        title='priceLimit distribution: pricing-filter retained vs removed model-accepted sells',
        yaxis_title='priceLimit (£/MW/h)', height=420,
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── per-auction v6 recall and precision ───────────────────────────────────
    st.subheader("Per-auction v6 performance")
    per6 = sell6.groupby('auction_id').apply(lambda df: pd.Series({
        'neso':     df['neso_exec'].sum(),
        'model_v5': df['cat_v5'].isin(['Both','Model only']).sum(),
        'both_v5':  (df['cat_v5'] == 'Both').sum(),
        'model_v6': df['cat_v6'].isin(['Both','Model only']).sum(),
        'both_v6':  (df['cat_v6'] == 'Both').sum(),
    }), include_groups=False).reset_index()
    per6['recall_v5']    = per6['both_v5'] / per6['neso'].replace(0, np.nan)
    per6['precision_v5'] = per6['both_v5'] / per6['model_v5'].replace(0, np.nan)
    per6['recall_v6']    = per6['both_v6'] / per6['neso'].replace(0, np.nan)
    per6['precision_v6'] = per6['both_v6'] / per6['model_v6'].replace(0, np.nan)

    st.dataframe(
        per6[['auction_id','recall_v5','precision_v5','recall_v6','precision_v6']]
        .set_index('auction_id').round(3),
        use_container_width=True,
    )

    fig = make_subplots(rows=1, cols=2, subplot_titles=['Recall: v5 vs v6', 'Precision: v5 vs v6'])
    fig.add_trace(go.Scatter(x=per6['recall_v5'], y=per6['recall_v6'], mode='markers',
                              marker=dict(color='#2196F3', size=6), name='auctions'), row=1, col=1)
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines',
                              line=dict(color='grey', dash='dash'), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=per6['precision_v5'], y=per6['precision_v6'], mode='markers',
                              marker=dict(color='#F44336', size=6), showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines',
                              line=dict(color='grey', dash='dash'), showlegend=False), row=1, col=2)
    fig.update_xaxes(title_text='v5', row=1, col=1); fig.update_xaxes(title_text='v5', row=1, col=2)
    fig.update_yaxes(title_text='v6', row=1, col=1); fig.update_yaxes(title_text='v6', row=1, col=2)
    fig.update_layout(height=420, title_text='Per-auction: v6 vs v5 (points above diagonal = improvement)')
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ── SECTION 11 ── v7 — Looped-basket-aware Pricing  ─────────────────────────
st.header("11. v7 — Looped-basket-aware Pricing")
st.markdown("""
**What v6 got wrong with looped baskets:**  v6 applies a per-order surplus check
(`priceLimit > P*(w)`) independently on each order.  For *looped baskets* (a provider
spanning multiple delivery windows, linked by a common `loopedBasketID`), some windows
may look unprofitable in isolation while the basket is profitable overall.  v6 splits
such families: it rejects the low-CP-window parent while keeping the high-CP-window
sibling, violating the all-or-nothing looped constraint and discarding profitable volume.

**v7 fix:**  after the v6 per-order filter, v7 checks each disturbed looped family:
- total surplus = Σ (CP_window − priceLimit) × qty × α_model over all model-accepted
  members of the family
- If total ≥ 0 → restore every model-accepted order in the family (keep the whole loop)
- If total < 0 → reject every model-accepted order in the family (reject the whole loop cleanly)
""")

# ── v7 data loader ─────────────────────────────────────────────────────────────
@st.cache_data
def load_v7_data():
    """Load v7 cache (looped-basket-aware pricing). Returns sell df with v5/v6/v7 columns."""
    if not MODEL_CACHE_V7.exists():
        return None, None
    sell_parts, buy_parts = [], []
    for p in sorted(MODEL_CACHE_V7.glob('milp_v7_solution_*.pkl')):
        obj = pd.read_pickle(p)
        aid = obj['auction_id']
        s   = obj['sell_all'].copy(); s['auction_id'] = aid; sell_parts.append(s)
        b   = obj['buy_all'].copy();  b['auction_id'] = aid; buy_parts.append(b)
    if not sell_parts:
        return None, None
    sell7 = pd.concat(sell_parts, ignore_index=True)
    buy7  = pd.concat(buy_parts,  ignore_index=True)
    for col in ['quantity', 'priceLimit', 'executedQuantity', 'alpha_model',
                'model_exec', 'alpha_v6', 'model_exec_v6', 'alpha_v7', 'model_exec_v7']:
        if col in sell7.columns:
            sell7[col] = pd.to_numeric(sell7[col], errors='coerce')
    sell7['neso_exec']       = sell7['executedQuantity'].fillna(0) > 0
    sell7['model_exec_flag'] = sell7['model_exec'].fillna(0) > EPS
    sell7['model_v6_flag']   = sell7['model_exec_v6'].fillna(0) > EPS
    sell7['model_v7_flag']   = sell7['model_exec_v7'].fillna(0) > EPS
    def cat(neso, flag):
        return ('Both' if neso and flag else
                'NESO only' if neso else
                'Model only' if flag else 'Neither')
    sell7['cat_v5'] = sell7.apply(lambda r: cat(r['neso_exec'], r['model_exec_flag']), axis=1)
    sell7['cat_v6'] = sell7.apply(lambda r: cat(r['neso_exec'], r['model_v6_flag']), axis=1)
    sell7['cat_v7'] = sell7.apply(lambda r: cat(r['neso_exec'], r['model_v7_flag']), axis=1)
    return sell7, buy7

with st.spinner("Loading v7 data..."):
    sell7, buy7 = load_v7_data()

if sell7 is None:
    st.warning("model_cache_v7 not found. Run `python pricing_stage.py v7` to generate it.")
else:
    def recall_precision_v7(s, cat_col):
        neso  = s['neso_exec'].sum()
        model = s[cat_col].isin(['Both', 'Model only']).sum()
        both  = (s[cat_col] == 'Both').sum()
        return both / neso if neso else 0, both / model if model else 0

    rec5, pre5 = recall_precision_v7(sell7, 'cat_v5')
    rec6, pre6 = recall_precision_v7(sell7, 'cat_v6')
    rec7, pre7 = recall_precision_v7(sell7, 'cat_v7')

    st.subheader("Headline metrics: v5 vs v6 vs v7")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("v5 Recall",    f"{rec5:.1%}")
    c2.metric("v5 Precision", f"{pre5:.1%}")
    c3.metric("v6 Recall",    f"{rec6:.1%}", delta=f"{rec6-rec5:+.1%}")
    c4.metric("v6 Precision", f"{pre6:.1%}", delta=f"{pre6-pre5:+.1%}")
    c5.metric("v7 Recall",    f"{rec7:.1%}", delta=f"{rec7-rec6:+.1%}")
    c6.metric("v7 Precision", f"{pre7:.1%}", delta=f"{pre7-pre6:+.1%}")

    # ── category counts v5 / v6 / v7 ──────────────────────────────────────────
    st.subheader("Category counts — v5 vs v6 vs v7")
    counts_v5 = sell7['cat_v5'].value_counts().reindex(CAT_ORDER).fillna(0).rename('v5')
    counts_v6 = sell7['cat_v6'].value_counts().reindex(CAT_ORDER).fillna(0).rename('v6')
    counts_v7 = sell7['cat_v7'].value_counts().reindex(CAT_ORDER).fillna(0).rename('v7')
    cmp3 = pd.concat([counts_v5, counts_v6, counts_v7], axis=1).astype(int)
    cmp3['v6_delta'] = cmp3['v6'] - cmp3['v5']
    cmp3['v7_delta'] = cmp3['v7'] - cmp3['v6']
    st.dataframe(cmp3, use_container_width=False)

    fig = make_subplots(rows=1, cols=3,
                        subplot_titles=['v5 (volume only)', 'v6 (+ per-order pricing)', 'v7 (+ looped-basket fix)'])
    for col_idx, (col, _) in enumerate([('cat_v5', 'v5'), ('cat_v6', 'v6'), ('cat_v7', 'v7')], start=1):
        d = sell7[col].value_counts().reindex(CAT_ORDER).fillna(0).reset_index()
        d.columns = ['category', 'orders']
        for _, row in d.iterrows():
            fig.add_trace(go.Bar(
                x=[row['category']], y=[row['orders']],
                name=row['category'], showlegend=(col_idx == 1),
                marker_color=CAT_COLOURS[row['category']],
                text=[f"{row['orders']:,.0f}"], textposition='outside',
            ), row=1, col=col_idx)
    fig.update_layout(height=440, barmode='group',
                      title_text='Execution categories across model versions')
    fig.update_yaxes(title_text='Orders', col=1)
    st.plotly_chart(fig, use_container_width=True)

    # ── what did v7 restore vs v6? ─────────────────────────────────────────────
    st.subheader("What the looped-basket fix restored (v6 -> v7)")
    restored = sell7[sell7['model_v7_flag'] & ~sell7['model_v6_flag']].copy()
    n_restored_both  = (restored['neso_exec']).sum()
    n_restored_model = (~restored['neso_exec']).sum()
    st.markdown(
        f"v7 restored **{len(restored):,}** orders that v6 had rejected: "
        f"**{n_restored_both:,}** were NESO-accepted (recovering true positives) "
        f"and **{n_restored_model:,}** were model-only (false positives re-added)."
    )
    c1, c2 = st.columns(2)
    with c1:
        st.write("**Restored by order type**")
        st.dataframe(restored['orderType'].value_counts().rename('restored_count').to_frame())
    with c2:
        st.write("**Restored by product**")
        st.dataframe(restored['auctionProduct'].value_counts().rename('restored_count').to_frame())

    # ── per-auction v7 performance ─────────────────────────────────────────────
    st.subheader("Per-auction v7 performance")
    per7 = sell7.groupby('auction_id').apply(lambda df: pd.Series({
        'neso':     df['neso_exec'].sum(),
        'model_v5': df['cat_v5'].isin(['Both','Model only']).sum(),
        'both_v5':  (df['cat_v5'] == 'Both').sum(),
        'model_v6': df['cat_v6'].isin(['Both','Model only']).sum(),
        'both_v6':  (df['cat_v6'] == 'Both').sum(),
        'model_v7': df['cat_v7'].isin(['Both','Model only']).sum(),
        'both_v7':  (df['cat_v7'] == 'Both').sum(),
    }), include_groups=False).reset_index()
    per7['recall_v5']    = per7['both_v5'] / per7['neso'].replace(0, np.nan)
    per7['precision_v5'] = per7['both_v5'] / per7['model_v5'].replace(0, np.nan)
    per7['recall_v6']    = per7['both_v6'] / per7['neso'].replace(0, np.nan)
    per7['precision_v6'] = per7['both_v6'] / per7['model_v6'].replace(0, np.nan)
    per7['recall_v7']    = per7['both_v7'] / per7['neso'].replace(0, np.nan)
    per7['precision_v7'] = per7['both_v7'] / per7['model_v7'].replace(0, np.nan)

    st.dataframe(
        per7[['auction_id','recall_v5','precision_v5','recall_v6','precision_v6','recall_v7','precision_v7']]
        .set_index('auction_id').round(3),
        use_container_width=True,
    )

    fig = make_subplots(rows=1, cols=2, subplot_titles=['Recall: v6 vs v7', 'Precision: v6 vs v7'])
    fig.add_trace(go.Scatter(x=per7['recall_v6'], y=per7['recall_v7'], mode='markers',
                              marker=dict(color='#2196F3', size=6), name='auctions'), row=1, col=1)
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines',
                              line=dict(color='grey', dash='dash'), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=per7['precision_v6'], y=per7['precision_v7'], mode='markers',
                              marker=dict(color='#F44336', size=6), showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines',
                              line=dict(color='grey', dash='dash'), showlegend=False), row=1, col=2)
    fig.update_xaxes(title_text='v6', row=1, col=1); fig.update_xaxes(title_text='v6', row=1, col=2)
    fig.update_yaxes(title_text='v7', row=1, col=1); fig.update_yaxes(title_text='v7', row=1, col=2)
    fig.update_layout(height=420, title_text='Per-auction: v7 vs v6 (points above diagonal = improvement)')
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ── SECTION 12 ── v8 — Pre-filtered MILP  ────────────────────────────────────
st.header("12. v8 — Pricing Pre-filter in the MILP")
st.markdown("""
**What v8 changes:**  v6 and v7 are post-processing stages — they filter the MILP's solution
after the fact.  v8 applies the pricing criterion *before* the MILP solves: sell orders whose
`priceLimit > P*(window)` are removed from the feasible set entirely so the solver never
considers them.

**Expected effect:**  the MILP can only fill buy-side demand using orders that clear at the
uniform price.  This should reduce over-procurement (the model will have fewer cheap-but-
paradoxical orders to over-fill with) and should produce a solution that is simultaneously
welfare-optimal *and* pricing-consistent without needing any post-hoc filter.

**Looped families:**  entire families are kept or excluded based on total family surplus
(same logic as v7), so the pre-filter is looped-basket-aware.

**v8 is built with `python milp_model.py v8`.**  It re-solves the MILP from scratch on the
pruned order book; the pickle includes both v5 (original MILP) and v8 acceptance columns for
direct comparison.
""")

MODEL_CACHE_V8 = Path('model_cache_v8')

@st.cache_data
def load_v8_data():
    """Load v8 cache (pre-filtered MILP). Returns sell df with v5 and v8 columns."""
    if not MODEL_CACHE_V8.exists():
        return None, None
    sell_parts, buy_parts = [], []
    for p in sorted(MODEL_CACHE_V8.glob('milp_v8_solution_*.pkl')):
        obj = pd.read_pickle(p)
        aid = obj['auction_id']
        s   = obj['sell_all'].copy(); s['auction_id'] = aid; sell_parts.append(s)
        b   = obj['buy_all'].copy();  b['auction_id'] = aid; buy_parts.append(b)
    if not sell_parts:
        return None, None
    sell8 = pd.concat(sell_parts, ignore_index=True)
    buy8  = pd.concat(buy_parts,  ignore_index=True)
    for col in ['quantity', 'priceLimit', 'executedQuantity',
                'alpha_model', 'model_exec', 'alpha_v8', 'model_exec_v8']:
        if col in sell8.columns:
            sell8[col] = pd.to_numeric(sell8[col], errors='coerce')
    sell8['neso_exec']       = sell8['executedQuantity'].fillna(0) > 0
    sell8['model_exec_flag'] = sell8['model_exec'].fillna(0) > EPS       # v5 flag
    sell8['model_v8_flag']   = sell8['model_exec_v8'].fillna(0) > EPS    # v8 flag
    def cat(neso, flag):
        return ('Both' if neso and flag else
                'NESO only' if neso else
                'Model only' if flag else 'Neither')
    sell8['cat_v5'] = sell8.apply(lambda r: cat(r['neso_exec'], r['model_exec_flag']), axis=1)
    sell8['cat_v8'] = sell8.apply(lambda r: cat(r['neso_exec'], r['model_v8_flag']),   axis=1)
    return sell8, buy8

with st.spinner("Loading v8 data..."):
    sell8, buy8 = load_v8_data()

if sell8 is None:
    st.warning("model_cache_v8 not found. Run `python milp_model.py v8` to generate it.")
else:
    def rp8(s, col):
        neso  = s['neso_exec'].sum()
        model = s[col].isin(['Both', 'Model only']).sum()
        both  = (s[col] == 'Both').sum()
        return both / neso if neso else 0, both / model if model else 0

    rec5, pre5 = rp8(sell8, 'cat_v5')
    rec8, pre8 = rp8(sell8, 'cat_v8')

    st.subheader("Headline metrics: v5 vs v8")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("v5 Recall",    f"{rec5:.1%}")
    c2.metric("v5 Precision", f"{pre5:.1%}")
    c3.metric("v8 Recall",    f"{rec8:.1%}", delta=f"{rec8-rec5:+.1%}")
    c4.metric("v8 Precision", f"{pre8:.1%}", delta=f"{pre8-pre5:+.1%}")

    # Pre-filter coverage
    st.subheader("Pre-filter coverage")
    if 'eligible_v8' in sell8.columns:
        n_total   = len(sell8)
        n_elig    = int(sell8['eligible_v8'].sum())
        n_blocked = n_total - n_elig
        c1, c2, c3 = st.columns(3)
        c1.metric("Total sell orders", f"{n_total:,}")
        c2.metric("Passed to MILP",    f"{n_elig:,}", delta=f"{n_elig/n_total:.1%} of total")
        c3.metric("Pre-filtered out",  f"{n_blocked:,}", delta=f"-{n_blocked/n_total:.1%}")

        st.write("**Pre-filtered orders by type**")
        blocked = sell8[~sell8['eligible_v8']]
        st.dataframe(blocked['orderType'].value_counts().rename('pre_filtered').to_frame())

    # Category counts v5 vs v8
    st.subheader("Category counts — v5 vs v8")
    counts_v5 = sell8['cat_v5'].value_counts().reindex(CAT_ORDER).fillna(0).rename('v5')
    counts_v8 = sell8['cat_v8'].value_counts().reindex(CAT_ORDER).fillna(0).rename('v8')
    cmp8 = pd.concat([counts_v5, counts_v8], axis=1).astype(int)
    cmp8['delta'] = cmp8['v8'] - cmp8['v5']
    st.dataframe(cmp8, use_container_width=False)

    fig = make_subplots(rows=1, cols=2, subplot_titles=['v5 (original MILP)', 'v8 (pre-filtered MILP)'])
    for col_idx, (col, _) in enumerate([('cat_v5', 'v5'), ('cat_v8', 'v8')], start=1):
        d = sell8[col].value_counts().reindex(CAT_ORDER).fillna(0).reset_index()
        d.columns = ['category', 'orders']
        for _, row in d.iterrows():
            fig.add_trace(go.Bar(
                x=[row['category']], y=[row['orders']],
                name=row['category'], showlegend=(col_idx == 1),
                marker_color=CAT_COLOURS[row['category']],
                text=[f"{row['orders']:,.0f}"], textposition='outside',
            ), row=1, col=col_idx)
    fig.update_layout(height=440, barmode='group',
                      title_text='Execution categories: v5 (original MILP) vs v8 (pre-filtered MILP)')
    fig.update_yaxes(title_text='Orders', col=1)
    st.plotly_chart(fig, use_container_width=True)

    # Per-auction v8 performance
    st.subheader("Per-auction v8 performance")
    per8 = sell8.groupby('auction_id').apply(lambda df: pd.Series({
        'neso':     df['neso_exec'].sum(),
        'model_v5': df['cat_v5'].isin(['Both','Model only']).sum(),
        'both_v5':  (df['cat_v5'] == 'Both').sum(),
        'model_v8': df['cat_v8'].isin(['Both','Model only']).sum(),
        'both_v8':  (df['cat_v8'] == 'Both').sum(),
    }), include_groups=False).reset_index()
    per8['recall_v5']    = per8['both_v5'] / per8['neso'].replace(0, np.nan)
    per8['precision_v5'] = per8['both_v5'] / per8['model_v5'].replace(0, np.nan)
    per8['recall_v8']    = per8['both_v8'] / per8['neso'].replace(0, np.nan)
    per8['precision_v8'] = per8['both_v8'] / per8['model_v8'].replace(0, np.nan)

    st.dataframe(
        per8[['auction_id','recall_v5','precision_v5','recall_v8','precision_v8']]
        .set_index('auction_id').round(3),
        use_container_width=True,
    )

    fig = make_subplots(rows=1, cols=2, subplot_titles=['Recall: v5 vs v8', 'Precision: v5 vs v8'])
    fig.add_trace(go.Scatter(x=per8['recall_v5'], y=per8['recall_v8'], mode='markers',
                              marker=dict(color='#2196F3', size=6), name='auctions'), row=1, col=1)
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines',
                              line=dict(color='grey', dash='dash'), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=per8['precision_v5'], y=per8['precision_v8'], mode='markers',
                              marker=dict(color='#F44336', size=6), showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines',
                              line=dict(color='grey', dash='dash'), showlegend=False), row=1, col=2)
    fig.update_xaxes(title_text='v5', row=1, col=1); fig.update_xaxes(title_text='v5', row=1, col=2)
    fig.update_yaxes(title_text='v8', row=1, col=1); fig.update_yaxes(title_text='v8', row=1, col=2)
    fig.update_layout(height=420, title_text='Per-auction: v8 vs v5 (points above diagonal = improvement)')
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ── SECTION 13 ── v9 — Volume Target + Relaxed Concomitant  ───────────────────
st.header("13. v9 — Volume Target + Relaxed Concomitant")
st.markdown("""
**What v9 changes (on top of v8):**

**Relaxed concomitant constraint** — The compliance audit showed NESO routinely accepts
the same provider for DCH + DCL simultaneously (~65 % of accepted units per auction).
The v8 constraint grouped by `auctionUnit` alone, blocking this pattern entirely.
v9 groups by `(auctionUnit, auctionProduct)`, so providers can be accepted for multiple
products in the same window — matching NESO's actual behaviour.  The constraint still
fires if the same provider submits two overlapping baskets for the *same* product, which
never happens in practice (C1 = 0 violations in the compliance audit).

**v9 is built with `python milp_model.py v9`.**  The pickle includes v5, v8, and v9
acceptance columns for direct comparison.
""")

MODEL_CACHE_V9 = Path('model_cache_v9')


def _v9_cache_mtime():
    """Returns the newest mtime in model_cache_v9, used as cache-buster."""
    if not MODEL_CACHE_V9.exists():
        return 0
    mtimes = [p.stat().st_mtime for p in MODEL_CACHE_V9.glob("milp_v9_solution_*.pkl")]
    return max(mtimes) if mtimes else 0


@st.cache_data
def load_v9_data(_mtime=None):
    """Load v9 cache. Returns sell df with v5, v8, and v9 columns."""
    if not MODEL_CACHE_V9.exists():
        return None, None
    rows = []
    for p in sorted(MODEL_CACHE_V9.glob('milp_v9_solution_*.pkl')):
        obj = pd.read_pickle(p)
        sell = obj.get('sell_all')
        buy  = obj.get('buy_all')
        if sell is None or buy is None:
            continue
        aid = obj.get('auction_id', int(p.stem.split('_')[-1]))
        sell = sell.copy()
        buy  = buy.copy()
        sell['auction_id'] = aid
        buy['auction_id']  = aid
        for col in ['executedQuantity', 'quantity',
                    'alpha_model', 'model_exec', 'alpha_v8', 'model_exec_v8',
                    'alpha_v9', 'model_exec_v9']:
            if col in sell.columns:
                sell[col] = pd.to_numeric(sell[col], errors='coerce').fillna(0)
        rows.append((sell, buy))
    if not rows:
        return None, None
    sell9 = pd.concat([r[0] for r in rows], ignore_index=True)
    buy9  = pd.concat([r[1] for r in rows], ignore_index=True)

    sell9['neso_exec']      = sell9['executedQuantity'].fillna(0) > EPS
    sell9['model_v5_flag']  = sell9['model_exec'].fillna(0) > EPS
    sell9['model_v8_flag']  = sell9['model_exec_v8'].fillna(0) > EPS
    sell9['model_v9_flag']  = sell9['model_exec_v9'].fillna(0) > EPS

    def cat(neso, model):
        if neso and model:  return 'Both'
        if neso:            return 'NESO only'
        if model:           return 'Model only'
        return 'Neither'

    sell9['cat_v5'] = sell9.apply(lambda r: cat(r['neso_exec'], r['model_v5_flag']), axis=1)
    sell9['cat_v8'] = sell9.apply(lambda r: cat(r['neso_exec'], r['model_v8_flag']), axis=1)
    sell9['cat_v9'] = sell9.apply(lambda r: cat(r['neso_exec'], r['model_v9_flag']), axis=1)

    return sell9, buy9


with st.spinner("Loading v9 data..."):
    sell9, buy9 = load_v9_data(_mtime=_v9_cache_mtime())

if sell9 is None:
    st.warning("model_cache_v9 not found. Run `python milp_model.py v9` to generate it.")
else:
    def rp9(df, cat_col):
        neso  = df['neso_exec'].sum()
        both  = (df[cat_col] == 'Both').sum()
        model = df[cat_col].isin(['Both', 'Model only']).sum()
        return both / neso if neso else 0, both / model if model else 0

    rec5, pre5 = rp9(sell9, 'cat_v5')
    rec8, pre8 = rp9(sell9, 'cat_v8')
    rec9, pre9 = rp9(sell9, 'cat_v9')

    st.subheader("Headline metrics: v5 vs v8 vs v9")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("v5 Recall",    f"{rec5:.1%}")
    c2.metric("v5 Precision", f"{pre5:.1%}")
    c3.metric("v8 Recall",    f"{rec8:.1%}", delta=f"{rec8-rec5:+.1%}")
    c4.metric("v8 Precision", f"{pre8:.1%}", delta=f"{pre8-pre5:+.1%}")
    c5.metric("v9 Recall",    f"{rec9:.1%}", delta=f"{rec9-rec5:+.1%}")
    c6.metric("v9 Precision", f"{pre9:.1%}", delta=f"{pre9-pre5:+.1%}")

    # Category counts
    st.subheader("Category counts — v5 vs v8 vs v9")
    counts_v5 = sell9['cat_v5'].value_counts().reindex(CAT_ORDER).fillna(0).rename('v5')
    counts_v8 = sell9['cat_v8'].value_counts().reindex(CAT_ORDER).fillna(0).rename('v8')
    counts_v9 = sell9['cat_v9'].value_counts().reindex(CAT_ORDER).fillna(0).rename('v9')
    cmp9 = pd.concat([counts_v5, counts_v8, counts_v9], axis=1).astype(int)
    cmp9['v9-v5'] = cmp9['v9'] - cmp9['v5']
    cmp9['v9-v8'] = cmp9['v9'] - cmp9['v8']
    st.dataframe(cmp9, use_container_width=True)

    fig = make_subplots(rows=1, cols=3,
                        subplot_titles=['v5 (original MILP)', 'v8 (pre-filtered)', 'v9 (relaxed concomitant)'])
    for col_idx, col in enumerate(['cat_v5', 'cat_v8', 'cat_v9'], start=1):
        cts = sell9[col].value_counts().reindex(CAT_ORDER).fillna(0)
        fig.add_trace(go.Bar(
            x=CAT_ORDER, y=cts.values,
            marker_color=[CAT_COLOURS[c] for c in CAT_ORDER],
            showlegend=(col_idx == 1),
            name='',
        ), row=1, col=col_idx)
    fig.update_layout(height=380, title_text='Order execution categories: v5 vs v8 vs v9')
    st.plotly_chart(fig, use_container_width=True)

    # Per-auction table
    st.subheader("Per-auction v9 performance")
    per9 = sell9.groupby('auction_id').apply(lambda df: pd.Series({
        'neso':         df['neso_exec'].sum(),
        'model_v5':     df['cat_v5'].isin(['Both', 'Model only']).sum(),
        'both_v5':      (df['cat_v5'] == 'Both').sum(),
        'model_v8':     df['cat_v8'].isin(['Both', 'Model only']).sum(),
        'both_v8':      (df['cat_v8'] == 'Both').sum(),
        'model_v9':     df['cat_v9'].isin(['Both', 'Model only']).sum(),
        'both_v9':      (df['cat_v9'] == 'Both').sum(),
    }), include_groups=False).reset_index()
    per9['recall_v5']    = per9['both_v5'] / per9['neso'].replace(0, np.nan)
    per9['precision_v5'] = per9['both_v5'] / per9['model_v5'].replace(0, np.nan)
    per9['recall_v8']    = per9['both_v8'] / per9['neso'].replace(0, np.nan)
    per9['precision_v8'] = per9['both_v8'] / per9['model_v8'].replace(0, np.nan)
    per9['recall_v9']    = per9['both_v9'] / per9['neso'].replace(0, np.nan)
    per9['precision_v9'] = per9['both_v9'] / per9['model_v9'].replace(0, np.nan)
    st.dataframe(
        per9[['auction_id', 'recall_v5', 'precision_v5', 'recall_v8', 'precision_v8', 'recall_v9', 'precision_v9']]
        .style.format({c: '{:.1%}' for c in ['recall_v5','precision_v5','recall_v8','precision_v8','recall_v9','precision_v9']}),
        use_container_width=True, height=500,
    )

    # Scatter v5 vs v9
    fig = make_subplots(rows=1, cols=2, subplot_titles=['Recall: v5 vs v9', 'Precision: v5 vs v9'])
    for col_idx, (x_col, y_col, label) in enumerate([
        ('recall_v5', 'recall_v9', 'Recall'), ('precision_v5', 'precision_v9', 'Precision')
    ], start=1):
        fig.add_trace(go.Scatter(
            x=per9[x_col], y=per9[y_col], mode='markers',
            text=per9['auction_id'], hovertemplate='%{text}<br>v5=%{x:.1%} v9=%{y:.1%}',
            marker=dict(size=7, color='steelblue'), showlegend=False,
        ), row=1, col=col_idx)
        mn = min(per9[x_col].min(), per9[y_col].min()) - 0.02
        mx = max(per9[x_col].max(), per9[y_col].max()) + 0.02
        fig.add_trace(go.Scatter(x=[mn, mx], y=[mn, mx], mode='lines',
                                 line=dict(color='grey', dash='dash'), showlegend=False), row=1, col=col_idx)
        fig.update_xaxes(title_text='v5', row=1, col=col_idx)
        fig.update_yaxes(title_text='v9', row=1, col=col_idx)
    fig.update_layout(height=420, title_text='Per-auction: v9 vs v5 (points above diagonal = improvement)')
    st.plotly_chart(fig, use_container_width=True)

st.divider()

# ── SECTION 14 ── Implied Clearing Prices ──────────────────────────────────────
st.header("14. Implied Clearing Prices — Model vs NESO")
st.markdown("""
The model-implied clearing price for a window is the highest `priceLimit` among
all accepted sell orders (`alpha > 0`) in that window.  Under a uniform-price
mechanism this is the marginal seller's offer — the price at which the last
unit was procured.

NESO's actual clearing price is read directly from the `clearingPrice` column.

Comparing these by product and service type shows whether the model is procuring
at similar prices to NESO, or systematically over/under-paying at the margin.
""")


@st.cache_data
def _cp_cache_mtime():
    v8_mtimes = [p.stat().st_mtime for p in Path('model_cache_v8').glob('milp_v8_solution_*.pkl')] if Path('model_cache_v8').exists() else []
    v9_mtimes = [p.stat().st_mtime for p in Path('model_cache_v9').glob('milp_v9_solution_*.pkl')] if Path('model_cache_v9').exists() else []
    all_m = v8_mtimes + v9_mtimes
    return max(all_m) if all_m else 0


@st.cache_data
def load_clearing_prices(_mtime=None):
    """Return long-form df: auction_id, product, serviceType, window_key,
       neso_cp, model_cp_v5, model_cp_v8, model_cp_v9."""
    _eps = 1e-4
    rows = []

    for f in sorted(Path('model_cache_v8').glob('milp_v8_solution_*.pkl')):
        aid = int(f.stem.split('_')[-1])
        obj = pd.read_pickle(f)
        sell = obj.get('sell_all')
        if sell is None or sell.empty:
            continue
        for wk, grp in sell.groupby('window_key'):
            product, stype = wk[0], wk[1]
            neso_cp_vals = grp['clearingPrice'].dropna() if 'clearingPrice' in grp.columns else pd.Series(dtype=float)
            neso_cp = float(neso_cp_vals.iloc[0]) if not neso_cp_vals.empty else np.nan

            def _mcp(col):
                acc = grp[pd.to_numeric(grp.get(col, 0), errors='coerce').fillna(0) > _eps]
                if acc.empty:
                    return np.nan
                return float(pd.to_numeric(acc['priceLimit'], errors='coerce').max())

            rows.append({
                'auction_id': aid, 'product': product, 'serviceType': stype,
                'neso_cp': neso_cp,
                'model_cp_v5': _mcp('alpha_model'),
                'model_cp_v8': _mcp('alpha_v8'),
            })

    df_v8 = pd.DataFrame(rows)

    # Merge v9 CPs from the v9 cache
    v9_rows = []
    for f in sorted(Path('model_cache_v9').glob('milp_v9_solution_*.pkl')):
        aid = int(f.stem.split('_')[-1])
        obj = pd.read_pickle(f)
        sell = obj.get('sell_all')
        if sell is None or sell.empty:
            continue
        for wk, grp in sell.groupby('window_key'):
            product, stype = wk[0], wk[1]
            acc = grp[pd.to_numeric(grp.get('alpha_v9', 0), errors='coerce').fillna(0) > _eps]
            v9_cp = float(pd.to_numeric(acc['priceLimit'], errors='coerce').max()) if not acc.empty else np.nan
            v9_rows.append({'auction_id': aid, 'product': product, 'serviceType': stype, 'model_cp_v9': v9_cp})

    if v9_rows:
        df_v9 = pd.DataFrame(v9_rows)
        df = df_v8.merge(df_v9, on=['auction_id', 'product', 'serviceType'], how='left')
    else:
        df = df_v8
        df['model_cp_v9'] = np.nan

    return df


with st.spinner("Computing clearing prices..."):
    cp_df = load_clearing_prices(_mtime=_cp_cache_mtime())

if cp_df.empty:
    st.warning("No v8 cache found. Run `python milp_model.py v8` first.")
else:
    products_all  = sorted(cp_df['product'].unique())
    stypes_all    = sorted(cp_df['serviceType'].unique())

    col_v, col_s = st.columns([3, 2])
    with col_v:
        sel_versions = st.multiselect(
            "Model versions", ['v5', 'v8', 'v9'], default=['v8', 'v9'],
            key='cp_versions',
        )
    with col_s:
        sel_stype = st.selectbox("Service type", ['All'] + stypes_all, key='cp_stype')

    cp_plot = cp_df.copy()
    if sel_stype != 'All':
        cp_plot = cp_plot[cp_plot['serviceType'] == sel_stype]

    # ── Box plots: one per product, NESO + selected model versions ──
    version_cols = {'v5': ('model_cp_v5', '#b0c4de'), 'v8': ('model_cp_v8', '#2196F3'), 'v9': ('model_cp_v9', '#4CAF50')}
    traces_to_show = [('NESO', 'neso_cp', '#E91E63')] + \
                     [(v, version_cols[v][0], version_cols[v][1]) for v in sel_versions if v in version_cols]

    fig = go.Figure()
    for label, col, colour in traces_to_show:
        if col not in cp_plot.columns:
            continue
        for prod in products_all:
            sub = cp_plot[cp_plot['product'] == prod][col].dropna()
            fig.add_trace(go.Box(
                y=sub.values,
                name=label,
                legendgroup=label,
                showlegend=(prod == products_all[0]),
                x=[prod] * len(sub),
                marker_color=colour,
                boxmean='sd',
            ))

    fig.update_layout(
        boxmode='group',
        height=480,
        title='Clearing price distribution by product — NESO vs model',
        xaxis_title='Product',
        yaxis_title='Clearing price (£/MW/h)',
        legend_title='Version',
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Summary table ──
    st.subheader("Mean / median clearing price by product and service type")
    agg_cols = ['neso_cp'] + [version_cols[v][0] for v in sel_versions if v in version_cols and version_cols[v][0] in cp_plot.columns]
    rename = {'neso_cp': 'NESO', 'model_cp_v5': 'v5', 'model_cp_v8': 'v8', 'model_cp_v9': 'v9'}
    summary = (
        cp_plot.groupby(['product', 'serviceType'])[agg_cols]
        .agg(['mean', 'median'])
        .round(2)
    )
    summary.columns = [f"{rename.get(c, c)} {stat}" for c, stat in summary.columns]
    st.dataframe(summary, use_container_width=True)

    # ── Delta table: model minus NESO ──
    st.subheader("Model implied CP minus NESO CP (mean over all auctions)")
    delta_rows = []
    for prod, grp in cp_plot.groupby('product'):
        row = {'product': prod}
        neso_mean = grp['neso_cp'].mean()
        row['NESO mean'] = round(neso_mean, 2)
        for v in ['v5', 'v8', 'v9']:
            c = version_cols[v][0]
            if c in grp.columns:
                delta = grp[c].mean() - neso_mean
                row[f'Δ {v}'] = round(delta, 2)
        delta_rows.append(row)
    st.dataframe(pd.DataFrame(delta_rows).set_index('product'), use_container_width=True)

st.divider()

# ── SECTION 15 ── Summary of Hypotheses  ──────────────────────────────────────
st.header("15. Summary of Hypotheses")
st.markdown("""
### H1 — Missing pricing/surplus stage — ADDRESSED in v6
v5 solved only the **volume problem**. v6 adds a **pricing/surplus filter**: sell orders with
`priceLimit > P*(window)` are removed as paradoxically accepted.  Precision improved by several
percentage points; recall dropped slightly (NESO itself accepts ~10% of sells paradoxically,
which v6 incorrectly rejects).

### H2 — Tie-breaking in the B&B solver
When multiple solutions produce equal welfare, HiGHS/CBC finds a different first solution
than NESO's N-SIDE solver, causing order-level disagreement even with identical total welfare.

### H3 — Looped basket surplus transfers — PARTIALLY ADDRESSED in v7
V6's per-order pricing filter incorrectly split looped families: low-CP-window parents were
rejected while high-CP-window siblings were kept, violating the all-or-nothing constraint.
V7 restores looped families with non-negative total surplus, recovering ~4.6 pp recall
vs v6 with minimal precision cost (-0.4 pp).  Remaining NESO-only looped orders are
explained by over-procurement volume, not a constraint error.

### H4 — Overholding
The model executes ~40% more orders than NESO.  Partly addressed by the pricing stage.
Procurement-target constraints embedded in the MILP are the next structural fix.

### H4 — Overholding — ADDRESSED in v8
V8 pre-filters the sell-side order book on P*(w) before the MILP solves, so the solver
can only fill demand with orders that clear at the uniform price.  This eliminates the
mechanism that caused over-procurement in v5: the MILP can no longer use cheap-but-
paradoxical orders to pad welfare.

### Priority next steps
1. **DM product buy-side audit** — DMH/DML have the highest NESO-only rates (6.4–6.5%).
   Likely a buy-side procurement target difference not yet modelled.
2. **Tie-breaking** — remaining disagreement between HiGHS and N-SIDE on equal-welfare
   solutions.  Consider seeding with NESO's observed solution as a warm start.
3. **SUBSTITUTABLECHILD fractional investigation** — confirm whether the SC model-only
   rate improves after over-procurement is fixed in v8.
""")
