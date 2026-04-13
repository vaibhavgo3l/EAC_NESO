"""
streamlit_app.py  —  EAC Model v5 EDA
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
st.set_page_config(page_title="EAC Model v5 — EDA", layout="wide")

EPS = 1e-4
CAT_COLOURS = {
    'Both':       '#2196F3',
    'NESO only':  '#FF9800',
    'Model only': '#F44336',
    'Neither':    '#9E9E9E',
}
CAT_ORDER   = ['Both', 'NESO only', 'Model only', 'Neither']
MODEL_CACHE = Path('model_cache_v5')

# ── CELLS 0–1 ── title & intro ────────────────────────────────────────────────
st.title("EAC Model v5 — Exploratory Data Analysis")
st.caption("Comparing model outcomes against NESO's actual auction results")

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

# ── SECTION 10 ── Summary of Hypotheses  (CELL 32) ────────────────────────────
st.header("10. Summary of Hypotheses")
st.markdown("""
### H1 — Missing pricing/surplus stage *(most likely driver of Model-only)*
Our model solves only the **volume problem**. NESO then applies **surplus constraints** (EAC spec §6.2
rules 7–8): child orders must have non-negative surplus, and baskets / looped families must have
non-negative total surplus. Orders our model accepts but which would have negative surplus at
clearing prices would be rejected by NESO.

### H2 — Tie-breaking in the B&B solver
When multiple solutions produce equal welfare, HiGHS/CBC finds a different first solution
than NESO's N-SIDE solver, causing order-level disagreement even with identical total welfare.

### H3 — Looped basket surplus transfers
Without clearing prices we cannot evaluate whether a looped family has non-negative combined
surplus. This may explain the over-representation of looped basket orders in the Model-only category.

### H4 — Overholding
Our model allows overholding structurally, but the exact behaviour may differ when buy-side
substitutability families are involved.

### Next steps
Implement a simplified **pricing stage** — solve for uniform clearing prices per product-window
that minimise procurement cost, then apply surplus constraints to filter paradoxically accepted orders.
This would likely bring precision up significantly by eliminating the bulk of Model-only orders.
""")
