"""
Cross-Sell Recommendation System — Streamlit UI
Run with: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import warnings
import os
import ast
import re

warnings.filterwarnings("ignore")

# ─── Page Config ───
st.set_page_config(
    page_title="Cross-Sell Recommendation System",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    .stApp { font-family: 'Inter', sans-serif; background: #0a0f0a; }
    .block-container { padding-top: 0.8rem !important; max-width: 1200px; }

    .main-header {
        background: linear-gradient(135deg, #052e16 0%, #14532d 50%, #166534 100%);
        border-radius: 16px; padding: 1.8rem 2.5rem;
        margin-bottom: 1.5rem; display: flex; align-items: center; gap: 1.2rem;
        box-shadow: 0 4px 24px rgba(16,185,129,0.2);
    }
    .main-header .logo { font-size: 2.8rem; line-height: 1; }
    .main-header h1 { font-size: 1.8rem; font-weight: 700; color: #f0fdf4; margin: 0; letter-spacing: -0.5px; }
    .main-header p  { color: #86efac; font-size: 0.9rem; margin: 0.3rem 0 0 0; }

    .kpi-card {
        background: #052e16; border: 1px solid #166534;
        border-radius: 12px; padding: 1rem 1.2rem; text-align: center;
    }
    .kpi-card .kpi-v { font-size: 1.8rem; font-weight: 700; color: #4ade80; font-family: 'JetBrains Mono', monospace; }
    .kpi-card .kpi-l { font-size: 0.72rem; color: #86efac; text-transform: uppercase; letter-spacing: 1px; }

    .rec-row {
        background: #052e16; border: 1px solid #166534; border-left: 4px solid #10b981;
        border-radius: 10px; padding: 0.9rem 1.2rem; margin-bottom: 0.5rem;
        display: flex; align-items: center; gap: 1rem;
    }
    .rec-rank { font-size: 1.4rem; font-weight: 800; color: #4ade80; min-width: 2rem; }
    .rec-name { font-weight: 600; color: #f0fdf4; flex: 1; }
    .rec-asin { font-family: 'JetBrains Mono', monospace; font-size: 0.75rem; color: #86efac; }

    section[data-testid="stSidebar"] { background: #050d05; border-right: 1px solid #14532d; }
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 { color: #4ade80 !important; }

    .stTabs [data-baseweb="tab"] { font-size: 0.92rem !important; font-weight: 600 !important; }

    hr { border-color: #166534 !important; }
    .stDataFrame { border-radius: 10px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)

APP_DIR = os.path.dirname(os.path.abspath(__file__))

# ─── Header ───
st.markdown("""
<div class="main-header">
    <div class="logo">🛒</div>
    <div>
        <h1>Cross-Sell Recommendation System</h1>
        <p>Discover product association rules from order data using the Apriori algorithm</p>
    </div>
</div>
""", unsafe_allow_html=True)

# ─── Sidebar ───
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    st.markdown("**📂 Data Source**")
    data_source = st.radio("Load data:", ["📁 Auto Load", "📤 Upload File"])

    st.markdown("---")
    st.markdown("**🎯 Apriori Parameters**")
    min_support    = st.slider("Min Support",    0.005, 0.05,  0.01,  0.005)
    min_lift       = st.slider("Min Lift",       1.0,   10.0,  1.0,   0.5)
    min_confidence = st.slider("Min Confidence", 0.1,   0.9,   0.2,   0.05)

    st.markdown("---")
    st.markdown("""
**ℹ️ Parameter Guide**
- **Support**: How often items appear together
- **Confidence**: Probability of B given A
- **Lift**: Strength vs random chance (>1 = meaningful)
    """)

    st.markdown(
        '<p style="color:#1a4731;font-size:0.72rem;text-align:center;margin-top:1rem;">'
        'Cross-Sell Engine · Apriori · Association Rules'
        '</p>',
        unsafe_allow_html=True,
    )

# ─── Helpers ───
def build_asin_name_map(df):
    if 'asin' in df.columns and 'product-name' in df.columns:
        return df.groupby('asin')['product-name'].first().to_dict()
    return {}

def parse_frozenset_string(val):
    if not isinstance(val, str):
        return val
    m = re.match(r"frozenset\(\{(.+)\}\)", val.strip())
    if m:
        items = re.findall(r"'([^']+)'", m.group(1))
        if not items:
            items = re.findall(r'"([^"]+)"', m.group(1))
        return items
    return [val]

def safe_parse_list(val):
    if isinstance(val, list):
        return val
    if isinstance(val, str):
        parsed = parse_frozenset_string(val)
        if parsed != [val]:
            return parsed
        try:
            p = ast.literal_eval(val)
            if isinstance(p, (list, set, frozenset)):
                return list(p)
        except:
            pass
        return [val]
    return [str(val)]

def extract_asin(display_text):
    if not isinstance(display_text, str):
        return str(display_text)
    m = re.match(r"frozenset\(\{'([^']+)'\}\)", display_text.strip())
    return m.group(1) if m else display_text.strip()

# ─── Data Loading ───
@st.cache_data
def load_order_data():
    paths = [
        os.path.join(APP_DIR, "amazon_orders_2023_time_series.csv"),
        os.path.join(APP_DIR, "df_time_series.csv"),
    ]
    frames = []
    for p in paths:
        if os.path.exists(p):
            frames.append(pd.read_csv(p, low_memory=False))
    if not frames:
        return None
    common_cols = ["amazon-order-id", "purchase-date", "order-status",
                   "product-name", "sku", "asin", "quantity", "item-price"]
    dfs = []
    for f in frames:
        avail = [c for c in common_cols if c in f.columns]
        dfs.append(f[avail])
    return pd.concat(dfs, ignore_index=True)

@st.cache_data
def load_precomputed():
    data = {}
    for fname in ["cross_sell_rules.csv", "cross_sell_table.csv", "frequent_itemsets.csv"]:
        p = os.path.join(APP_DIR, fname)
        if os.path.exists(p):
            data[fname] = pd.read_csv(p)
    return data

# ─── Apriori ───
@st.cache_data
def run_apriori(df, min_sup, min_l, min_conf):
    from mlxtend.frequent_patterns import apriori, association_rules

    df = df.copy()
    df['purchase-date'] = pd.to_datetime(df['purchase-date'], format='mixed', utc=True)
    df = df[df['order-status'] == 'Shipped'].copy()

    order_items = df.groupby('amazon-order-id')['asin'].apply(set).reset_index()
    order_items.columns = ['order_id', 'items']
    order_items['item_count'] = order_items['items'].apply(len)
    multi = order_items[order_items['item_count'] >= 2].copy()

    total_orders = len(order_items)
    multi_count  = len(multi)

    item_counts = {}
    for items in multi['items']:
        for item in items:
            item_counts[item] = item_counts.get(item, 0) + 1

    valid_items = {k for k, v in item_counts.items() if v >= 2}

    encoded = [
        {item: (item in items) for item in valid_items}
        for items in multi['items']
    ]
    basket = pd.DataFrame(encoded).fillna(False)

    freq_items = apriori(basket, min_support=min_sup, use_colnames=True, max_len=3)
    freq_items['length'] = freq_items['itemsets'].apply(len)

    if len(freq_items) == 0:
        return None, None, total_orders, multi_count, item_counts

    rules = association_rules(freq_items, metric="lift", min_threshold=min_l)
    rules = rules[rules['antecedents'].apply(len) + rules['consequents'].apply(len) <= 3]
    rules = rules[rules['confidence'] >= min_conf].sort_values('lift', ascending=False).reset_index(drop=True)

    return freq_items, rules, total_orders, multi_count, item_counts


# ─── Load data ───
df_orders   = None
precomputed = load_precomputed()

if data_source == "📁 Auto Load":
    df_orders = load_order_data()
    if df_orders is not None:
        st.success(f"✅ Order data loaded — {len(df_orders):,} rows")
    else:
        if precomputed:
            st.info("📌 Using pre-computed results.")
        else:
            st.error("❌ Data files not found.")
            st.stop()
else:
    f1 = st.file_uploader("CSV file", type="csv", key="rec1")
    f2 = st.file_uploader("Second CSV (optional)", type="csv", key="rec2")
    if f1:
        df_orders = pd.read_csv(f1, low_memory=False)
        if f2:
            df2     = pd.read_csv(f2, low_memory=False)
            common  = [c for c in df_orders.columns if c in df2.columns]
            df_orders = pd.concat([df_orders[common], df2[common]], ignore_index=True)
    elif not precomputed:
        st.info("👆 Please upload a data file.")
        st.stop()


# ─── Tabs ───
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Data Explorer", "🔗 Association Rules",
    "🛒 Product Recommender", "📋 Project Summary",
])

# ═══════════════════════════════════════════
# TAB 1 — Data Explorer
# ═══════════════════════════════════════════
with tab1:
    st.markdown("#### Order & Basket Analysis")

    if df_orders is not None:
        df_clean   = df_orders[df_orders['order-status'] == 'Shipped'].copy()
        order_sizes = df_clean.groupby('amazon-order-id')['asin'].nunique()
        multi_mask  = order_sizes >= 2

        c1, c2, c3, c4 = st.columns(4)
        metrics = [
            ("Total Orders",        f"{len(order_sizes):,}"),
            ("Multi-Item Orders",   f"{multi_mask.sum():,}"),
            ("Multi-Item Rate",     f"{multi_mask.mean()*100:.1f}%"),
            ("Unique Products",     f"{df_clean['asin'].nunique():,}"),
        ]
        for col, (label, val) in zip([c1,c2,c3,c4], metrics):
            with col:
                st.markdown(f'<div class="kpi-card"><div class="kpi-v">{val}</div><div class="kpi-l">{label}</div></div>', unsafe_allow_html=True)

        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            size_dist = order_sizes.value_counts().sort_index().head(8)
            fig = go.Figure(go.Bar(
                x=[f"{k} item{'s' if k>1 else ''}" for k in size_dist.index],
                y=size_dist.values, marker_color='#10b981'
            ))
            fig.update_layout(title="Items per Order Distribution",
                              template="plotly_dark", height=380,
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig_pie = go.Figure(data=[go.Pie(
                labels=['Single-Item', 'Multi-Item'],
                values=[(~multi_mask).sum(), multi_mask.sum()],
                marker=dict(colors=['#374151','#10b981']),
                hole=0.45,
            )])
            fig_pie.update_layout(title="Single vs Multi-Item Orders",
                                  template="plotly_dark", height=380,
                                  paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_pie, use_container_width=True)

        asin_name = build_asin_name_map(df_clean)
        multi_orders_df = df_clean[df_clean['amazon-order-id'].isin(order_sizes[multi_mask].index)]
        top_items  = multi_orders_df['asin'].value_counts().head(15)
        top_names  = [asin_name.get(a, a)[:45] for a in top_items.index]

        fig_top = go.Figure(go.Bar(
            x=top_items.values, y=top_names,
            orientation='h', marker_color='#34d399'
        ))
        fig_top.update_layout(title="Top 15 Products in Multi-Item Orders",
                              template="plotly_dark", height=480,
                              yaxis=dict(autorange="reversed"),
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_top, use_container_width=True)

    elif "frequent_itemsets.csv" in precomputed:
        fi = precomputed["frequent_itemsets.csv"]
        st.info(f"📌 Pre-computed data: {len(fi)} frequent itemsets")
        len_counts = fi['length'].value_counts().sort_index()
        fig = go.Figure(go.Bar(
            x=[f"{k}-item" for k in len_counts.index],
            y=len_counts.values, marker_color='#10b981'
        ))
        fig.update_layout(title="Frequent Itemset Sizes", template="plotly_dark", height=380)
        st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════
# TAB 2 — Association Rules
# ═══════════════════════════════════════════
with tab2:
    st.markdown("#### Association Rules — Cross-Sell Opportunities")

    rules_df = None

    if df_orders is not None:
        if st.button("🚀 Run Apriori Analysis", type="primary", use_container_width=True):
            with st.spinner("⏳ Running Apriori algorithm..."):
                try:
                    freq_items, rules, total_orders, multi_count, item_counts = run_apriori(
                        df_orders, min_support, min_lift, min_confidence)
                    if rules is not None and len(rules) > 0:
                        st.session_state['rules']      = rules
                        st.session_state['freq_items'] = freq_items
                        st.session_state['asin_name']  = build_asin_name_map(
                            df_orders[df_orders['order-status'] == 'Shipped'])
                        st.success(f"✅ {len(rules)} rules found! (Total orders: {total_orders:,} | Multi-item: {multi_count:,})")
                    else:
                        st.warning("⚠️ No rules found with these parameters. Try lowering Support or Confidence.")
                except ImportError:
                    st.error("❌ mlxtend not installed. Run: `pip install mlxtend`")
                except Exception as e:
                    st.error(f"Error: {e}")

    if 'rules' in st.session_state:
        rules_df = st.session_state['rules']
    elif "cross_sell_rules.csv" in precomputed:
        rules_df = precomputed["cross_sell_rules.csv"]
        st.info("📌 Showing pre-computed rules.")

    if rules_df is not None and len(rules_df) > 0:
        c1, c2, c3, c4 = st.columns(4)
        kpis = [
            ("Total Rules",    str(len(rules_df))),
            ("Avg Confidence", f"{rules_df['confidence'].mean():.1%}"),
            ("Avg Lift",       f"{rules_df['lift'].mean():.1f}x"),
            ("Max Lift",       f"{rules_df['lift'].max():.1f}x"),
        ]
        for col, (label, val) in zip([c1,c2,c3,c4], kpis):
            with col:
                st.markdown(f'<div class="kpi-card"><div class="kpi-v">{val}</div><div class="kpi-l">{label}</div></div>', unsafe_allow_html=True)

        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            top_rules = rules_df.head(15).copy()
            asin_map  = st.session_state.get('asin_name', {})
            if "cross_sell_table.csv" in precomputed:
                tbl = precomputed["cross_sell_table.csv"]
                x_vals = tbl['Lift'].head(15).apply(lambda v: float(str(v).replace('x','')))
                y_vals = [f"{a[:30]} → {b[:30]}" for a, b in zip(
                    tbl.iloc[:,0].head(15), tbl.iloc[:,1].head(15))]
            else:
                x_vals, y_vals = [], []
                for _, r in top_rules.iterrows():
                    ant = [asin_map.get(extract_asin(a), a)[:22] for a in safe_parse_list(r['antecedents'])]
                    con = [asin_map.get(extract_asin(c), c)[:22] for c in safe_parse_list(r['consequents'])]
                    y_vals.append(f"{'+'.join(ant)} → {'+'.join(con)}")
                    x_vals.append(r['lift'])

            fig_rules = go.Figure(go.Bar(
                x=x_vals, y=y_vals, orientation='h', marker_color='#f59e0b',
            ))
            fig_rules.update_layout(title="Top 15 Rules by Lift",
                                    template="plotly_dark", height=530,
                                    yaxis=dict(autorange="reversed"),
                                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_rules, use_container_width=True)

        with col2:
            fig_sc = go.Figure()
            fig_sc.add_trace(go.Scatter(
                x=rules_df['confidence'], y=rules_df['lift'], mode='markers',
                marker=dict(size=rules_df['support']*3000+5, color=rules_df['lift'],
                            colorscale='YlOrRd', showscale=True,
                            colorbar=dict(title="Lift"), opacity=0.7),
                text=[f"Lift: {l:.1f} | Conf: {c:.1%}" for l, c in zip(rules_df['lift'], rules_df['confidence'])],
                hovertemplate='%{text}<extra></extra>',
            ))
            fig_sc.update_layout(title="Confidence vs Lift Scatter",
                                 xaxis_title="Confidence", yaxis_title="Lift",
                                 template="plotly_dark", height=530,
                                 paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_sc, use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            fig_conf = go.Figure(go.Histogram(x=rules_df['confidence'], nbinsx=15, marker_color='#10b981'))
            fig_conf.update_layout(title="Confidence Distribution", template="plotly_dark", height=330,
                                   paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_conf, use_container_width=True)

        with col4:
            fig_lift = go.Figure(go.Histogram(x=rules_df['lift'], nbinsx=15, marker_color='#8b5cf6'))
            fig_lift.update_layout(title="Lift Distribution", template="plotly_dark", height=330,
                                   paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_lift, use_container_width=True)

        with st.expander("📋 Full Rules Table"):
            st.dataframe(rules_df, use_container_width=True, hide_index=True)

# ═══════════════════════════════════════════
# TAB 3 — Product Recommender
# ═══════════════════════════════════════════
with tab3:
    st.markdown("#### Select a product to see cross-sell recommendations")

    _sr = st.session_state.get('rules')
    source_rules = _sr if _sr is not None else precomputed.get("cross_sell_rules.csv")

    if source_rules is not None:
        all_asins = set()
        for _, r in source_rules.iterrows():
            all_asins.update(safe_parse_list(r['antecedents']))

        asin_map = {}
        if df_orders is not None:
            asin_map = build_asin_name_map(df_orders)

        options       = {}
        display_labels = []
        for a in sorted(all_asins):
            clean = extract_asin(a)
            name  = asin_map.get(clean, "Unknown Product")
            label = f"{name[:52]} ({clean})"
            options[label] = clean
            display_labels.append(label)

        selected_display = st.selectbox("🏷️ Select a product:", display_labels)

        if selected_display:
            selected_asin = options[selected_display]

            recs = []
            for _, r in source_rules.iterrows():
                clean_ants = [extract_asin(a) for a in safe_parse_list(r['antecedents'])]
                if selected_asin in clean_ants:
                    for c in safe_parse_list(r['consequents']):
                        clean_c = extract_asin(c)
                        recs.append({
                            'Product Name': asin_map.get(clean_c, "Unknown Product")[:55],
                            'ASIN':        clean_c,
                            'Confidence':  r['confidence'],
                            'Lift':        r['lift'],
                            'Support':     r['support'],
                        })

            if recs:
                recs_df = pd.DataFrame(recs).sort_values('Lift', ascending=False).drop_duplicates('ASIN')

                sel_name = asin_map.get(selected_asin, selected_asin)
                st.markdown(f"### Recommendations for: **{sel_name}**")
                st.caption(f"ASIN: `{selected_asin}`")
                st.markdown("---")

                for i, (_, rec) in enumerate(recs_df.head(5).iterrows()):
                    c1, c2, c3, c4 = st.columns([4, 2, 1, 1])
                    with c1:
                        st.markdown(f"**{i+1}. {rec['Product Name']}**")
                    with c2:
                        st.caption(f"`{rec['ASIN']}`")
                    with c3:
                        st.metric("Confidence", f"{rec['Confidence']:.0%}")
                    with c4:
                        st.metric("Lift", f"{rec['Lift']:.1f}x")

                st.markdown("---")

                fig_rec = go.Figure(go.Bar(
                    x=recs_df.head(10)['Lift'].values,
                    y=[f"{row['Product Name'][:35]} ({row['ASIN']})" for _, row in recs_df.head(10).iterrows()],
                    orientation='h', marker_color='#10b981',
                    text=[f"Conf: {c:.0%}" for c in recs_df.head(10)['Confidence']],
                    textposition='inside',
                ))
                fig_rec.update_layout(
                    title="Recommendation Ranking by Lift",
                    template="plotly_dark", height=430,
                    yaxis=dict(autorange="reversed"),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_rec, use_container_width=True)

                with st.expander("📋 Full Recommendations Table"):
                    display_df = recs_df[['Product Name','ASIN','Confidence','Lift','Support']].copy()
                    display_df['Confidence'] = display_df['Confidence'].apply(lambda x: f"{x:.1%}")
                    display_df['Lift']       = display_df['Lift'].apply(lambda x: f"{x:.2f}x")
                    display_df['Support']    = display_df['Support'].apply(lambda x: f"{x:.4f}")
                    st.dataframe(display_df, use_container_width=True, hide_index=True)
            else:
                st.info("No cross-sell rules found for this product yet. Try running Apriori with lower thresholds.")
    else:
        st.warning("⚠️ Run the Apriori analysis in the 'Association Rules' tab first.")

# ═══════════════════════════════════════════
# TAB 4 — Project Summary
# ═══════════════════════════════════════════
with tab4:
    st.markdown("#### Project Overview & Business Value")

    st.markdown("""
    ### 🎯 Cross-Sell Recommendation System

    **Objective:** Identify cross-sell opportunities from Amazon order data by discovering
    which products are frequently bought together, enabling targeted product recommendations.

    ---

    #### 📌 Method: Association Rules (Apriori Algorithm)

    | Concept | Description |
    |---------|-------------|
    | **Support** | Fraction of orders containing a given item set |
    | **Confidence** | Probability of buying B given A was purchased |
    | **Lift** | How much stronger the rule is vs. random chance (> 1 = useful) |

    ---

    #### 📊 Pipeline
    1. **Data Loading** → CSV order files (2022–2024)
    2. **Filtering** → Shipped orders only, multi-item baskets
    3. **Transaction Encoding** → Binary basket matrix per order
    4. **Apriori** → Mine frequent itemsets (min_support = 0.01)
    5. **Association Rules** → Generate cross-sell rules (min_lift = 1.0)
    6. **Recommender** → ASIN-level cross-sell suggestions

    ---

    #### 💡 Business Actions
    | Action | Description |
    |--------|-------------|
    | **Bundle Packages** | Create product bundles from high-lift pairs |
    | **"Bought Together" Widget** | Show suggestions on product detail pages |
    | **Email Campaigns** | Post-purchase cross-sell follow-up emails |
    | **Listing Optimization** | Surface related products in "Frequently Bought Together" |
    | **Ad Targeting** | Target buyers of A with ads for product B |
    """)

    _sr4 = st.session_state.get('rules')
    _sr4 = _sr4 if _sr4 is not None else precomputed.get("cross_sell_rules.csv")
    if _sr4 is not None:
        st.markdown("#### 📊 Current Rule Statistics")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(f'<div class="kpi-card"><div class="kpi-v">{len(_sr4)}</div><div class="kpi-l">Total Rules</div></div>', unsafe_allow_html=True)
        with c2:
            st.markdown(f'<div class="kpi-card"><div class="kpi-v">{_sr4["confidence"].mean():.1%}</div><div class="kpi-l">Avg Confidence</div></div>', unsafe_allow_html=True)
        with c3:
            st.markdown(f'<div class="kpi-card"><div class="kpi-v">{_sr4["lift"].max():.1f}x</div><div class="kpi-l">Max Lift</div></div>', unsafe_allow_html=True)

    st.markdown("---")
    st.caption("🔧 Deployment: Streamlit  |  Algorithm: Apriori, Association Rules  |  Library: mlxtend")
