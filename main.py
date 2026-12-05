"""
Streamlit Workflow & Data Visualization Demo
===========================================
This app demonstrates how Streamlit works:
1. Reactive Execution: Every widget interaction re-runs the script from top to bottom.
2. Layouts: Sidebars, columns, expanders, tabs, and metric cards.
3. Visualization:
   - Native Streamlit charts (line, bar, area, scatter)
   - Matplotlib & Seaborn plots (st.pyplot)
   - Interactive Plotly figures (st.plotly_chart)
4. State Management: Using st.session_state to retain state across re-runs.

Run this application manually with:
    streamlit run main.py
"""

from datetime import date, timedelta
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
import streamlit as st

# ==========================================
# 1. Page Configuration (Must be first Streamlit call)
# ==========================================
st.set_page_config(
    page_title="Streamlit Workflow & Visualizations",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================
# 2. Sidebar: Interactive User Inputs
# ==========================================
st.sidebar.header("⚙️ Controls & Parameters")
st.sidebar.markdown(
    """
    *Notice: Whenever you adjust any control here, Streamlit re-runs the entire script 
    with the new values automatically.*
    """
)

# Slider to choose number of data points
num_points = st.sidebar.slider(
    "Number of Data Points:", min_value=20, max_value=300, value=100, step=10
)

# Category filter
selected_category = st.sidebar.selectbox(
    "Choose Primary Category:",
    options=["All", "Technology", "Healthcare", "Finance"],
    index=0,
)

# Seed selection for reproducibility
random_seed = st.sidebar.number_input("Random Seed:", min_value=0, max_value=999, value=42)

# Checkbox toggle to inspect raw data table
show_raw_data = st.sidebar.checkbox("Show Raw Data Table", value=False)


# ==========================================
# 3. Data Generation (Helper Function)
# ==========================================
# st.cache_data caches results so data isn't regenerated needlessly unless inputs change
@st.cache_data
def generate_sample_data(n_samples: int, seed: int):
    np.random.seed(seed)
    base_date = date.today() - timedelta(days=n_samples)
    dates = [base_date + timedelta(days=i) for i in range(n_samples)]
    
    categories = ["Technology", "Healthcare", "Finance"]
    
    df = pd.DataFrame({
        "Date": dates,
        "Category": np.random.choice(categories, size=n_samples),
        "Revenue": np.random.normal(loc=12000, scale=3000, size=n_samples).round(2),
        "Users": np.random.poisson(lam=450, size=n_samples),
        "Growth_Rate": np.random.uniform(-5.0, 15.0, size=n_samples).round(2),
    })
    
    # Cumulative revenue for trendlines
    df["Cumulative_Revenue"] = df["Revenue"].cumsum()
    return df

# Generate data
data = generate_sample_data(num_points, random_seed)

# Filter by category if chosen
if selected_category != "All":
    filtered_data = data[data["Category"] == selected_category]
else:
    filtered_data = data


# ==========================================
# 4. Header & Top Metrics
# ==========================================
st.title("📊 Understanding the Streamlit Workflow")
st.markdown(
    """
    Welcome! This dashboard is designed to help you understand **how Streamlit components, 
    data pipelines, and charting libraries** integrate seamlessly.
    """
)

# Layout: 4 KPI metric columns
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        label="Total Records",
        value=len(filtered_data),
        delta=f"{len(filtered_data) - num_points}" if selected_category != "All" else "Total",
    )

with col2:
    avg_revenue = filtered_data["Revenue"].mean()
    st.metric(
        label="Average Revenue",
        value=f"${avg_revenue:,.2f}",
        delta="+4.2% vs last month",
    )

with col3:
    total_users = filtered_data["Users"].sum()
    st.metric(
        label="Total Active Users",
        value=f"{total_users:,}",
        delta="12% growth",
    )

with col4:
    avg_growth = filtered_data["Growth_Rate"].mean()
    st.metric(
        label="Avg Growth Rate",
        value=f"{avg_growth:.1f}%",
        delta=f"{avg_growth - 5.0:.1f}% target diff",
    )

st.divider()

# Optional Raw Data display
if show_raw_data:
    st.subheader("📋 Raw Dataset Preview")
    st.dataframe(filtered_data, use_container_width=True)
    st.divider()


# ==========================================
# 5. Visualizations in Tabs
# ==========================================
tab_native, tab_mpl, tab_plotly, tab_workflow = st.tabs([
    "📈 Native Streamlit Charts",
    "🎨 Matplotlib & Seaborn",
    "✨ Interactive Plotly",
    "🧠 Streamlit Workflow & State",
])

# ------------------------------------------
# TAB 1: Native Streamlit Charts
# ------------------------------------------
with tab_native:
    st.subheader("Fast & Clean Native Charts")
    st.caption("Native charts (`st.line_chart`, `st.bar_chart`, etc.) are powered by Altair under the hood.")
    
    col_a, col_b = st.columns(2)
    
    with col_a:
        st.markdown("**Cumulative Revenue Over Time (`st.line_chart`)**")
        st.line_chart(filtered_data, x="Date", y="Cumulative_Revenue", color="Category")
    
    with col_b:
        st.markdown("**User Acquisition Volume (`st.bar_chart`)**")
        st.bar_chart(filtered_data, x="Date", y="Users")
    
    col_c, col_d = st.columns(2)
    
    with col_c:
        st.markdown("**Revenue Distribution (`st.area_chart`)**")
        st.area_chart(filtered_data, x="Date", y="Revenue")
        
    with col_d:
        st.markdown("**Revenue vs Users (`st.scatter_chart`)**")
        st.scatter_chart(filtered_data, x="Users", y="Revenue", color="Category", size="Growth_Rate")

# ------------------------------------------
# TAB 2: Matplotlib & Seaborn
# ------------------------------------------
with tab_mpl:
    st.subheader("Static Publication-Quality Visuals")
    st.caption("Render standard Python figures using `st.pyplot(fig)`.")
    
    col_m1, col_m2 = st.columns(2)
    
    with col_m1:
        st.markdown("**Revenue Distribution & KDE (Seaborn)**")
        fig1, ax1 = plt.subplots(figsize=(7, 4.5))
        sns.histplot(filtered_data["Revenue"], kde=True, ax=ax1, color="#4F46E5", bins=20)
        ax1.set_title("Revenue Frequency & Density")
        ax1.set_xlabel("Revenue ($)")
        ax1.set_ylabel("Count")
        st.pyplot(fig1)
        plt.close(fig1)  # Good practice to free memory
    
    with col_m2:
        st.markdown("**Metric Correlation Matrix (Heatmap)**")
        fig2, ax2 = plt.subplots(figsize=(7, 4.5))
        numeric_cols = filtered_data[["Revenue", "Users", "Growth_Rate", "Cumulative_Revenue"]]
        sns.heatmap(numeric_cols.corr(), annot=True, cmap="mako", fmt=".2f", ax=ax2)
        ax2.set_title("Correlation Heatmap")
        st.pyplot(fig2)
        plt.close(fig2)

# ------------------------------------------
# TAB 3: Interactive Plotly Charts
# ------------------------------------------
with tab_plotly:
    st.subheader("Interactive Visualizations with Plotly")
    st.caption("Interact with tooltips, zoom, pan, and hover via `st.plotly_chart`.")
    
    col_p1, col_p2 = st.columns(2)
    
    with col_p1:
        fig_scatter = px.scatter(
            filtered_data,
            x="Users",
            y="Revenue",
            color="Category",
            size=np.abs(filtered_data["Growth_Rate"]) + 1,
            hover_data=["Date", "Growth_Rate"],
            title="Revenue vs Active Users (Bubble Chart)",
            template="plotly_dark",
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
    
    with col_p2:
        fig_box = px.box(
            filtered_data,
            x="Category",
            y="Revenue",
            color="Category",
            points="all",
            title="Revenue Distribution by Category",
            template="plotly_dark",
        )
        st.plotly_chart(fig_box, use_container_width=True)

# ------------------------------------------
# TAB 4: Streamlit Workflow & Session State
# ------------------------------------------
with tab_workflow:
    st.subheader("How Does Streamlit Work Under the Hood?")
    
    st.markdown(
        """
        1. **Top-to-Bottom Execution**: 
           When you interact with a slider, selectbox, or button, Streamlit reruns 
           your script from line 1 down to the end.
        2. **Session State (`st.session_state`)**:
           Variables normally reset on rerun. `st.session_state` allows you to preserve 
           values across runs (e.g. counters, login status, user form steps).
        3. **Caching (`@st.cache_data`)**:
           Heavy tasks like fetching APIs, reading CSVs, or model inference are cached 
           so they don't slow down the UI on every click.
        """
    )
    
    st.write("---")
    st.subheader("Interactive State Demo")
    
    # Initialize session state counter if it doesn't exist
    if "click_count" not in st.session_state:
        st.session_state.click_count = 0
        
    btn_col1, btn_col2, btn_col3 = st.columns([1, 1, 3])
    
    with btn_col1:
        if st.button("➕ Increment Counter"):
            st.session_state.click_count += 1
            
    with btn_col2:
        if st.button("🔄 Reset Counter"):
            st.session_state.click_count = 0
            
    with btn_col3:
        st.info(f"Current Value in `st.session_state.click_count`: **{st.session_state.click_count}**")

# ==========================================
# 6. Footer / Learning Summary
# ==========================================
st.divider()
with st.expander("💡 Quick Reference Cheat Sheet for Streamlit"):
    st.markdown(
        """
        | Command | Purpose |
        | :--- | :--- |
        | `st.set_page_config()` | Set browser tab title, icon, and wide/centered layout |
        | `st.sidebar.<widget>()` | Places widgets inside the collapsible side panel |
        | `st.columns(n)` | Arranges content into `n` horizontal columns |
        | `st.tabs([...])` | Organizes content into switchable tabs |
        | `st.metric()` | Displays styled KPI numbers with upward/downward delta arrows |
        | `st.line_chart()`, `st.bar_chart()` | Fast built-in charting |
        | `st.pyplot(fig)` | Embeds Matplotlib / Seaborn figures |
        | `st.plotly_chart(fig)` | Embeds interactive Plotly visualizations |
        | `st.session_state` | Preserves variables between reruns |
        | `@st.cache_data` | Caches computational functions or dataset loading |
        """
    )
