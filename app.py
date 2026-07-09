import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings = __import__("warnings")
warnings.filterwarnings("ignore")

plt.style.use("ggplot")
st.set_page_config(
    page_title="Retail Sales Forecasting Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)
st.markdown("""
<style>

/* Hide Streamlit Branding */
#MainMenu {visibility:hidden;}
footer {visibility:hidden;}
header {visibility:hidden;}



/* Sidebar */
section[data-testid="stSidebar"]{
    background-color:#1f2937;
}

section[data-testid="stSidebar"] *{
    color:white;
}

/* Page Title */
.main-title{
    font-size:42px;
    font-weight:700;
    
    margin-bottom:5px;
}

.subtitle{
    
    font-size:18px;
    margin-bottom:25px;
}


/* Section Header */

.section-header{

    font-size:24px;

    font-weight:bold;


    margin-top:10px;

    margin-bottom:10px;

}

</style>
""",unsafe_allow_html=True)
@st.cache_data
def load_data():

    df = pd.read_csv("train.csv")

    df["Order Date"] = pd.to_datetime(
        df["Order Date"],
        dayfirst=True
    )

    df["Ship Date"] = pd.to_datetime(
        df["Ship Date"],
        dayfirst=True
    )

    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.month
    df["Month Name"] = df["Order Date"].dt.month_name()

    return df


sales_df = load_data()
st.sidebar.image(
    "https://img.icons8.com/color/96/combo-chart.png",
    width=80
)

st.sidebar.title("📊 Retail Analytics")

st.sidebar.markdown("────────────────")
page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Sales Overview",
        "📈 Forecast Explorer",
        "🚨 Anomaly Report",
        "📦 Product Demand Segments"
    ]
)

st.sidebar.markdown("────────────────")
st.sidebar.markdown("### 🤖 Best Model")
st.sidebar.markdown("XGBoost")

st.sidebar.markdown("────────────────")
st.sidebar.markdown("### 📈 Performance")
st.sidebar.markdown("""
- **MAE:** 14,163
- **RMSE:** 19,267
- **MAPE:** 13%
""")

st.sidebar.markdown("---")
st.markdown(
"""
<div class="main-title">
📊 Retail Sales Forecasting Dashboard
</div>

<div class="subtitle">

Demand Forecasting • Time Series Analysis • Inventory Intelligence

</div>

""",
unsafe_allow_html=True
)
st.markdown(
    """
    Analyze sales trends, forecast future demand,
    detect unusual sales behaviour and explore
    product demand segments.
    """
)

st.divider()
if page == "🏠 Sales Overview":
        total_sales = sales_df["Sales"].sum()
        total_orders = sales_df["Order ID"].nunique()
        average_order = sales_df["Sales"].mean()

        col1, col2, col3 = st.columns(3)
        col1.metric("💰 Total Sales", f"${total_sales:,.0f}")
        col2.metric("📦 Orders", f"{total_orders:,}")
        col3.metric("📈 Avg Order Value", f"${average_order:.2f}")

        st.markdown(
            '<p class="section-header">📊 Total Sales by Year</p>',
            unsafe_allow_html=True
        )

        yearly_sales = (
            sales_df
            .groupby("Year")["Sales"]
            .sum()
        )

        fig, ax = plt.subplots(figsize=(8, 4))
        fig.patch.set_alpha(0)
        ax.set_facecolor("none")
        ax.bar(
            yearly_sales.index.astype(str),
            yearly_sales.values,
            color="#4f46e5",
            edgecolor="none",
            width=0.6
        )
        ax.set_xlabel("Year")
        ax.set_ylabel("Sales ($)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)

        st.markdown(
            '<p class="section-header">📈 Monthly Sales Trend</p>',
            unsafe_allow_html=True
        )
        monthly_sales = (
            sales_df
            .groupby("Order Date")["Sales"]
            .sum()
            .resample("ME")
            .sum()
        )

        fig, ax = plt.subplots(figsize=(12, 4))
        fig.patch.set_alpha(0)
        ax.set_facecolor("none")
        ax.plot(
            monthly_sales.index,
            monthly_sales.values,
            color="#0ea5e9",
            linewidth=2.5,
            marker="o",
            markersize=4,
            markerfacecolor="#4f46e5"
        )
        ax.fill_between(
            monthly_sales.index,
            monthly_sales.values,
            color="#0ea5e9",
            alpha=0.1
        )
        ax.set_xlabel("Date")
        ax.set_ylabel("Sales ($)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)

        st.markdown(
            '<p class="section-header">🔍 Sales by Region and Category</p>',
            unsafe_allow_html=True
        )
        left, right = st.columns(2)
        region = left.selectbox(
            "Select Region",
            ["All"] + sorted(sales_df["Region"].unique())
        )
        category = right.selectbox(
            "Select Category",
            ["All"] + sorted(sales_df["Category"].unique())
        )

        filtered_df = sales_df.copy()
        if region != "All":
            filtered_df = filtered_df[filtered_df["Region"] == region]
        if category != "All":
            filtered_df = filtered_df[filtered_df["Category"] == category]

        filtered_sales = (
            filtered_df
            .groupby("Sub-Category")["Sales"]
            .sum()
            .sort_values()
        )

        fig, ax = plt.subplots(figsize=(10, 6))
        fig.patch.set_alpha(0)
        ax.set_facecolor("none")
        colors = sns.color_palette("light:#4f46e5", len(filtered_sales))
        ax.barh(
            filtered_sales.index,
            filtered_sales.values,
            color=colors,
            edgecolor="none",
            height=0.7
        )
        ax.set_xlabel("Sales ($)")
        ax.set_ylabel("Sub-Category")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="x", alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)

        st.markdown(
            '<p class="section-header">📋 Filtered Sales Data</p>',
            unsafe_allow_html=True
        )

        st.dataframe(
            filtered_df[
                [
                    "Order Date",
                    "Region",
                    "Category",
                    "Sub-Category",
                    "Sales"
                ]
            ],
            use_container_width=True,
            hide_index=True,
            height=350 if len(filtered_df) > 10 else None
        )
# ===========================
# PAGE 2 - FORECAST EXPLORER
# ===========================

elif page == "📈 Forecast Explorer":

    st.header("📈 Forecast Explorer")

    st.markdown(
        """
        Explore the **next 3-month sales forecast** generated using the
        **XGBoost model**, which achieved the best forecasting performance
        among all evaluated models.
        """
    )

    # Load forecast table
    forecast_df = pd.read_csv("forecast_table.csv")

    # Forecast inputs on one line using columns
    col1, col2 = st.columns(2)
    with col1:
        forecast_type = st.radio(
            "Forecast By",
            ["Category", "Region"],
            horizontal=True
        )
        if forecast_type == "Category":
            segment = st.selectbox(
                "Select Category",
                ["Furniture", "Technology", "Office Supplies"]
            )
        else:
            segment = st.selectbox(
                "Select Region",
                ["West", "East"]
            )
    with col2:
        horizon = st.slider(
            "Forecast Horizon (Months)",
            min_value=1,
            max_value=3,
            value=3
        )

    # Filter required months
    forecast_display = forecast_df.iloc[:horizon].copy()

    # KPI Cards
    st.markdown(
        '<p class="section-header">📊 Model Performance</p>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Best Model",
        "XGBoost"
    )

    col2.metric(
        "MAE",
        "14,163"
    )

    col3.metric(
        "RMSE",
        "19,267"
    )

    st.divider()

    st.markdown(
        f'<p class="section-header">🔮 Forecast for {segment}</p>',
        unsafe_allow_html=True
    )

    # Forecast Line Chart
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")

    ax.plot(
        forecast_display["Month"],
        forecast_display[segment],
        marker="o",
        markersize=6,
        linewidth=2.5,
        color="#f59e0b",
        label="Forecasted Sales"
    )
    ax.fill_between(
        forecast_display["Month"],
        forecast_display[segment],
        color="#f59e0b",
        alpha=0.1
    )

    ax.set_xlabel("Forecast Month")
    ax.set_ylabel("Predicted Sales ($)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.3)

    plt.xticks(rotation=20)
    plt.tight_layout()

    st.pyplot(fig)

    st.divider()

    st.markdown(
        '<p class="section-header">📅 Forecast Values</p>',
        unsafe_allow_html=True
    )

    display_table = forecast_display[
        ["Month", segment]
    ].rename(
        columns={
            "Month": "Forecast Month",
            segment: "Predicted Sales ($)"
        }
    )

    st.dataframe(
        display_table,
        use_container_width=True,
        hide_index=True
    )

    csv = display_table.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download Forecast",
        data=csv,
        file_name=f"{segment}_forecast.csv",
        mime="text/csv"
    )

    st.info(
        """
        **Model Used:** XGBoost Regressor

        The XGBoost model produced the lowest forecasting error among
        all evaluated models and was therefore selected for deployment.
        The forecasts shown above represent the predicted sales for the
        selected category or region over the chosen forecast horizon.
        """
    )
# ==========================
# PAGE 3 - ANOMALY REPORT
# ==========================

elif page == "🚨 Anomaly Report":

    st.header("🚨 Sales Anomaly Report")

    st.markdown(
        """
        This page displays the weekly sales anomalies detected using the
        **Isolation Forest algorithm**. These unusual sales patterns may
        represent promotional campaigns, festive seasons, bulk purchases,
        inventory shortages, or unexpected market events.
        """
    )

    st.markdown(
        '<p class="section-header">🚨 Weekly Sales Anomaly Detection</p>',
        unsafe_allow_html=True
    )

    st.image(
        "charts/isolation_forest_anomalies.png",
        use_container_width=True
    )

    st.divider()

    st.markdown(
        '<p class="section-header">🚨 Detected Anomalies</p>',
        unsafe_allow_html=True
    )

    anomalies = pd.read_csv("anomalies.csv")

    anomalies["Week"] = pd.to_datetime(
        anomalies["Week"]
    )

    anomalies["Week"] = anomalies["Week"].dt.strftime("%d-%b-%Y")

    anomalies = anomalies.rename(
        columns={
            "Week": "Date",
            "Sales": "Sales ($)"
        }
    )

    st.dataframe(
        anomalies,
        use_container_width=True,
        hide_index=True,
        height=350 if len(anomalies) > 10 else None
    )

    st.divider()

    st.markdown(
        '<p class="section-header">📋 Summary</p>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Anomalies",
        len(anomalies)
    )

    col2.metric(
        "Detection Method",
        "Isolation Forest"
    )

    st.divider()

    with st.expander("💡 Business Insights"):
        st.success(
            """
            • High sales anomalies generally correspond to festive seasons,
            promotional campaigns, or bulk customer purchases.

            • Low sales anomalies may indicate seasonal slowdowns,
            inventory shortages, or temporary reductions in customer demand.

            • Monitoring these unusual weeks enables businesses to improve
            inventory planning, optimize stock allocation, and prepare for
            future demand fluctuations.
            """
        )

    csv = anomalies.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download Anomaly Report",
        data=csv,
        file_name="anomaly_report.csv",
        mime="text/csv"
    )
# ==================================
# PAGE 4 - PRODUCT DEMAND SEGMENTS
# ==================================

elif page == "📦 Product Demand Segments":

    st.header("📦 Product Demand Segmentation")

    st.markdown(
        """
        Product sub-categories were segmented using the **K-Means Clustering**
        algorithm based on:

        - Total Sales
        - Growth Rate
        - Sales Volatility
        - Average Order Value

        The Elbow Method identified **4 optimal clusters**.
        """
    )

    st.markdown(
        '<p class="section-header">📊 Demand Segment Visualization</p>',
        unsafe_allow_html=True
    )
    st.image(
        "charts/product_clusters.png",
        use_container_width=True
    )

    st.divider()

    cluster_df = pd.read_csv("cluster_data.csv")

    st.markdown(
        '<p class="section-header">📦 Product Demand Segments</p>',
        unsafe_allow_html=True
    )

    st.dataframe(
        cluster_df[
            [
                "Sub-Category",
                "Demand Segment",
                "Total Sales",
                "Growth Rate",
                "Average Order Value"
            ]
        ],
        use_container_width=True,
        hide_index=True,
        height=350 if len(cluster_df) > 10 else None
    )

    st.divider()

    st.markdown(
        '<p class="section-header">📦 Products in Each Demand Segment</p>',
        unsafe_allow_html=True
    )

    segment_summary = (
        cluster_df
        .groupby("Demand Segment")["Sub-Category"]
        .apply(lambda x: ", ".join(sorted(x)))
        .reset_index()
    )

    st.dataframe(
        segment_summary,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.markdown(
        '<p class="section-header">📋 Recommended Stocking Strategy</p>',
        unsafe_allow_html=True
    )

    strategy = pd.DataFrame({

        "Demand Segment":[
            "Core Revenue Products",
            "Premium Revenue Drivers",
            "Emerging Growth Products",
            "At-Risk Products"
        ],

        "Recommended Strategy":[
            "Maintain high inventory levels with automatic replenishment and safety stock.",
            "Keep moderate inventory levels. Monitor demand carefully because each sale has a high revenue impact.",
            "Increase inventory gradually while monitoring future demand trends.",
            "Maintain conservative inventory levels. Avoid overstocking and review product performance regularly."
        ]

    })

    st.dataframe(
        strategy,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    col1, col2 = st.columns(2)

    col1.metric(
        "Clustering Algorithm",
        "K-Means"
    )

    col2.metric(
        "Optimal Clusters",
        "4"
    )

    with st.expander("💡 Business Insights"):
        st.success(
            """
            The clustering results help identify which products should receive
            priority during inventory planning.

            • Core Revenue Products should always remain well stocked.

            • Premium High-Value Products require careful monitoring because
            individual orders contribute significantly to revenue.

            • Emerging Growth Products represent future opportunities and
            should be monitored for increasing demand.

            • At-Risk Products should be stocked conservatively to reduce
            excess inventory and holding costs.
            """
        )

    csv = cluster_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download Cluster Report",
        data=csv,
        file_name="product_segments.csv",
        mime="text/csv"
    )
st.markdown("---")

st.caption(
"""
Developed by **Kunal Jhindal**

Retail Sales Forecasting Dashboard

GitHub:
https://github.com/kjuhi-18/Sales-Forecasting
"""
)