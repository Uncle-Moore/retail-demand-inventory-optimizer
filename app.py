import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Demand Forecasting & Inventory Optimization",
    page_icon="📦",
    layout="wide"
)
plt.style.use('seaborn-v0_8-whitegrid')

class NumpyRidge:
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.coef_ = None
        self.intercept_ = 0.0

    def fit(self, X_df, y_series):
        X_mat = np.asarray(X_df, dtype=float)
        y_vec = np.asarray(y_series, dtype=float)
        X_b = np.column_stack([np.ones(X_mat.shape[0]), X_mat])
        reg_matrix = self.alpha * np.eye(X_b.shape[1])
        reg_matrix[0, 0] = 0.0
        weights = np.linalg.solve(X_b.T @ X_b + reg_matrix, X_b.T @ y_vec)
        self.intercept_ = weights[0]
        self.coef_ = weights[1:]
        return self

    def predict(self, X_df):
        X_mat = np.asarray(X_df, dtype=float)
        return np.maximum(0.0, X_mat @ self.coef_ + self.intercept_)

def create_time_features(df):
    data = df.sort_values(["SKU_ID", "Date"]).copy()
    data["Lag_7"] = data.groupby("SKU_ID")["Units_Sold"].shift(7)
    data["Lag_14"] = data.groupby("SKU_ID")["Units_Sold"].shift(14)
    data["Rolling_Mean_7"] = data.groupby("SKU_ID")["Units_Sold"].transform(lambda s: s.shift(1).rolling(7).mean())
    data["Rolling_Std_7"] = data.groupby("SKU_ID")["Units_Sold"].transform(lambda s: s.shift(1).rolling(7).std()).fillna(0)
    data["DayOfWeek"] = data["Date"].dt.dayofweek
    day_of_year = data["Date"].dt.dayofyear
    data["Sin_Yearly"] = np.sin(2 * np.pi * day_of_year / 365.0)
    data["Cos_Yearly"] = np.cos(2 * np.pi * day_of_year / 365.0)
    data["Promo_x_RollMean"] = data["Promo_Flag"] * data["Rolling_Mean_7"]
    data = data.dropna().reset_index(drop=True)
    return data

@st.cache_data
def run_pipeline():
    raw_df = pd.read_csv("retail_inventory_data.csv")
    raw_df["Date"] = pd.to_datetime(raw_df["Date"])
    feat_df = create_time_features(raw_df)

    feature_cols = [
        "Lag_7", "Lag_14", "Rolling_Mean_7", "Rolling_Std_7",
        "Promo_Flag", "Promo_x_RollMean", "Sin_Yearly", "Cos_Yearly"
    ]
    X = pd.get_dummies(feat_df[feature_cols + ["SKU_ID", "DayOfWeek"]], columns=["SKU_ID", "DayOfWeek"], dtype=float)
    y = feat_df["Units_Sold"]

    cutoff_date = feat_df["Date"].quantile(0.85)
    train_mask = feat_df["Date"] <= cutoff_date
    test_mask = feat_df["Date"] > cutoff_date

    model = NumpyRidge(alpha=5.0).fit(X[train_mask], y[train_mask])
    feat_df["Predicted_Demand"] = model.predict(X)

    y_test = y[test_mask]
    y_pred = feat_df.loc[test_mask, "Predicted_Demand"]
    r2 = 1 - (np.sum((y_test - y_pred) ** 2) / np.sum((y_test - np.mean(y_test)) ** 2))
    mae = np.mean(np.abs(y_test - y_pred))
    wape = np.sum(np.abs(y_test - y_pred)) / np.sum(y_test) * 100

    recent_cutoff = feat_df["Date"].max() - pd.Timedelta(days=30)
    recent_df = feat_df[feat_df["Date"] > recent_cutoff]

    sku_summary = recent_df.groupby(
        ["SKU_ID", "Product_Name", "Category", "Unit_Cost", "Unit_Price", "Lead_Time_Days", "Lead_Time_Std", "Current_Stock"]
    ).agg(
        Avg_Daily_Actual=("Units_Sold", "mean"),
        Demand_Std=("Units_Sold", "std"),
        Forecast_Daily_Demand=("Predicted_Demand", "mean"),
        Monthly_Revenue=("Units_Sold", lambda s: s.sum())
    ).reset_index()

    sku_summary["Monthly_Revenue"] = sku_summary["Monthly_Revenue"] * sku_summary["Unit_Price"]
    sku_summary["CV"] = sku_summary["Demand_Std"] / sku_summary["Avg_Daily_Actual"].replace(0, 1)

    sku_summary = sku_summary.sort_values("Monthly_Revenue", ascending=False).reset_index(drop=True)
    sku_summary["Cum_Rev_Pct"] = sku_summary["Monthly_Revenue"].cumsum() / sku_summary["Monthly_Revenue"].sum()
    sku_summary["ABC"] = np.where(sku_summary["Cum_Rev_Pct"] <= 0.70, "A",
                         np.where(sku_summary["Cum_Rev_Pct"] <= 0.90, "B", "C"))
    sku_summary["XYZ"] = np.where(sku_summary["CV"] <= 0.30, "X",
                         np.where(sku_summary["CV"] <= 0.60, "Y", "Z"))
    sku_summary["ABC_XYZ"] = sku_summary["ABC"] + sku_summary["XYZ"]

    return feat_df, sku_summary, r2, mae, wape, cutoff_date

feat_df, sku_base, r2, mae, wape, cutoff_date = run_pipeline()

st.sidebar.header("🎛️ Inventory Policy Controls")
service_level_map = {
    "90% Service Level (Z = 1.28)": 1.28,
    "95% Service Level (Z = 1.65)": 1.65,
    "98% Service Level (Z = 2.05)": 2.05,
    "99% Service Level (Z = 2.33)": 2.33
}
selected_sl = st.sidebar.selectbox("Target In-Stock Service Level", options=list(service_level_map.keys()), index=1)
z_score = service_level_map[selected_sl]

holding_cost_rate = st.sidebar.slider("Annual Holding Cost (% of Unit Cost)", min_value=10, max_value=40, value=20, step=5) / 100.0
cat_filter = st.sidebar.selectbox("Filter by Category", options=["All Categories"] + sorted(sku_base["Category"].unique().tolist()))

st.sidebar.markdown("---")
st.sidebar.caption(
    f"**Forecast Model Accuracy (Unseen Test Period)**\n"
    f"- Test $R^2$: **{r2:.3f}**\n"
    f"- WAPE (Forecast Error): **{wape:.1f}%**\n"
    f"- Daily MAE: **{mae:.1f} units/day**"
)

opt_df = sku_base.copy()
if cat_filter != "All Categories":
    opt_df = opt_df[opt_df["Category"] == cat_filter]

opt_df["Safety_Stock"] = np.ceil(
    z_score * np.sqrt(
        (opt_df["Lead_Time_Days"] * (opt_df["Demand_Std"] ** 2)) +
        ((opt_df["Forecast_Daily_Demand"] ** 2) * (opt_df["Lead_Time_Std"] ** 2))
    )
)
opt_df["Reorder_Point"] = np.ceil((opt_df["Forecast_Daily_Demand"] * opt_df["Lead_Time_Days"]) + opt_df["Safety_Stock"])
opt_df["Days_of_Supply"] = (opt_df["Current_Stock"] / opt_df["Forecast_Daily_Demand"].replace(0, 0.1)).round(1)

opt_df["Recommended_Order_Qty"] = np.where(
    opt_df["Current_Stock"] < opt_df["Reorder_Point"],
    np.ceil((opt_df["Reorder_Point"] - opt_df["Current_Stock"]) + (opt_df["Forecast_Daily_Demand"] * 14)),
    0
)
opt_df["Excess_Units"] = np.maximum(0, opt_df["Current_Stock"] - (opt_df["Reorder_Point"] + opt_df["Forecast_Daily_Demand"] * 21))
opt_df["Trapped_Cash ($)"] = opt_df["Excess_Units"] * opt_df["Unit_Cost"]
opt_df["Stock_Value ($)"] = opt_df["Current_Stock"] * opt_df["Unit_Cost"]

opt_df["Inventory_Status"] = np.where(
    opt_df["Current_Stock"] <= opt_df["Safety_Stock"], "🚨 CRITICAL STOCKOUT RISK",
    np.where(opt_df["Current_Stock"] < opt_df["Reorder_Point"], "⚠️ REORDER NOW",
    np.where(opt_df["Excess_Units"] > 0, "💰 OVERSTOCKED (TRAPPED CASH)", "✅ OPTIMAL"))
)

st.title("📦 Demand Forecasting & Inventory Optimization Engine")
st.markdown(f"Machine-learning demand forecast paired with dynamic **ABC-XYZ Safety Stock optimization** (**Policy:** `{selected_sl}`).")

total_inv_value = opt_df["Stock_Value ($)"].sum()
trapped_cash = opt_df["Trapped_Cash ($)"].sum()
stockout_skus = (opt_df["Current_Stock"] < opt_df["Reorder_Point"]).sum()
annual_holding_cost = total_inv_value * holding_cost_rate

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Inventory Value", f"${total_inv_value:,.0f}", f"${annual_holding_cost:,.0f}/yr Holding Cost")
k2.metric("SKUs Below Reorder Point", f"{stockout_skus} of {len(opt_df)} SKUs", "Immediate PO Required" if stockout_skus > 0 else "All Covered", delta_color="inverse")
k3.metric("Trapped Cash in Overstock", f"${trapped_cash:,.0f}", f"{(trapped_cash/total_inv_value*100):.1f}% of Stock Value" if total_inv_value else "0%", delta_color="inverse")
k4.metric("Forecast Accuracy (1 - WAPE)", f"{100 - wape:.1f}%", f"Test R² = {r2:.2f}")

st.markdown("---")

col1, col2 = st.columns(2)
with col1:
    st.subheader("1. Actual vs. Predicted Daily Demand (Last 90 Days)")
    selected_sku = st.selectbox("Select SKU to Inspect Forecast Trajectory:", options=opt_df["SKU_ID"] + " - " + opt_df["Product_Name"])
    sku_code = selected_sku.split(" - ")[0]
    sku_ts = feat_df[feat_df["SKU_ID"] == sku_code].tail(90)

    fig1, ax1 = plt.subplots(figsize=(8, 4.5))
    ax1.plot(sku_ts["Date"], sku_ts["Units_Sold"], label="Actual Daily Sales", color="#34495e", alpha=0.65)
    ax1.plot(sku_ts["Date"], sku_ts["Predicted_Demand"], label="ML Forecast", color="#e74c3c", linewidth=2)
    ax1.axvline(cutoff_date, color="#2ecc71", linestyle="--", label="Train/Test Split")
    ax1.set_ylabel("Units Sold / Day")
    ax1.tick_params(axis="x", rotation=30)
    ax1.legend()
    st.pyplot(fig1)

with col2:
    st.subheader("2. Current Stock vs. Optimal Reorder Point (ROP)")
    fig2, ax2 = plt.subplots(figsize=(8, 5.2))
    plot_inv = opt_df.sort_values("Days_of_Supply")
    y_pos = np.arange(len(plot_inv))
    ax2.barh(y_pos - 0.18, plot_inv["Current_Stock"], height=0.35, label="Current Stock on Hand", color="#3498db")
    ax2.barh(y_pos + 0.18, plot_inv["Reorder_Point"], height=0.35, label="Optimal Reorder Point (ROP)", color="#f39c12")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(plot_inv["Product_Name"])
    ax2.set_xlabel("Units")
    ax2.legend()
    st.pyplot(fig2)

st.markdown("---")
st.subheader("📋 Executive Replenishment & Working Capital Action Table")

display_cols = [
    "SKU_ID", "Product_Name", "ABC_XYZ", "Inventory_Status",
    "Forecast_Daily_Demand", "Lead_Time_Days", "Current_Stock",
    "Safety_Stock", "Reorder_Point", "Recommended_Order_Qty", "Trapped_Cash ($)"
]
formatted_table = opt_df[display_cols].copy()
formatted_table["Forecast_Daily_Demand"] = formatted_table["Forecast_Daily_Demand"].round(1)
formatted_table["Trapped_Cash ($)"] = formatted_table["Trapped_Cash ($)"].round(0)

st.dataframe(formatted_table, use_container_width=True, hide_index=True)

csv_bytes = formatted_table.to_csv(index=False).encode("utf-8")
st.download_button(
    label="⬇️ Download Automated Purchase Order & Overstock Report (CSV)",
    data=csv_bytes,
    file_name="Inventory_Replenishment_Plan.csv",
    mime="text/csv"
)
