import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="RetailPulse AI", page_icon="📊", layout="wide")

# --- DATA LOADING (Cached for speed) ---
@st.cache_data
def load_rfm():
    return pd.read_csv("data/exports/rfm_clusters.csv")

@st.cache_data
def load_forecast():
    return pd.read_csv("data/exports/demand_forecast.csv")

@st.cache_data
def load_inventory():
    return pd.read_csv("data/exports/inventory_risk.csv")

try:
    rfm_df = load_rfm()
    forecast_df = load_forecast()
    inventory_df = load_inventory()
except FileNotFoundError:
    st.error("❌ Data files not found. Please run the data science scripts first.")
    st.stop()

# --- SIDEBAR NAVIGATION ---
st.sidebar.image("https://cdn-icons-png.flaticon.com/512/2800/2800209.png", width=50)
st.sidebar.title("RetailPulse AI")
st.sidebar.markdown("Executive Dashboard")
page = st.sidebar.radio("Go to:", ["👥 Customer Analytics", "📈 Demand Forecasting", "📦 Inventory Optimization"])

# -----------------------------------------
# PAGE 1: CUSTOMER ANALYTICS
# -----------------------------------------
if page == "👥 Customer Analytics":
    st.title("👥 Customer Segmentation & Churn Risk")
    st.markdown("Powered by RFM Analysis and K-Means Clustering.")
    
    # KPI Metric Cards
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Unique Customers", f"{len(rfm_df):,}")
    col2.metric("Champions (VIPs)", f"{len(rfm_df[rfm_df['Segment'] == 'Champions']):,}")
    col3.metric("At-Risk Customers", f"{len(rfm_df[rfm_df['Segment'] == 'At-Risk']):,}")
    
    # Interactive Donut Chart
    st.subheader("Customer Distribution")
    segment_counts = rfm_df['Segment'].value_counts().reset_index()
    segment_counts.columns = ['Segment', 'Count']
    
    fig = px.pie(
        segment_counts, 
        values='Count', 
        names='Segment', 
        hole=0.4,
        color='Segment', 
        color_discrete_map={'Champions':'#28a745', 'Loyal':'#17a2b8', 'Hibernating':'#6c757d', 'At-Risk':'#dc3545'}
    )
    st.plotly_chart(fig, use_container_width=True)

# -----------------------------------------
# PAGE 2: DEMAND FORECASTING
# -----------------------------------------
elif page == "📈 Demand Forecasting":
    st.title("📈 30-Day Revenue Forecast")
    st.markdown("Powered by Meta's Prophet Time-Series AI.")
    
    forecast_df['ds'] = pd.to_datetime(forecast_df['ds'])
    
    # Interactive Line Chart with Confidence Intervals
    fig = go.Figure()
    # Predicted Line
    fig.add_trace(go.Scatter(x=forecast_df['ds'], y=forecast_df['yhat'], mode='lines', name='Forecasted Sales (£)', line=dict(color='#007bff', width=3)))
    # Confidence Interval Upper/Lower
    fig.add_trace(go.Scatter(x=forecast_df['ds'], y=forecast_df['yhat_upper'], fill=None, mode='lines', line_color='rgba(0,0,255,0)', showlegend=False))
    fig.add_trace(go.Scatter(x=forecast_df['ds'], y=forecast_df['yhat_lower'], fill='tonexty', mode='lines', line_color='rgba(0,0,255,0)', name='Confidence Interval', fillcolor='rgba(0,123,255,0.2)'))
    
    fig.update_layout(xaxis_title="Date", yaxis_title="Predicted Revenue (£)", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

# -----------------------------------------
# PAGE 3: INVENTORY OPTIMIZATION
# -----------------------------------------
elif page == "📦 Inventory Optimization":
    st.title("📦 Supply Chain Risk Monitor")
    st.markdown("Automated Reorder Points based on Lead Time and Sales Velocity.")
    
    st.subheader("Top Critical Inventory Alerts")
    
    # Clean up the table for the UI
    ui_df = inventory_df.copy()
    ui_df['AvgDailySales'] = ui_df['AvgDailySales'].round(2)
    ui_df['SafetyStock'] = ui_df['SafetyStock'].astype(int)
    ui_df['ReorderPoint'] = ui_df['ReorderPoint'].astype(int)
    
    # Display an interactive dataframe
    st.dataframe(
        ui_df[['Description', 'TotalUnitsSold', 'AvgDailySales', 'SafetyStock', 'ReorderPoint']].head(100), 
        use_container_width=True,
        hide_index=True
    )