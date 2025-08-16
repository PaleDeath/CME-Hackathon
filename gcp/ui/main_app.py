import os
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from google.cloud import bigquery

st.set_page_config(page_title="Proactive Database Capacity Planner (Live on GCP)", layout="wide")

PROJECT_ID = (os.environ.get("GCP_PROJECT") or os.environ.get("PROJECT_ID") or "").strip()
FORECAST_TABLE = (os.environ.get("FORECAST_TABLE") or "").strip()  # e.g., project.dataset.table

if not PROJECT_ID or not FORECAST_TABLE:
    st.warning("Set environment variables GCP_PROJECT (or PROJECT_ID) and FORECAST_TABLE to load live data from BigQuery.")

@st.cache_data(show_spinner=False)
def load_forecast_data(project_id: str, table_id: str) -> pd.DataFrame:
    client = bigquery.Client(project=project_id)
    sql = f"SELECT ds, yhat, yhat_lower, yhat_upper, trend FROM `{table_id}` ORDER BY ds"
    return client.query(sql).to_dataframe()

st.title("Proactive Database Capacity Planner (Live on GCP)")

if PROJECT_ID and FORECAST_TABLE:
    with st.spinner("Loading forecast from BigQuery..."):
        df = load_forecast_data(PROJECT_ID, FORECAST_TABLE)
    if df.empty:
        st.info("No forecast data available.")
    else:
        x = pd.to_datetime(df["ds"]) 
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x, y=df["yhat"], name="Forecast (yhat)", mode="lines"))
        fig.add_trace(go.Scatter(x=x, y=df["yhat_upper"], name="Upper", line=dict(color="rgba(0,0,0,0)"), showlegend=False))
        fig.add_trace(go.Scatter(x=x, y=df["yhat_lower"], name="Confidence", fill="tonexty", fillcolor="rgba(31,119,180,0.2)", line=dict(color="rgba(0,0,0,0)")))
        fig.update_layout(height=450, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Configure GCP_PROJECT/PROJECT_ID and FORECAST_TABLE environment variables to connect to BigQuery.")

