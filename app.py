"""
Smart Roadside Assistance System
Main Streamlit Application
Run with: streamlit run app.py
"""

import os
import sys

# Ensure local utils are importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "utils"))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from predictor import predict

# ════════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ════════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Smart Roadside Assist",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ════════════════════════════════════════════════════════════════════════════════
# CUSTOM CSS
# ════════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700;800&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Sora', sans-serif;
}

/* ── Hero banner ── */
.hero-banner {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    border-radius: 16px;
    padding: 36px 40px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}
.hero-banner::before {
    content: '';
    position: absolute; inset: 0;
    background: repeating-linear-gradient(
        45deg,
        transparent,
        transparent 40px,
        rgba(255,255,255,0.02) 40px,
        rgba(255,255,255,0.02) 80px
    );
}
.hero-title {
    font-size: 2.4rem; font-weight: 800;
    color: #ffffff; margin: 0 0 6px;
    text-shadow: 0 0 40px rgba(100,180,255,0.4);
}
.hero-sub {
    font-size: 1rem; color: rgba(255,255,255,0.65);
    margin: 0;
}

/* ── Cards ── */
.result-card {
    background: #ffffff;
    border-radius: 14px;
    padding: 22px 26px;
    margin-bottom: 16px;
    border: 1.5px solid #eaecf0;
    box-shadow: 0 2px 12px rgba(0,0,0,0.06);
}
.result-card h3 {
    font-size: 0.72rem; font-weight: 600;
    text-transform: uppercase; letter-spacing: 1.2px;
    color: #8492a6; margin: 0 0 8px;
}
.result-card .value {
    font-size: 1.3rem; font-weight: 700; color: #1a202c;
}

/* ── Severity badge ── */
.badge {
    display: inline-block;
    padding: 3px 14px;
    border-radius: 20px;
    font-size: 0.85rem;
    font-weight: 600;
    color: #fff;
}

/* ── Provider card ── */
.provider-card {
    background: #f8fafc;
    border-radius: 12px;
    padding: 16px 20px;
    border: 1px solid #e2e8f0;
    margin-bottom: 10px;
    display: flex;
    align-items: center;
    gap: 14px;
}
.provider-card .pname { font-weight: 700; color: #1a202c; font-size: 1rem; }
.provider-card .pmeta { color: #64748b; font-size: 0.85rem; margin-top: 3px; }
.stars { color: #f59e0b; font-size: 0.9rem; }

/* ── Accuracy pill ── */
.acc-pill {
    display: inline-flex; align-items: center; gap: 6px;
    background: #f0fdf4;
    border: 1px solid #bbf7d0;
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 0.8rem; font-weight: 600; color: #166534;
    margin-right: 8px;
}

/* ── Streamlit tweaks ── */
div[data-testid="stSidebar"] {
    background: #0f172a;
}
div[data-testid="stSidebar"] * {
    color: #e2e8f0 !important;
}
div[data-testid="stSidebar"] .stSelectbox label,
div[data-testid="stSidebar"] .stSlider label,
div[data-testid="stSidebar"] .stCheckbox label {
    color: #94a3b8 !important;
    font-size: 0.8rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.8px !important;
}
div[data-testid="stSidebar"] .stSelectbox > div > div {
    background: #1e293b !important;
    border-color: #334155 !important;
    color: #f1f5f9 !important;
}
.stButton > button {
    background: linear-gradient(135deg, #3b82f6, #6366f1) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 14px 28px !important;
    font-size: 1rem !important;
    font-weight: 700 !important;
    font-family: 'Sora', sans-serif !important;
    width: 100% !important;
    letter-spacing: 0.3px !important;
    box-shadow: 0 4px 20px rgba(99,102,241,0.35) !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 28px rgba(99,102,241,0.45) !important;
}
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# HERO BANNER
# ════════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">🛣️ Smart Roadside Assistance</div>
    <div class="hero-sub">ML-powered vehicle diagnosis · real-time severity detection · nearby service finder</div>
</div>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# SIDEBAR — INPUT FORM
# ════════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🚗 Vehicle Details")
    st.markdown("---")

    vehicle_type = st.selectbox(
        "Vehicle Type",
        ["Car", "Bike", "Truck"],
        index=0,
    )

    st.markdown("---")
    st.markdown("## ⚠️ Symptoms")

    SYMPTOM_OPTIONS = [
        "Engine Not Starting",
        "Overheating",
        "Tire Puncture",
        "Battery Issue",
        "Low Fuel",
        "Strange Noise",
        "Brake Failure",
        "Electrical Fault",
    ]
    symptom = st.selectbox("Primary Symptom", SYMPTOM_OPTIONS, index=0)

    st.markdown("---")
    st.markdown("## 📍 Situation")

    fuel_level = st.slider(
        "Fuel Level (%)",
        min_value=0, max_value=100, value=50,
        help="Drag to set your current fuel level",
    )

    location_type = st.selectbox(
        "Location Type",
        ["City", "Highway", "Rural"],
        index=0,
    )

    time_of_day = st.selectbox(
        "Time of Day",
        ["Morning", "Afternoon", "Evening", "Night"],
        index=0,
    )

    location_text = st.text_input(
        "Your Location (optional)",
        placeholder="e.g. NH-44, Hyderabad",
    )

    st.markdown("---")
    submit = st.button("🔍 Analyse & Get Help")


# ════════════════════════════════════════════════════════════════════════════════
# TABS
# ════════════════════════════════════════════════════════════════════════════════
tab_diagnosis, tab_services, tab_insights = st.tabs(
    ["🩺 Diagnosis", "🔧 Nearby Services", "📊 Model Insights"]
)


# ── Default (no submit yet) ──────────────────────────────────────────────────
if not submit:
    with tab_diagnosis:
        st.info("👈  Fill in the form on the left sidebar and click **Analyse & Get Help** to see your diagnosis.")

    with tab_services:
        st.info("Results will appear here after analysis.")

    with tab_insights:
        # Show static model accuracy info
        st.markdown("### Model Performance")
        acc_data = pd.DataFrame({
            "Target":    ["Issue Detection", "Severity Level", "Emergency Level"],
            "Algorithm": ["Decision Tree", "Random Forest", "Random Forest"],
            "Accuracy":  [1.00, 1.00, 0.97],
        })
        st.dataframe(acc_data, use_container_width=True, hide_index=True)

        fig = px.bar(
            acc_data, x="Target", y="Accuracy",
            color="Algorithm",
            color_discrete_sequence=["#3b82f6", "#6366f1", "#8b5cf6"],
            text="Accuracy",
            title="Classifier Accuracy by Target",
        )
        fig.update_traces(texttemplate="%{text:.0%}", textposition="outside")
        fig.update_layout(
            yaxis_range=[0, 1.1],
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)

        # Dataset distribution
        try:
            df = pd.read_csv(os.path.join(os.path.dirname(__file__), "data", "roadside_data.csv"))
            col1, col2 = st.columns(2)
            with col1:
                fig2 = px.pie(df, names="severity", title="Severity Distribution",
                              color_discrete_sequence=["#27ae60", "#f39c12", "#e74c3c"])
                st.plotly_chart(fig2, use_container_width=True)
            with col2:
                fig3 = px.histogram(df, x="symptom", title="Symptom Frequency",
                                    color_discrete_sequence=["#3b82f6"])
                fig3.update_xaxes(tickangle=30)
                st.plotly_chart(fig3, use_container_width=True)
        except Exception:
            pass

    st.stop()


# ════════════════════════════════════════════════════════════════════════════════
# RUN PREDICTION
# ════════════════════════════════════════════════════════════════════════════════
with st.spinner("🤖 Analysing your situation…"):
    result = predict(vehicle_type, symptom, fuel_level, location_type, time_of_day)

sev_color = result["severity_color"]
emg_icon  = result["emergency_icon"]


# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 — DIAGNOSIS
# ════════════════════════════════════════════════════════════════════════════════
with tab_diagnosis:
    st.success("✅ Analysis complete!")

    # Top KPI row
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="result-card">
            <h3>🔍 Detected Issue</h3>
            <div class="value">{result['issue']}</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="result-card">
            <h3>🚨 Severity</h3>
            <div class="value">
                <span class="badge" style="background:{sev_color}">
                    {result['severity']}
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="result-card">
            <h3>🆘 Emergency Level</h3>
            <div class="value">{emg_icon} {result['emergency']}</div>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown(f"""
        <div class="result-card">
            <h3>💰 Est. Cost</h3>
            <div class="value">{result['cost']}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # Recommended action
    st.markdown(f"""
    ### {result['service_icon']} Recommended Action: **{result['service']}**
    """)

    # Gauge — fuel level
    fig_fuel = go.Figure(go.Indicator(
        mode="gauge+number",
        value=fuel_level,
        title={"text": "Fuel Level (%)"},
        gauge={
            "axis":  {"range": [0, 100]},
            "bar":   {"color": "#3b82f6"},
            "steps": [
                {"range": [0, 20],  "color": "#fee2e2"},
                {"range": [20, 50], "color": "#fef3c7"},
                {"range": [50, 100],"color": "#d1fae5"},
            ],
            "threshold": {
                "line": {"color": "#ef4444", "width": 3},
                "thickness": 0.8,
                "value": 15,
            },
        },
    ))
    fig_fuel.update_layout(height=280, margin={"t":40,"b":20,"l":20,"r":20},
                           paper_bgcolor="rgba(0,0,0,0)")

    col_g, col_info = st.columns([1, 1])
    with col_g:
        st.plotly_chart(fig_fuel, use_container_width=True)

    with col_info:
        st.markdown("#### 📋 Input Summary")
        summary = {
            "Vehicle Type":  vehicle_type,
            "Symptom":       symptom,
            "Location":      f"{location_type}" + (f" — {location_text}" if location_text else ""),
            "Time of Day":   time_of_day,
            "Fuel Level":    f"{fuel_level}%",
        }
        for k, v in summary.items():
            st.markdown(f"**{k}:** {v}")

    # Model accuracy pills
    acc = result["model_accuracy"]
    st.markdown("---")
    st.markdown("#### 🎯 Model Confidence")
    st.markdown(f"""
    <span class="acc-pill">Issue Detection {acc['issue']:.0%}</span>
    <span class="acc-pill">Severity {acc['severity']:.0%}</span>
    <span class="acc-pill">Emergency {acc['emergency']:.0%}</span>
    """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 — NEARBY SERVICES
# ════════════════════════════════════════════════════════════════════════════════
with tab_services:
    st.markdown(f"### {result['service_icon']} Recommended: **{result['service']}**")
    st.markdown(f"Estimated cost: **{result['cost']}**")
    st.markdown("---")

    providers = result["nearby_providers"]
    if providers:
        st.markdown("#### 📍 Nearby Providers")
        for i, p in enumerate(providers, 1):
            stars = "⭐" * int(p["rating"]) + (
                "½" if p["rating"] % 1 >= 0.5 else ""
            )
            st.markdown(f"""
            <div class="provider-card">
                <div style="font-size:2rem">{'🥇' if i==1 else '🥈'}</div>
                <div>
                    <div class="pname">{p['name']}</div>
                    <div class="pmeta">
                        📞 {p['phone']} &nbsp;|&nbsp; 🕐 ETA: <strong>{p['eta']}</strong>
                    </div>
                    <div class="stars">{stars} {p['rating']}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.warning("No nearby providers found for this service type.")

    st.markdown("---")
    st.markdown("#### 🗺️ Mock Location Map")
    # Simulated map data
    map_df = pd.DataFrame({
        "lat": [17.385 + i*0.003 for i in range(len(providers))],
        "lon": [78.4867 + i*0.004 for i in range(len(providers))],
        "name": [p["name"] for p in providers],
    })
    st.map(map_df, zoom=13)

    st.markdown("""
    > 💡 **Note:** This is a demo using dummy provider data.
    > In production, integrate the **Google Maps Places API** for real nearby service providers.
    """)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 — MODEL INSIGHTS
# ════════════════════════════════════════════════════════════════════════════════
with tab_insights:
    st.markdown("### 📊 Model Performance & Dataset Analysis")

    # Accuracy bar chart
    acc = result["model_accuracy"]
    acc_data = pd.DataFrame({
        "Target":    ["Issue Detection", "Severity Level", "Emergency Level"],
        "Algorithm": ["Decision Tree",   "Random Forest",  "Random Forest"],
        "Accuracy":  [acc["issue"], acc["severity"], acc["emergency"]],
    })

    fig_acc = px.bar(
        acc_data, x="Target", y="Accuracy",
        color="Algorithm",
        color_discrete_sequence=["#3b82f6", "#6366f1", "#8b5cf6"],
        text="Accuracy",
        title="Classifier Accuracy by Target",
    )
    fig_acc.update_traces(texttemplate="%{text:.1%}", textposition="outside")
    fig_acc.update_layout(
        yaxis_range=[0, 1.15],
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_acc, use_container_width=True)

    # Dataset distributions
    try:
        df = pd.read_csv(
            os.path.join(os.path.dirname(__file__), "data", "roadside_data.csv")
        )

        col_a, col_b = st.columns(2)
        with col_a:
            fig_sev = px.pie(
                df, names="severity",
                title="Severity Distribution in Training Data",
                color_discrete_sequence=["#27ae60", "#f39c12", "#e74c3c"],
                hole=0.4,
            )
            fig_sev.update_layout(paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_sev, use_container_width=True)

        with col_b:
            fig_sym = px.histogram(
                df, x="symptom",
                title="Symptom Frequency",
                color_discrete_sequence=["#3b82f6"],
            )
            fig_sym.update_xaxes(tickangle=35)
            fig_sym.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_sym, use_container_width=True)

        # Emergency distribution by location
        fig_loc = px.histogram(
            df, x="location_type", color="emergency_level",
            barmode="group",
            title="Emergency Level by Location Type",
            color_discrete_sequence=["#27ae60", "#f59e0b", "#ef4444"],
        )
        fig_loc.update_layout(
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_loc, use_container_width=True)

        # Raw data preview
        with st.expander("📄 View Raw Training Dataset (first 20 rows)"):
            st.dataframe(df.head(20), use_container_width=True, hide_index=True)

    except Exception as e:
        st.warning(f"Could not load dataset for visualisation: {e}")
