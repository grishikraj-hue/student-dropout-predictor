# C:\mini-project\app.py
# Responsive + Analytics-enhanced Streamlit frontend (Full-page responsive layout)
import streamlit as st
import pandas as pd
import requests
import altair as alt
import numpy as np
from typing import Optional

# --- Configuration (Backend Link Intact) ---
FASTAPI_BASE_URL = "http://127.0.0.1:8000"

# --- Fetch Functions (API-first; fallback to simulated) ---
@st.cache_data
def fetch_risk_distribution():
    """Fetch historical risk distribution from FastAPI. Endpoint expected: /risk_distribution_data"""
    try:
        response = requests.get(f"{FASTAPI_BASE_URL}/risk_distribution_data", timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.session_state['fastapi_status'] = f"🔴 Backend Error (risk_distribution): {e}"
        return None

@st.cache_data
def fetch_model_insights():
    """
    Fetch model insights from FastAPI. Expected endpoint: /model_insights
    Response expected to contain:
      - feature_importance: list of {feature: str, importance: float}
      - confusion_matrix: 2D list or dict-like
      - roc: dict with 'fpr' and 'tpr' lists
    If endpoint missing or fails, this returns None.
    """
    try:
        response = requests.get(f"{FASTAPI_BASE_URL}/model_insights", timeout=5)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.session_state['fastapi_status'] = f"🔴 Backend Error (model_insights): {e}"
        return None

def predict_new_student(data_dict: dict) -> Optional[dict]:
    """Send new student data to FastAPI /predict endpoint and return JSON response."""
    try:
        response = requests.post(f"{FASTAPI_BASE_URL}/predict", json=data_dict, timeout=10)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException:
        st.session_state['fastapi_status'] = "🔴 Prediction Error (Check Server)"
        return None

# --- Custom CSS: Responsive & Modern UI (Full-page layout) ---
st.markdown(
    """
    <style>
    /* Background + fonts */
    body {
        background: linear-gradient(135deg, #f9fafb, #eef2ff);
        font-family: 'Inter', sans-serif;
    }
    /* Top input container styling */
    .input-card {
        background: rgba(255,255,255,0.85);
        border-radius: 12px;
        padding: 18px;
        box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
        margin-bottom: 18px;
    }
    /* Risk card */
    .risk-card {
        border-radius: 14px;
        padding: 24px;
        color: white;
        text-align: center;
        transition: transform .15s ease, box-shadow .15s ease;
    }
    .risk-card:hover { transform: translateY(-3px); box-shadow: 0 10px 30px rgba(2,6,23,0.12); }
    .low-risk { background: linear-gradient(135deg, #22c55e, #16a34a); }
    .med-risk { background: linear-gradient(135deg, #f59e0b, #d97706); }
    .high-risk { background: linear-gradient(135deg, #ef4444, #dc2626); }

    /* Metrics box */
    .metric-box {
        background: rgba(255,255,255,0.95);
        border-radius: 10px;
        padding: 12px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.04);
    }

    /* Make charts responsive and remove default Streamlit paddings on small screens */
    @media (max-width: 900px) {
        .stApp .block-container { padding-left: 10px; padding-right: 10px; }
        .input-card { padding: 12px; }
    }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] { gap: 1rem; justify-content: flex-start; }
    .stTabs [data-baseweb="tab"] { font-weight:600; color:#374151; }

    /* Buttons */
    .stButton > button {
        border-radius: 8px;
        background: linear-gradient(90deg, #4F46E5, #6366F1);
        color: white;
        padding: 8px 14px;
        font-weight: 600;
    }
    .stButton > button:hover { opacity: 0.95; }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Risk Card Generator ---
def get_risk_card(score: float, tier: str) -> str:
    """
    Generates HTML for risk card. Expects tier string to match one of the keys:
      - 'Low Risk (Monitor)'
      - 'Medium Risk (Early Intervention)'
      - 'High Risk (Immediate Action)'
    """
    tiers = {
        'Low Risk (Monitor)': {'icon': '✅', 'class': 'low-risk',
                               'advice': 'Student is low risk. Continue standard monitoring and support programs.'},
        'Medium Risk (Early Intervention)': {'icon': '⚠️', 'class': 'med-risk',
                                             'advice': 'Early Intervention advised: increase support and guidance.'},
        'High Risk (Immediate Action)': {'icon': '🚨', 'class': 'high-risk',
                                         'advice': 'Immediate action required: schedule advisory meeting.'}
    }
    t = tiers.get(tier, tiers['Low Risk (Monitor)'])
    html = f"""
    <div class="risk-card {t['class']}">
        <h1 style="margin:0;font-size:2rem;">{t['icon']} {tier}</h1>
        <p style="margin:8px 0 10px 0;font-size:1.125rem;font-weight:700;">Risk Score: {score:.4f}</p>
        <hr style="opacity:0.25;margin:12px 0;">
        <p style="margin:0.2rem 0 0 0;"><strong>Advice:</strong> {t['advice']}</p>
    </div>
    """
    return html

# --- Visualization Helper (unchanged logic) ---
def create_feature_risk_chart(df: pd.DataFrame):
    base = alt.Chart(df).encode(
        x=alt.X('CGPA:Q', title='Student CGPA (0–10)'),
        y=alt.Y('Risk_Score:Q', title='Predicted Dropout Risk (0–1)')
    ).properties(title="Impact of CGPA on Dropout Risk (Illustrative)")
    scatter = base.mark_circle(size=60).encode(
        color=alt.Color('Risk_Tier:N',
                        scale=alt.Scale(domain=['Low Risk', 'Medium Risk', 'High Risk'],
                                        range=['#22c55e', '#f59e0b', '#ef4444'])),
        tooltip=['CGPA', 'Risk_Score', 'Risk_Tier']
    )
    trend = base.mark_line(color='gray', strokeDash=[5, 5]).transform_regression(
        'CGPA', 'Risk_Score', params=True
    ).encode(tooltip=[alt.Tooltip('rSquared:Q', title='R²', format='.3f'),
                      alt.Tooltip('coef:Q', title='Slope', format='.3f')])
    return (scatter + trend).interactive()

# --- Page Configuration ---
st.set_page_config(page_title="ML-Powered Student Risk Dashboard", layout="wide", initial_sidebar_state="collapsed")

# Initialize backend status
if 'fastapi_status' not in st.session_state:
    st.session_state['fastapi_status'] = "🟡 Connecting..."

# Fetch analytics data from backend (if available)
if 'risk_data_fetched' not in st.session_state:
    dist_data = fetch_risk_distribution()
    if dist_data:
        st.session_state['fastapi_status'] = "🟢 Connected to FastAPI"
        st.session_state['risk_data_fetched'] = dist_data
    else:
        st.session_state['risk_data_fetched'] = None

if 'model_insights' not in st.session_state:
    mi = fetch_model_insights()
    st.session_state['model_insights'] = mi  # may be None, we'll fallback later if needed

# --- Header ---
st.markdown("# 🎓 ML-Powered Student Risk Dashboard")
st.markdown("---")

# --------------------------
# TOP: Student Input Card (full-width, responsive)
# --------------------------
with st.container():
    st.markdown('<div class="input-card">', unsafe_allow_html=True)
    st.markdown("### 👤 Student Profile Input")
    st.markdown("Adjust features to generate a prediction. (Inputs are full-width responsive; layout stacks on small screens.)")

    # Two-column responsive layout using st.columns
    col_a, col_b, col_c = st.columns([1, 1, 0.6], gap="medium")

    # Column A
    with col_a:
        age = st.slider("Age", 15, 30, 20)
        cgpa = st.slider("CGPA (0–10)", 0.0, 10.0, 5.5)
        attendance_rate = st.slider("Attendance (%)", 0.0, 100.0, 75.0)

    # Column B
    with col_b:
        study_hours_per_week = st.number_input("Study Hours/Week", 0.0, 60.0, 15.0)
        assignments_submitted = st.number_input("Assignments Submitted", 0, 100, 30)
        projects_completed = st.number_input("Projects Completed", 0, 20, 3)

    # Column C (compact)
    with col_c:
        family_income = st.number_input("Family Income (USD)", 0, 500000, 50000)
        past_failures = st.number_input("Past Failures", 0, 10, 0)
        total_activities = st.number_input("Total Activities", 0, 20, 5)

    # Next row of categorical inputs
    c1, c2, c3 = st.columns([1,1,1], gap="small")
    with c1:
        gender = st.selectbox("Gender", ['Female', 'Male', 'Other'])
        scholarship = st.selectbox("Scholarship", ['Y', 'N', 'nan'])
    with c2:
        department = st.selectbox("Department", ['CS', 'ME', 'CIVIL', 'ECE', 'BIO', 'ARTS', 'Other'])
        parental_education = st.selectbox("Parental Education", ['Primary', 'Graduate', 'Postgraduate', 'NA'])
    with c3:
        extra_curricular = st.selectbox("Extra Curricular", ['Yes', 'No', '-', 'nan'])
        sports_participation = st.selectbox("Sports Participation", ['Yes', 'No'])

    # Predict button (full width)
    submit_col1, submit_col2 = st.columns([1,3])
    with submit_col1:
        submitted = st.button("🎯 Predict Risk")
    with submit_col2:
        # Show backend status
        st.markdown(f"**Backend Status:** {st.session_state['fastapi_status']}")
    st.markdown('</div>', unsafe_allow_html=True)

# Build input payload (matching Pydantic model on backend)
input_values = {
    'age': age, 'cgpa': cgpa, 'attendance_rate': attendance_rate,
    'family_income': family_income, 'past_failures': past_failures,
    'study_hours_per_week': study_hours_per_week, 'assignments_submitted': assignments_submitted,
    'projects_completed': projects_completed, 'total_activities': total_activities,
    'gender': gender, 'department': department, 'scholarship': scholarship,
    'parental_education': parental_education, 'extra_curricular': extra_curricular,
    'sports_participation': sports_participation
}

# --------------------------
# Tabs: Results & Analytics
# --------------------------
tab1, tab2 = st.tabs(["🧠 Single Student Prediction", "📊 Model Analytics Dashboard"])

# ---------- TAB 1: Prediction Output ----------
with tab1:
    st.subheader("Real-Time Dropout Risk Assessment")

    if submitted:
        with st.spinner("⚙️ Calculating risk using FastAPI..."):
            prediction_result = predict_new_student(input_values)

        if prediction_result and 'dropout_risk_score' in prediction_result:
            score = prediction_result['dropout_risk_score']
            # keep the tier naming compatible with get_risk_card
            tier = prediction_result.get('risk_tier', 'Low Risk (Monitor)')
            st.markdown(get_risk_card(score, tier), unsafe_allow_html=True)

            st.divider()
            st.caption("📦 Input Data Sent to API:")
            st.json(input_values)

            # Optional: show more details from prediction_result if available (explainability)
            explain = prediction_result.get('explainability', None)
            if explain:
                st.subheader("Model Explainability (Local SHAP / Feature Impact)")
                try:
                    fi_df = pd.DataFrame(explain)
                    st.table(fi_df)
                except Exception:
                    st.write(explain)
        elif prediction_result and 'error' in prediction_result:
            st.error(f"Prediction Failed: {prediction_result['error']}")
        else:
            st.warning("⚠️ Could not connect to prediction service. Check FastAPI server status.")

    else:
        st.info("Fill inputs above and click 'Predict Risk' to get a real-time prediction from the model.")

# ---------- TAB 2: Analytics Dashboard ----------
with tab2:
    st.header("📊 Model Analytics & Performance")

    # Try to use model_insights fetched from API
    model_insights = st.session_state.get('model_insights')

    # ---------- Feature Importance ----------
    st.subheader("🔑 Feature Importance")
    if model_insights and model_insights.get('feature_importance'):
        fi_raw = model_insights['feature_importance']
        # Expecting list of {feature: str, importance: float}
        fi_df = pd.DataFrame(fi_raw).rename(columns={'feature': 'Feature', 'importance': 'Importance'})
    else:
        # Fallback simulated feature importance
        fi_df = pd.DataFrame({
            'Feature': ['CGPA', 'Attendance', 'Study Hours', 'Past Failures', 'Assignments', 'Family Income'],
            'Importance': [0.32, 0.25, 0.15, 0.12, 0.10, 0.06]
        })

    chart_fi = alt.Chart(fi_df.sort_values('Importance', ascending=True)).mark_bar(cornerRadiusEnd=6).encode(
        x=alt.X('Importance:Q', title='Relative Importance'),
        y=alt.Y('Feature:N', sort='-x'),
        tooltip=['Feature', alt.Tooltip('Importance:Q', format='.3f')]
    ).properties(height=320)
    st.altair_chart(chart_fi, use_container_width=True)

    st.markdown("---")

    # ---------- Confusion Matrix ----------
    st.subheader("🧮 Confusion Matrix (Test Data)")
    if model_insights and model_insights.get('confusion_matrix'):
        cm_raw = model_insights['confusion_matrix']
        # Try building a dataframe from API response formats (list of lists or dict)
        try:
            cm_df = pd.DataFrame(cm_raw)
        except Exception:
            # If dict with labels present
            cm_df = pd.DataFrame(cm_raw)
    else:
        # fallback simulated confusion matrix (rows: Actual [High,Medium,Low])
        cm_df = pd.DataFrame({
            'Predicted High': [45, 8, 2],
            'Predicted Medium': [12, 52, 11],
            'Predicted Low': [3, 15, 68]
        }, index=['Actual High', 'Actual Medium', 'Actual Low'])

    # Show styled dataframe with gradient (pandas Styler)
    try:
        st.dataframe(cm_df.style.background_gradient(cmap="YlOrRd"), use_container_width=True)
    except Exception:
        st.dataframe(cm_df, use_container_width=True)

    st.markdown("---")

    # ---------- ROC Curve ----------
    st.subheader("📈 ROC Curve")
    if model_insights and model_insights.get('roc'):
        roc = model_insights['roc']
        # Expect roc['fpr'] and roc['tpr']
        try:
            roc_df = pd.DataFrame({'FPR': roc['fpr'], 'TPR': roc['tpr']})
        except Exception:
            # fallback to simulated if structure unexpected
            roc_df = pd.DataFrame({'FPR': np.linspace(0, 1, 50), 'TPR': np.linspace(0, 1, 50) ** 0.8})
    else:
        roc_df = pd.DataFrame({'FPR': np.linspace(0, 1, 50), 'TPR': np.linspace(0, 1, 50) ** 0.8})

    roc_chart = alt.Chart(roc_df).mark_line(color='#4F46E5', strokeWidth=3).encode(
        x=alt.X('FPR:Q', title='False Positive Rate'),
        y=alt.Y('TPR:Q', title='True Positive Rate'),
        tooltip=[alt.Tooltip('FPR:Q', format='.3f'), alt.Tooltip('TPR:Q', format='.3f')]
    ).properties(height=320)
    st.altair_chart(roc_chart, use_container_width=True)

    # ---------- Quick Metrics (left aligned) ----------
    st.markdown("---")
    st.subheader("Model Quick Metrics")
    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric("ROC AUC (Test)", model_insights.get('roc_auc', "0.7351") if model_insights else "0.7351")
    metric_col2.metric("Recall (Dropout Class)", model_insights.get('recall', "0.6872") if model_insights else "0.6872")
    metric_col3.metric("Best Params", model_insights.get('best_params', "Max Depth: 3") if model_insights else "Max Depth: 3")

    # Show raw JSON from the API if available (toggle)
    if model_insights:
        with st.expander("🔍 Raw model_insights JSON from API (for debugging)"):
            st.json(model_insights)

# End of app
