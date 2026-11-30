"""
dashboard.py
SentinelOutbreak Streamlit Dashboard
"""

import streamlit as st
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import subprocess
import sys
import json

# Local modules (noise_filter.py, etc.) live in src/, not the project root --
# same sys.path setup main.py does, needed here too since dashboard.py
# imports noise_filter directly (see the diagnostic section below).
sys.path.insert(0, str(Path(__file__).parent / "src"))

# Set Page Config
st.set_page_config(
    page_title=" Early Influenza and Dengue outbreak Warning Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium Styling (Dark Theme & Glassmorphism Feel)
st.markdown("""
<style>
    /* Main Background and font */
    .stApp {
        background-color: #0d1117;
        color: #c9d1d9;
        font-family: 'Inter', -apple-system, sans-serif;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }
    
    /* Card design */
    .metric-card {
        background: rgba(22, 27, 34, 0.7);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        text-align: center;
        transition: transform 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        border-color: #58a6ff;
    }
    
    /* Outbreak alerts headers */
    .alert-header {
        font-weight: bold;
        font-size: 20px;
        margin-bottom: 10px;
    }
    
    /* Custom headers and colors */
    h1, h2, h3 {
        color: #ffffff !important;
        font-weight: 700 !important;
    }
    
    .gradient-text {
        background: linear-gradient(135deg, #58a6ff 0%, #bc8cff 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
    }
    
    /* Styled buttons */
    .stButton>button {
        background: linear-gradient(135deg, #2188ff 0%, #803df3 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 10px 24px;
        font-weight: bold;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        box-shadow: 0 4px 15px rgba(33, 136, 255, 0.4);
        transform: translateY(-1px);
    }
</style>
""", unsafe_allow_html=True)

# Define directories
ROOT = Path(__file__).parent
OUT_DIR = ROOT / "outputs"
PLOT_DIR = OUT_DIR / "plots"
RAW_SOURCE_DIR = ROOT / "data" / "raw_source"

# Helper to check if pipeline has run
def pipeline_outputs_exist():
    required = [
        OUT_DIR / "published_report.csv",
        OUT_DIR / "published_alerts.csv",
        OUT_DIR / "classification_metrics.csv",
        OUT_DIR / "ablation_study.csv"
    ]
    return all(p.exists() for p in required)

# App Title & Header
st.markdown('# 🛡️ <span class="gradient-text">Influenza/Dengue Outbreak</span>', unsafe_allow_html=True)
st.markdown("### Early Epidemic Detection Platform (Multimodal Time-Series Fusion Pipeline)")
st.markdown("---")

# Sidebar Controls
st.sidebar.markdown("## ⚙️ Control Center")

if st.sidebar.button("🚀 Run Pipeline End-to-End"):
    with st.spinner("Running multimodal training & cross-validation pipeline (approx 10s)..."):
        # Run main.py as subprocess
        result = subprocess.run(["python3", "main.py"], capture_output=True, text=True, cwd=str(ROOT))
        if result.returncode == 0:
            st.sidebar.success("Pipeline executed successfully!")
            st.rerun()
        else:
            st.sidebar.error("Error running pipeline:")
            st.sidebar.code(result.stderr)

# Load data if exists
if not pipeline_outputs_exist():
    st.warning("⚠️ No pipeline outputs found. Please click **Run Pipeline End-to-End** in the sidebar to generate data!")
    st.stop()

# Load CSV data
@st.cache_data
def load_data():
    report = pd.read_csv(OUT_DIR / "published_report.csv", parse_dates=["date"])
    alerts = pd.read_csv(OUT_DIR / "published_alerts.csv", parse_dates=["date"])
    metrics = pd.read_csv(OUT_DIR / "classification_metrics.csv").rename(columns={"Unnamed: 0": "Model"})
    ablation = pd.read_csv(OUT_DIR / "ablation_study.csv")
    
    # Try reading alert logs
    alert_logs = []
    log_file = OUT_DIR / "alert_notifications.jsonl"
    if log_file.exists():
        with open(log_file, "r") as f:
            for line in f:
                try:
                    alert_logs.append(json.loads(line))
                except:
                    pass
    return report, alerts, metrics, ablation, alert_logs

report_df, alerts_df, metrics_df, ablation_df, alert_logs = load_data()

# Summary Metrics Row (Latest day status)
latest_date = report_df["date"].max()
latest_data = report_df[report_df["date"] == latest_date]

st.markdown(f"#### 📅 Current Surveillance Status (As of {latest_date.strftime('%Y-%m-%d')})")
cols = st.columns(len(latest_data))

for i, (_, row) in enumerate(latest_data.iterrows()):
    with cols[i]:
        loc = row["location"]
        prob = row["proba_early_fusion"] if "proba_early_fusion" in row else row["probability"]
        status = row["status"]
        disease = row["top_disease_keyword"]
        
        # Color matching status
        if "Alert" in status:
            border_color = "#ea4a5a"  # Red
            status_text = f"🚨 {status}"
        elif "Watch" in status:
            border_color = "#dbab09"  # Orange/Yellow
            status_text = f"⚠️ {status}"
        else:
            border_color = "#28a745"  # Green
            status_text = f"✅ Monitoring"
            
        st.markdown(f"""
        <div class="metric-card" style="border-left: 5px solid {border_color};">
            <h4 style="margin: 0; color: white;">{loc}</h4>
            <h2 style="margin: 5px 0; color: #58a6ff;">{prob:.1%}</h2>
            <div style="font-weight: bold; margin-bottom: 5px;">{status_text}</div>
            <div style="font-size: 12px; color: #8b949e;">Top Signal: {disease.capitalize()}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Main Tab navigation
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Active Alerts & Surveillance Logs", 
    "🗺️ Spatial-Temporal City Timelines", 
    "🧠 Model Evaluation & Ablation", 
    "🧪 Outbreak Diagnostic Playground"
])

# Tab 1: Active Alerts & Surveillance Logs
with tab1:
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("🚨 Active Outbreak Alerts (Probability >= 30%)")
        if len(alerts_df) > 0:
            # Display sorted alerts
            st.dataframe(
                alerts_df[["location", "date", "top_disease_keyword", "probability", "status", "corroborated"]]
                .sort_values("date", ascending=False)
                .style.format({"probability": "{:.1%}"})
                .highlight_between(subset=["probability"], left=0.6, right=1.0, color="#2c1a1c")
                .highlight_between(subset=["probability"], left=0.3, right=0.6, color="#2c271a"),
                use_container_width=True
            )
        else:
            st.info("No active alerts currently triggered across any location.")
            
    with col2:
        st.subheader("🔔 Slack/Email Notification Webhook Logs")
        if alert_logs:
            # Show the last 5 sent notifications
            for log in alert_logs[-5:][::-1]:
                with st.chat_message("assistant", avatar="🚨"):
                    st.markdown(f"**Target:** `{log['metadata']['location']}` | **Status:** `{log['metadata']['status']}`")
                    st.write(log["message"])
                    st.caption(f"Sent at: {log['timestamp']}")
        else:
            st.info("No webhook alerts dispatched yet (requires probability >= 50%).")

# Tab 2: Spatial-Temporal City Timelines
with tab2:
    st.subheader("🗺️ City Timeline Surveillance Analysis")
    
    selected_loc = st.selectbox("Select Target City", report_df["location"].unique())
    loc_data = report_df[report_df["location"] == selected_loc].sort_values("date")
    
    # Plotting using Matplotlib
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, facecolor='#0d1117')
    for ax in axes:
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='#c9d1d9')
        ax.xaxis.label.set_color('#c9d1d9')
        ax.yaxis.label.set_color('#c9d1d9')
        for spine in ax.spines.values():
            spine.set_color('#30363d')
            
    # Subplot 0: Search indices
    axes[0].plot(loc_data["date"], loc_data["search_index_zscore"], label="Search Index (Z-Score)", color="#58a6ff")
    if "spatial_search_index" in loc_data.columns:
        axes[0].plot(loc_data["date"], loc_data["spatial_search_index"], label="Spatial Neighbor Index (Lagged)", color="#bc8cff", alpha=0.7)
    axes[0].set_title(f"Search Trend Indicators - {selected_loc}", color="white")
    axes[0].legend(loc="upper left")
    axes[0].grid(True, linestyle="--", color="#30363d", alpha=0.5)

    # Subplot 1: Social & News Volumes
    social_count = loc_data["relevant_post_count"] if "relevant_post_count" in loc_data.columns else pd.Series(0, index=loc_data.index)
    noise_count = loc_data["filtered_noise_count"] if "filtered_noise_count" in loc_data.columns else pd.Series(0, index=loc_data.index)
    news_count = loc_data["relevant_news_count"] if "relevant_news_count" in loc_data.columns else pd.Series(0, index=loc_data.index)

    axes[1].plot(loc_data["date"], social_count, label="Cleaned Social Posts", color="#34d058")
    axes[1].plot(loc_data["date"], noise_count, label="Filtered Noise", color="#8b949e", alpha=0.5)
    axes[1].plot(loc_data["date"], news_count * 5, label="News Count (x5)", color="#ffab70")
    axes[1].set_title("Surveillance Modality Signal Volumes", color="white")
    axes[1].legend(loc="upper left")
    axes[1].grid(True, linestyle="--", color="#30363d", alpha=0.5)

    # Subplot 2: Probabilities
    axes[2].plot(loc_data["date"], loc_data["probability"], label="Outbreak Probability", color="#ff7b72", linewidth=2)
    axes[2].axhline(0.3, color="#dbab09", linestyle="--", alpha=0.5, label="Watch Threshold (0.3)")
    axes[2].axhline(0.6, color="#ea4a5a", linestyle="--", alpha=0.5, label="Alert Threshold (0.6)")
    axes[2].set_ylim(0, 1.05)
    axes[2].set_title("Pipeline Outbreak Prediction Score", color="white")
    axes[2].legend(loc="upper left")
    axes[2].grid(True, linestyle="--", color="#30363d", alpha=0.5)
    
    plt.tight_layout()
    st.pyplot(fig)

# Tab 3: Model Evaluation & Ablation
with tab3:
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("🧠 Model Comparison Matrix (Out-of-Fold Cross-Validation)")
        st.dataframe(
            metrics_df.style.format({
                "precision": "{:.3f}", "recall": "{:.3f}", "f1": "{:.3f}", "auc": "{:.3f}",
                "auc_ci_lower": "{:.3f}", "auc_ci_upper": "{:.3f}",
                "f1_ci_lower": "{:.3f}", "f1_ci_upper": "{:.3f}"
            }),
            use_container_width=True
        )
        st.caption("🔍 AUC/F1 confidence intervals computed using 100-sample bootstrap resampling.")
        
    with col2:
        st.subheader("🧩 Ablation Study: Modality Performance Contribution")
        st.dataframe(ablation_df, use_container_width=True)
        st.caption("Ablation study evaluates performance drop when withholding specific input streams (evaluated on EarlyFusionModel).")
        
    st.markdown("---")
    st.subheader("📊 Visual Evaluation Artifacts")
    
    fig_cols = st.columns(3)
    with fig_cols[0]:
        st.markdown("##### Precision-Recall Curves")
        if (PLOT_DIR / "precision_recall_curves.png").exists():
            st.image(str(PLOT_DIR / "precision_recall_curves.png"))
            
    with fig_cols[1]:
        st.markdown("##### Confusion Matrix (Transformer Fusion)")
        if (PLOT_DIR / "confusion_matrix_transformer_fusion.png").exists():
            st.image(str(PLOT_DIR / "confusion_matrix_transformer_fusion.png"))
            
    with fig_cols[2]:
        st.markdown("##### Multimodal Feature Importances (Early Fusion)")
        if (PLOT_DIR / "feature_importances.png").exists():
            st.image(str(PLOT_DIR / "feature_importances.png"))

# Tab 4: Interactive Outbreak Diagnostic Playground
with tab4:
    st.subheader("🧪 Real-Time Text Classification Playground")
    st.markdown("Test the pipeline's **clean noise** filter layer with simulated social media posts, including Hindi-English code-mixed and sarcastic templates.")
    
    # Pre-load examples
    examples = [
        "bohot cough aur high fever hai do din se, throat pain bhi ho raha hai",
        "world cup fever has hit Mumbai completely! what a match!",
        "had to stay home due to fever, but watching the match on TV gives me chills",
        "mumbai local traffic is a total headache",
        "aaj office nahi gaya, severe fever aur body ache hai yaar",
        "this new track is absolutely sick! loop pe sun raha hu"
    ]
    
    example_sel = st.selectbox("Select a Preset Example", ["-- Select Example --"] + examples)
    user_input = st.text_area(
        "Or Enter Custom Social Post:", 
        value="" if example_sel == "-- Select Example --" else example_sel,
        height=80
    )
    
    if st.button("🔍 Run Diagnostics"):
        if user_input.strip() == "":
            st.warning("Please enter some text or select an example.")
        else:
            # Inline diagnostic logic using noise_filter imports
            import noise_filter as nf
            
            clean = nf.clean_text(user_input)
            rule_hit = nf.rule_based_flag(user_input)
            
            # Load fitted filter
            src = Path(RAW_SOURCE_DIR)
            social_raw = pd.read_csv(src / "social_raw.csv")
            
            # Fit filter for playground
            with st.spinner("Analyzing text tokens..."):
                filter_obj = nf.NoiseFilter(method="tfidf").fit(social_raw["post"], social_raw["is_relevant_label"])
                score = filter_obj.predict_proba(pd.Series([user_input]))[0]
                
                # Apply idiom blocklist override if matched
                final_score = min(score, 0.15) if rule_hit else score
                verdict = "✅ Genuine Symptom Report" if final_score >= 0.5 else "❌ Figurative/Sarcastic Noise"
                
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("#### Diagnostic Verdict")
                    if final_score >= 0.5:
                        st.success(f"{verdict}")
                    else:
                        st.error(f"{verdict}")
                        
                    st.metric(label="Relevance Confidence Score", value=f"{final_score:.1%}")
                    st.progress(float(final_score))
                    
                with col2:
                    st.markdown("#### Token Processing pipeline")
                    st.write(f"**Original Text:** *\"{user_input}\"*")
                    st.write(f"**Transliterated Text:** *\"{clean}\"*")
                    st.write(f"**Idiom Blocklist Hit:** `{'Yes (Score Overridden)' if rule_hit else 'No'}`")
