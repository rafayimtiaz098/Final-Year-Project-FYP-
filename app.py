# =============================================================================
# FILE 8/14 — app.py
# PURPOSE : Main Streamlit entry point.  Loads models + preprocessors,
#           initialises session state, renders the home page, and lets
#           Streamlit's multi-page system handle the pages/ folder.
#
# HOW TO RUN:
#   streamlit run app.py
#   Then open  http://localhost:8501  in your browser.
#
# AUTHOR  : Muhammad Rafay Imtiaz | 2022-ag-6278 | BSCS 7th Sem
# ADVISOR : Mr. Sohaib Nawaz | UAF Sub Campus Toba Tek Singh
# =============================================================================

import os, json
import streamlit as st
import pandas as pd
import joblib


# =============================================================================
# SECTION 1 — PAGE CONFIG  (must be first Streamlit call)
# =============================================================================

st.set_page_config(
    page_title='CyberGuard AI — Cyber Attack Detection',
    page_icon='🛡️',
    layout='wide',
    initial_sidebar_state='expanded',
)


# =============================================================================
# SECTION 2 — CUSTOM CSS
# =============================================================================

st.markdown("""
<style>
.main-title{font-size:2.4rem;font-weight:700;
  background:linear-gradient(90deg,#58a6ff,#56d364);
  -webkit-background-clip:text;-webkit-text-fill-color:transparent}
.sub-title{color:#8b949e;margin-top:0;margin-bottom:2rem}
.info-card{background:#161b22;border:1px solid #30363d;
  border-radius:10px;padding:18px;margin:8px 0}
[data-testid="stMetric"]{background:#161b22;border:1px solid #30363d;
  border-radius:8px;padding:14px}
</style>
""", unsafe_allow_html=True)


# =============================================================================
# SECTION 3 — SESSION STATE
# Variables stored here survive Streamlit reruns on the same session
# =============================================================================

def init_session_state():
    defaults = {
        'models'         : {},
        'results'        : {},
        'label_encoder'  : None,
        'feature_names'  : [],
        'scaler'         : None,
        'traffic_history': pd.DataFrame(),
        'alerts'         : [],
        'sim_running'    : False,
        'sim_history'    : [],
        'sim_tick'       : 0,
        'sim_alerts'     : [],
        'active_model'   : 'Random Forest',
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# =============================================================================
# SECTION 4 — LOAD MODELS & PREPROCESSORS FROM DISK
# st.cache_resource caches them so they load only once per session
# =============================================================================

@st.cache_resource
def load_all_models():
    """Load every trained .pkl model from models/saved/."""
    files = {
        'Random Forest'      : 'random_forest.pkl',
        'SVM'                : 'svm.pkl',
        'Decision Tree'      : 'decision_tree.pkl',
        'Logistic Regression': 'logistic_regression.pkl',
        'Neural Network'     : 'neural_network.pkl',
    }
    loaded = {}
    for name, fname in files.items():
        path = os.path.join('models/saved', fname)
        if os.path.exists(path):
            try:
                loaded[name] = joblib.load(path)
            except Exception as e:
                st.warning(f'Could not load {name}: {e}')
    return loaded


@st.cache_resource
def load_preprocessors():
    """Load scaler, label encoder, and feature names."""
    d = 'data/processed'
    try:
        return (joblib.load(os.path.join(d, 'scaler.pkl')),
                joblib.load(os.path.join(d, 'label_encoder.pkl')),
                joblib.load(os.path.join(d, 'feature_names.pkl')))
    except FileNotFoundError:
        return None, None, None


def load_results():
    path = 'models/results/all_results.json'
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


# =============================================================================
# SECTION 5 — SIDEBAR
# =============================================================================

def render_sidebar():
    with st.sidebar:
        st.markdown('## 🛡️ CyberGuard AI')
        st.markdown('*ML-Based Cyber Attack Detection*')
        st.markdown('---')

        st.markdown('### 📋 Project Info')
        st.markdown("""
- **Student:** Muhammad Rafay Imtiaz
- **Reg#:** 2022-ag-6278
- **Program:** BSCS 7th Semester
- **Advisor:** Mr. Sohaib Nawaz
- **Uni:** UAF Sub Campus TTS
""")
        st.markdown('---')

        st.markdown('### 🤖 Model Status')
        models = st.session_state.get('models', {})
        if models:
            for name in ['Random Forest','SVM','Decision Tree',
                         'Logistic Regression','Neural Network']:
                st.markdown(f"{'✅' if name in models else '❌'} {name}")
        else:
            st.warning('No models loaded.\nRun `python train_model.py` first!')

        if models:
            st.markdown('---')
            st.markdown('### ⚙️ Active Model')
            st.session_state.active_model = st.selectbox(
                'Select for predictions:',
                options=list(models.keys()), index=0)


# =============================================================================
# SECTION 6 — HOME PAGE
# =============================================================================

def render_home():
    st.markdown('<h1 class="main-title">🛡️ CyberGuard AI</h1>',
                unsafe_allow_html=True)
    st.markdown('<p class="sub-title">ML-Based Cyber Attack Detection in a Simulated Network — FYP 2022-ag-6278</p>',
                unsafe_allow_html=True)

    models   = st.session_state.get('models', {})
    results  = st.session_state.get('results', {})
    best_acc = max((r.get('accuracy',0) for r in results.values()), default=0)
    alerts   = len(st.session_state.get('alerts', []))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric('🤖 Models Loaded',    f"{len(models)} / 5")
    c2.metric('🏆 Best Accuracy',    f"{best_acc*100:.1f}%" if best_acc else 'N/A')
    c3.metric('🚨 Total Alerts',     alerts)
    c4.metric('📡 System Status',    'Online' if models else 'Setup Needed')

    st.markdown('---')
    st.markdown('## 🧭 Pages')

    col1, col2, col3, col4, col5 = st.columns(5)
    pages = [
        (col1, '📊', '1 Dashboard',       'Metrics, AUC, confusion matrix'),
        (col2, '📁', '2 Upload & Analyze','Upload CSV → detect attacks'),
        (col3, '📡', '3 Live Simulation', 'Real-time traffic monitor'),
        (col4, '🏆', '4 Model Comparison','ROC, radar, learning curves'),
        (col5, '🚨', '5 Alerts & Reports','Alert log + download report'),
    ]
    for col, icon, title, desc in pages:
        with col:
            st.markdown(f"""
            <div class="info-card" style="text-align:center">
              <h2>{icon}</h2>
              <strong>{title}</strong>
              <p style="font-size:.8rem;color:#8b949e;margin-top:6px">{desc}</p>
            </div>""", unsafe_allow_html=True)

    if not models:
        st.markdown('---')
        st.error("""
**Models Not Found!**

Run the training script first:
```bash
python train_model.py --fast
```
""")


# =============================================================================
# SECTION 7 — MAIN
# =============================================================================

def main():
    init_session_state()

    # Load assets into session state
    models = load_all_models()
    if models:
        st.session_state.models = models

    scaler, le, features = load_preprocessors()
    if scaler is not None:
        st.session_state.scaler        = scaler
        st.session_state.label_encoder = le
        st.session_state.feature_names = features

    results = load_results()
    if results:
        st.session_state.results = results

    render_sidebar()
    render_home()


if __name__ == '__main__':
    main()
