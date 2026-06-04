# =============================================================================
# FILE 10/14 — pages/2_Upload_Analyze.py
# PURPOSE : Upload a CSV of network traffic and detect cyber attacks using
#           the trained ML model.  Also provides a simulated demo.
#
# AUTHOR  : Muhammad Rafay Imtiaz | 2022-ag-6278 | BSCS 7th Sem
# ADVISOR : Mr. Sohaib Nawaz | UAF Sub Campus Toba Tek Singh
# =============================================================================

import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from utils.visualization import plot_attack_distribution

st.set_page_config(page_title='Upload & Analyze — CyberGuard AI',
                   page_icon='📁', layout='wide')

# =============================================================================
# SECTION 1 — LOAD RESOURCES
# =============================================================================

@st.cache_resource
def load_resources():
    files = {'Random Forest':'random_forest.pkl','SVM':'svm.pkl',
             'Decision Tree':'decision_tree.pkl',
             'Logistic Regression':'logistic_regression.pkl',
             'Neural Network':'neural_network.pkl'}
    res = {'models':{}}
    for n, f in files.items():
        p = os.path.join('models/saved', f)
        if os.path.exists(p):
            res['models'][n] = joblib.load(p)
    try:
        res['scaler']        = joblib.load('data/processed/scaler.pkl')
        res['label_encoder'] = joblib.load('data/processed/label_encoder.pkl')
        res['feature_names'] = joblib.load('data/processed/feature_names.pkl')
    except Exception:
        res['scaler'] = res['label_encoder'] = res['feature_names'] = None
    return res

# =============================================================================
# SECTION 2 — PREDICT FUNCTION
# Aligns uploaded columns with trained feature list, scales, predicts
# =============================================================================

def predict_attacks(df, model, scaler, le, feature_names):
    """Run model prediction on a DataFrame of network flows."""
    df.columns = df.columns.str.strip()

    # Build feature matrix — use 0 for any missing column
    X = np.zeros((len(df), len(feature_names)), dtype=np.float32)
    for i, feat in enumerate(feature_names):
        col = feat.strip()
        if col in df.columns:
            X[:, i] = pd.to_numeric(df[col], errors='coerce').fillna(0).values

    X = np.nan_to_num(np.clip(X, -1e10, 1e10))
    X_scaled  = scaler.transform(X)
    y_encoded = model.predict(X_scaled)
    labels    = le.inverse_transform(y_encoded)

    probs = None
    if hasattr(model, 'predict_proba'):
        probs = model.predict_proba(X_scaled)
    return labels, probs

# =============================================================================
# SECTION 3 — PAGE LAYOUT
# =============================================================================

st.title('📁 Upload & Analyze Traffic')
st.markdown('*Upload a CSV file of network traffic to detect cyber attacks*')
st.markdown('---')

res = load_resources()
if not res['models']:
    st.error("No models found.  Run `python train_model.py --fast` first!")
    st.stop()
if res['scaler'] is None:
    st.error("Preprocessor files missing.  Run `python train_model.py --fast` first!")
    st.stop()

col_l, col_r = st.columns([1, 2])
with col_l:
    st.markdown('### ⚙️ Settings')
    model_name  = st.selectbox('🤖 Model:', list(res['models'].keys()))
    preview_n   = st.slider('Rows to preview:', 10, 200, 50, 10)
    attacks_only= st.checkbox('Show attack rows only')

with col_r:
    st.markdown('### 📤 Upload CSV')
    uploaded = st.file_uploader('Upload CICIDS2017-format CSV',
                                 type=['csv'],
                                 help='Network flow CSV with CICIDS2017 columns')
    with st.expander('ℹ️ Expected format'):
        st.markdown("""
Columns like: `Flow Duration`, `Total Fwd Packets`, `SYN Flag Count`, `Flow Bytes/s` …

**Compatible datasets (free on Kaggle):**
- CICIDS2017 Cleaned: kaggle.com/datasets/ericanacletoribeiro/cicids2017-cleaned-and-preprocessed
- Network Intrusion: kaggle.com/datasets/chethuhn/network-intrusion-dataset
""")

st.markdown('---')

# =============================================================================
# SECTION 4 — PROCESS UPLOADED FILE
# =============================================================================

if uploaded:
    with st.spinner('Loading file ...'):
        df = pd.read_csv(uploaded, low_memory=False)
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.fillna(0, inplace=True)

    st.success(f"✅ {uploaded.name}  —  {len(df):,} rows × {len(df.columns)} columns")

    with st.spinner('Running attack detection ...'):
        preds, probs = predict_attacks(df.copy(), res['models'][model_name],
                                       res['scaler'], res['label_encoder'],
                                       res['feature_names'])
        df['Predicted_Label'] = preds
        if probs is not None:
            df['Confidence (%)'] = (np.max(probs, axis=1)*100).round(2)

    # Summary metrics
    total    = len(preds)
    n_attack = (preds != 'Normal').sum()
    n_normal = total - n_attack
    atk_pct  = n_attack/total*100 if total else 0

    m1,m2,m3,m4 = st.columns(4)
    m1.metric('📊 Total Records',    f'{total:,}')
    m2.metric('✅ Normal',           f'{n_normal:,}', f'{100-atk_pct:.1f}%')
    m3.metric('🚨 Attacks Detected', f'{n_attack:,}', f'{atk_pct:.1f}%', delta_color='inverse')
    m4.metric('🤖 Model',            model_name)
    st.markdown('---')

    ch1, ch2 = st.columns(2)
    with ch1:
        st.plotly_chart(plot_attack_distribution(pd.Series(preds),
                        'Detected Attack Types'), use_container_width=True)
    with ch2:
        cnt_df = pd.Series(preds).value_counts().reset_index()
        cnt_df.columns = ['Attack Type','Count']
        cnt_df['%'] = (cnt_df['Count']/total*100).round(2)
        st.dataframe(cnt_df, use_container_width=True, hide_index=True)

    st.markdown('---')
    st.markdown('### 🔍 Row-Level Predictions')
    show = df.copy()
    if attacks_only:
        show = show[show['Predicted_Label'] != 'Normal']
    show_cols = ['Predicted_Label']
    if 'Confidence (%)' in show.columns: show_cols.append('Confidence (%)')
    for c in ['Flow Duration','Flow Bytes/s','Flow Packets/s','SYN Flag Count']:
        matches = [col for col in show.columns if col.strip()==c]
        if matches: show_cols.append(matches[0])
    st.dataframe(show[show_cols].head(preview_n),
                 use_container_width=True)

    st.markdown('---')
    st.download_button('⬇️ Download Annotated CSV',
                        df.to_csv(index=False).encode(),
                        f'predictions_{model_name.replace(" ","_")}.csv',
                        'text/csv')
else:
    st.info('👆 Upload a CSV file above, or try the demo below.')
    if st.button('🚀 Generate & Analyze 100 Simulated Flows'):
        from utils.simulation import generate_mixed_traffic
        sim = generate_mixed_traffic(100, 0.35)
        st.dataframe(sim[['Label','Flow Duration','Flow Packets/s',
                           'SYN Flag Count']].head(20), use_container_width=True)
        if res['scaler']:
            preds, _ = predict_attacks(sim.copy(), res['models'][model_name],
                                       res['scaler'], res['label_encoder'],
                                       res['feature_names'])
            sim['Predicted'] = preds
            st.markdown('**Detection results:**')
            st.dataframe(sim[['Label','Predicted','Flow Packets/s']].head(30),
                         use_container_width=True)
