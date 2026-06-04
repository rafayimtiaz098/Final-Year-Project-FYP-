# =============================================================================
# FILE 9/14 — pages/1_Dashboard.py
# PURPOSE : Overview dashboard showing model performance, AUC scores,
#           cross-validation results, confusion matrix, feature importance,
#           and per-model classification reports.
#
# AUTHOR  : Muhammad Rafay Imtiaz | 2022-ag-6278 | BSCS 7th Sem
# ADVISOR : Mr. Sohaib Nawaz | UAF Sub Campus Toba Tek Singh
# =============================================================================

import os, json
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.graph_objects as go

from utils.visualization import (
    plot_model_comparison, plot_metric_gauge,
    plot_feature_importance, plot_confusion_matrix,
)

st.set_page_config(page_title='Dashboard — CyberGuard AI',
                   page_icon='📊', layout='wide')

# ── Load results ──────────────────────────────────────────────────────────────
@st.cache_data
def load_results():
    p = 'models/results/all_results.json'
    return json.load(open(p)) if os.path.exists(p) else {}

st.title('📊 Performance Dashboard')
st.markdown('*Accuracy · Precision · Recall · F1 · AUC · Cross-Validation · Confusion Matrix*')
st.markdown('---')

results = load_results()
if not results:
    st.warning("No results found.  Run  `python train_model.py`  then refresh.")
    st.stop()

# ── Best model ────────────────────────────────────────────────────────────────
best_name = max(results, key=lambda x: results[x].get('f1', 0))
best      = results[best_name]

st.markdown(f"### 🏆 Best Model: **{best_name}**")

c1,c2,c3,c4,c5 = st.columns(5)
for col, (lbl, val, clr) in zip(
    [c1,c2,c3,c4],
    [('🎯 Accuracy', best.get('accuracy',0),'blue'),
     ('📏 Precision',best.get('precision',0),'green'),
     ('🔍 Recall',   best.get('recall',0),  'orange'),
     ('⭐ F1-Score', best.get('f1',0),       'red')]):
    with col:
        st.plotly_chart(plot_metric_gauge(val, lbl, clr), use_container_width=True)

with c5:
    auc = best.get('roc_auc',{}).get('macro_avg_auc', None)
    cv  = best.get('cross_validation',{}).get('f1_weighted',{}).get('mean', None)
    st.markdown(f"""
    <div style="background:#161b22;border:1px solid #30363d;border-radius:8px;
                padding:16px;text-align:center;margin-top:8px">
      <p style="color:#8b949e;margin:0 0 6px 0;font-size:.85rem">AUC Score</p>
      <h2 style="color:#56d364;margin:0">{f'{auc:.4f}' if auc else 'N/A'}</h2>
      <p style="color:#8b949e;margin:6px 0 0;font-size:.8rem">
        CV F1: {f'{cv*100:.2f}%' if cv else 'N/A'}
      </p>
    </div>""", unsafe_allow_html=True)

st.markdown('---')

# ── All models bar chart ──────────────────────────────────────────────────────
st.markdown('### 📊 All Models Comparison')
st.plotly_chart(plot_model_comparison(results), use_container_width=True)

# ── AUC bar ───────────────────────────────────────────────────────────────────
st.markdown('---')
st.markdown('### 🎯 AUC Scores (Macro Average — 1.0 = perfect)')
auc_vals = {n: r.get('roc_auc',{}).get('macro_avg_auc',0) for n,r in results.items()}
fig_auc  = go.Figure(go.Bar(
    x=list(auc_vals.keys()), y=list(auc_vals.values()),
    marker_color=['#636EFA','#EF553B','#00CC96','#AB63FA','#FFA15A'][:len(auc_vals)],
    text=[f'{v:.4f}' for v in auc_vals.values()], textposition='outside'))
fig_auc.update_layout(yaxis=dict(range=[0,1.1]), height=350,
                      yaxis_title='AUC Score', xaxis_title='Model')
st.plotly_chart(fig_auc, use_container_width=True)

# ── Cross-validation table ────────────────────────────────────────────────────
st.markdown('---')
st.markdown('### 🔄 5-Fold Cross-Validation Results')
has_cv = any('cross_validation' in r for r in results.values())
if has_cv:
    rows = []
    for n, r in results.items():
        cv = r.get('cross_validation',{})
        f1 = cv.get('f1_weighted',{})
        ac = cv.get('accuracy',{})
        rows.append({'Model':n,
                     'CV Accuracy': f"{ac.get('mean',0)*100:.2f}% ± {ac.get('std',0)*100:.2f}%",
                     'CV F1-Score': f"{f1.get('mean',0)*100:.2f}% ± {f1.get('std',0)*100:.2f}%",
                     'All Folds'  : str([f"{s*100:.1f}%" for s in f1.get('scores',[])])})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.info("5-Fold CV trains & tests on 5 different splits — far more reliable than one split.")
else:
    st.info("Run `python train_model.py` without `--no-cv` to see cross-validation results.")

# ── Full results table ────────────────────────────────────────────────────────
st.markdown('---')
st.markdown('### 📋 Complete Results Table')
rows = []
for n, r in results.items():
    auc_v = r.get('roc_auc',{}).get('macro_avg_auc',0)
    cv_f1 = r.get('cross_validation',{}).get('f1_weighted',{}).get('mean',0)
    rows.append({'Model'     : ('🏆 ' if n==best_name else '')+n,
                 'Accuracy'  : f"{r.get('accuracy',0)*100:.2f}%",
                 'Precision' : f"{r.get('precision',0)*100:.2f}%",
                 'Recall'    : f"{r.get('recall',0)*100:.2f}%",
                 'F1-Score'  : f"{r.get('f1',0)*100:.2f}%",
                 'AUC'       : f"{auc_v:.4f}",
                 'CV F1'     : f"{cv_f1*100:.2f}%" if cv_f1 else 'N/A',
                 'Train Time': f"{r.get('training_time',0):.1f}s"})
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# ── Confusion matrix ──────────────────────────────────────────────────────────
st.markdown('---')
st.markdown('### 🔲 Confusion Matrix')
sel = st.selectbox('Select model:', list(results.keys()))
if 'confusion_matrix' in results.get(sel,{}):
    cm_data = np.array(results[sel]['confusion_matrix'])
    le_path = 'data/processed/label_encoder.pkl'
    cnames  = (list(joblib.load(le_path).classes_)
               if os.path.exists(le_path)
               else [f'Class {i}' for i in range(cm_data.shape[0])])
    y_true, y_pred = [], []
    for i, row in enumerate(cm_data):
        for j, cnt in enumerate(row):
            y_true.extend([i]*int(cnt)); y_pred.extend([j]*int(cnt))
    st.plotly_chart(
        plot_confusion_matrix(y_true, y_pred, cnames, f'Confusion Matrix — {sel}'),
        use_container_width=True)
    st.info("Diagonal = correct predictions.  Off-diagonal = misclassifications.")

# ── Feature importance ────────────────────────────────────────────────────────
st.markdown('---')
st.markdown('### 🔑 Feature Importance (Random Forest)')
rf_path = 'models/saved/random_forest.pkl'
ft_path = 'data/processed/feature_names.pkl'
if os.path.exists(rf_path) and os.path.exists(ft_path):
    fig_fi = plot_feature_importance(joblib.load(rf_path), joblib.load(ft_path))
    if fig_fi:
        st.plotly_chart(fig_fi, use_container_width=True)
else:
    st.info("Train the Random Forest model first.")

# ── Classification report ─────────────────────────────────────────────────────
st.markdown('---')
st.markdown('### 📄 Classification Report')
rpt = st.selectbox('View report for:', list(results.keys()), key='rpt')
if 'classification_report' in results.get(rpt,{}):
    st.code(results[rpt]['classification_report'], language='text')
