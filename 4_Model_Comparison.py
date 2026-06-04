# =============================================================================
# FILE 12/14 — pages/4_Model_Comparison.py
# PURPOSE : Compare all 5 ML models using:
#   • Grouped bar chart  (Accuracy / Precision / Recall / F1)
#   • AUC scores
#   • ROC Curves (one chart per class, all models overlaid)
#   • K-Fold CV results with error bars
#   • Learning Curves (overfit diagnosis)
#   • Radar chart
#   • Best hyperparameters table
#   • Full metrics table with Pros / Cons
#
# NOTE: Helper functions are defined BEFORE they are used (no crash bug).
#
# AUTHOR  : Muhammad Rafay Imtiaz | 2022-ag-6278 | BSCS 7th Sem
# ADVISOR : Mr. Sohaib Nawaz | UAF Sub Campus Toba Tek Singh
# =============================================================================

import os, json
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from utils.visualization import plot_model_comparison, plot_confusion_matrix

st.set_page_config(page_title='Model Comparison — CyberGuard AI',
                   page_icon='🏆', layout='wide')


# =============================================================================
# SECTION 1 — HELPER FUNCTIONS  (defined first — avoids NameError crash)
# =============================================================================

def model_color(name):
    return {'Random Forest':'#636EFA','SVM':'#EF553B',
            'Decision Tree':'#00CC96','Logistic Regression':'#AB63FA',
            'Neural Network':'#FFA15A'}.get(name,'#888888')

def model_pros(name):
    return {'Random Forest'      :'Accurate, robust, handles imbalance',
            'SVM'                :'Precise, good on high-dim data',
            'Decision Tree'      :'Most interpretable, fast',
            'Logistic Regression':'Fastest training, transparent',
            'Neural Network'     :'Learns complex non-linear patterns',
            }.get(name,'—')

def model_cons(name):
    return {'Random Forest'      :'Slower than single tree',
            'SVM'                :'Very slow on large datasets',
            'Decision Tree'      :'Prone to overfitting',
            'Logistic Regression':'Assumes linear boundary',
            'Neural Network'     :'Needs more data, hard to tune',
            }.get(name,'—')


# =============================================================================
# SECTION 2 — LOAD RESULTS
# =============================================================================

@st.cache_data
def load_results():
    p = 'models/results/all_results.json'
    return json.load(open(p)) if os.path.exists(p) else {}

st.title('🏆 Model Comparison')
st.markdown('*Accuracy · F1 · AUC · ROC Curves · Cross-Validation · Learning Curves · Hyperparameters*')
st.markdown('---')

results = load_results()
if not results:
    st.error("No results found.  Run `python train_model.py` first!")
    st.stop()


# =============================================================================
# SECTION 3 — PERFORMANCE BAR CHART
# =============================================================================

st.markdown('### 📊 Overall Performance')
st.plotly_chart(plot_model_comparison(results), use_container_width=True)


# =============================================================================
# SECTION 4 — AUC METRIC CARDS
# =============================================================================

st.markdown('---')
st.markdown('### 🎯 AUC Scores  (1.0 = perfect · 0.5 = random)')
cols = st.columns(len(results))
for col, (name, res) in zip(cols, results.items()):
    auc_v = res.get('roc_auc',{}).get('macro_avg_auc', None)
    if auc_v:
        col.metric(name, f'{auc_v:.4f}',
                   '✓ Excellent' if auc_v>0.95 else 'Good' if auc_v>0.85 else 'Fair')


# =============================================================================
# SECTION 5 — ROC CURVES
# =============================================================================

st.markdown('---')
st.markdown('### 📈 ROC Curves')
class_names = [k for k in list(results.values())[0].get('roc_auc',{}).keys()
               if k != 'macro_avg_auc']
if class_names:
    sel_cls = st.selectbox('Class to view:', class_names)
    fig_roc = go.Figure()
    for name, res in results.items():
        roc = res.get('roc_auc',{}).get(sel_cls)
        if roc:
            fig_roc.add_trace(go.Scatter(
                x=roc['fpr'], y=roc['tpr'], mode='lines',
                name=f"{name} (AUC={roc['auc']:.3f})",
                line=dict(color=model_color(name), width=2)))
    fig_roc.add_trace(go.Scatter(x=[0,1],y=[0,1],mode='lines',
                                  name='Random (AUC=0.5)',
                                  line=dict(color='gray',dash='dash',width=1)))
    fig_roc.update_layout(title=f'ROC Curves — {sel_cls}',
                          xaxis_title='False Positive Rate',
                          yaxis_title='True Positive Rate', height=450)
    st.plotly_chart(fig_roc, use_container_width=True)
    st.info("Curve hugging top-left = perfect model.  Dashed line = random guessing.")


# =============================================================================
# SECTION 6 — CROSS-VALIDATION RESULTS
# =============================================================================

st.markdown('---')
st.markdown('### 🔄 5-Fold Cross-Validation')
has_cv = any('cross_validation' in r for r in results.values())
if has_cv:
    cv_rows = []
    for name, res in results.items():
        cv = res.get('cross_validation',{})
        f1 = cv.get('f1_weighted',{})
        cv_rows.append({'Model':name,
                        'CV F1 Mean (%)' :round(f1.get('mean',0)*100,2),
                        'CV F1 Std (%)' :round(f1.get('std',0)*100,2),
                        'CV Accuracy (%)':round(cv.get('accuracy',{}).get('mean',0)*100,2)})
    st.dataframe(pd.DataFrame(cv_rows), use_container_width=True, hide_index=True)

    fig_cv = go.Figure()
    for r in cv_rows:
        fig_cv.add_trace(go.Bar(
            x=[r['Model']], y=[r['CV F1 Mean (%)']],
            error_y=dict(type='data',array=[r['CV F1 Std (%)']*2],visible=True),
            marker_color=model_color(r['Model']),
            text=f"{r['CV F1 Mean (%)']:.1f}%", textposition='outside',
            name=r['Model']))
    fig_cv.update_layout(title='5-Fold CV F1 (mean ± 2×std)',
                         yaxis=dict(range=[0,115]),
                         yaxis_title='F1-Score (%)', showlegend=False, height=380)
    st.plotly_chart(fig_cv, use_container_width=True)
else:
    st.info("Run `python train_model.py` without `--no-cv`.")


# =============================================================================
# SECTION 7 — LEARNING CURVES
# =============================================================================

st.markdown('---')
st.markdown('### 📉 Learning Curves  *(large gap = overfitting)*')
has_lc = any('learning_curves' in r for r in results.values())
if has_lc:
    lc_sel = st.selectbox('Model:', list(results.keys()), key='lc')
    lc     = results[lc_sel].get('learning_curves',{})
    if lc:
        sizes   = lc['train_sizes']
        tr_mean = np.array(lc['train_mean'])*100
        tr_std  = np.array(lc['train_std'])*100
        vl_mean = np.array(lc['val_mean'])*100
        vl_std  = np.array(lc['val_std'])*100
        fig_lc  = go.Figure()
        # shaded bands
        fig_lc.add_trace(go.Scatter(
            x=sizes+sizes[::-1],
            y=np.concatenate([tr_mean+tr_std,(tr_mean-tr_std)[::-1]]),
            fill='toself',fillcolor='rgba(99,110,250,.15)',
            line=dict(color='rgba(0,0,0,0)'),showlegend=False))
        fig_lc.add_trace(go.Scatter(x=sizes,y=tr_mean,name='Train F1',
                                     line=dict(color='#636EFA',width=2)))
        fig_lc.add_trace(go.Scatter(
            x=sizes+sizes[::-1],
            y=np.concatenate([vl_mean+vl_std,(vl_mean-vl_std)[::-1]]),
            fill='toself',fillcolor='rgba(239,85,59,.15)',
            line=dict(color='rgba(0,0,0,0)'),showlegend=False))
        fig_lc.add_trace(go.Scatter(x=sizes,y=vl_mean,name='Validation F1',
                                     line=dict(color='#EF553B',width=2)))
        gap = float(tr_mean[-1]-vl_mean[-1])
        fig_lc.update_layout(
            title=f'Learning Curve — {lc_sel}  |  '
                  f'{"⚠️ Overfitting" if gap>5 else "✅ Good fit"} (gap={gap:.1f}%)',
            xaxis_title='Training Size', yaxis_title='F1-Score (%)', height=400)
        st.plotly_chart(fig_lc, use_container_width=True)
else:
    st.info("Run `python train_model.py` without `--no-lc`.")


# =============================================================================
# SECTION 8 — RADAR CHART
# =============================================================================

st.markdown('---')
st.markdown('### 🕸️ Radar Chart  *(larger area = better overall)*')
m_keys  = ['accuracy','precision','recall','f1']
m_lbls  = ['Accuracy','Precision','Recall','F1-Score']
fig_rad = go.Figure()
for name, res in results.items():
    vals = [res.get(m,0)*100 for m in m_keys]+[res.get(m_keys[0],0)*100]
    fig_rad.add_trace(go.Scatterpolar(
        r=vals, theta=m_lbls+[m_lbls[0]], fill='toself',
        name=name, opacity=0.5, line=dict(color=model_color(name))))
fig_rad.update_layout(polar=dict(radialaxis=dict(visible=True,range=[0,100])),
                      height=500, title='All Models Radar')
st.plotly_chart(fig_rad, use_container_width=True)


# =============================================================================
# SECTION 9 — BEST HYPERPARAMETERS
# =============================================================================

st.markdown('---')
st.markdown('### ⚙️ Best Hyperparameters (GridSearchCV)')
param_rows = [{'Model':n, 'Best Params': json.dumps(r.get('best_params',{})) or 'Default (fast mode)'}
              for n,r in results.items()]
st.dataframe(pd.DataFrame(param_rows), use_container_width=True, hide_index=True)


# =============================================================================
# SECTION 10 — FULL TABLE
# =============================================================================

st.markdown('---')
st.markdown('### 📋 Complete Results Table')
best_f1 = max(r.get('f1',0) for r in results.values())
rows = []
for name, res in results.items():
    auc_v = res.get('roc_auc',{}).get('macro_avg_auc',0)
    cv_f1 = res.get('cross_validation',{}).get('f1_weighted',{}).get('mean',0)
    cv_std= res.get('cross_validation',{}).get('f1_weighted',{}).get('std',0)
    rows.append({
        'Model'     :('🏆 ' if res.get('f1',0)==best_f1 else '')+name,
        'Accuracy'  :f"{res.get('accuracy',0)*100:.2f}%",
        'Precision' :f"{res.get('precision',0)*100:.2f}%",
        'Recall'    :f"{res.get('recall',0)*100:.2f}%",
        'F1-Score'  :f"{res.get('f1',0)*100:.2f}%",
        'AUC'       :f"{auc_v:.4f}",
        'CV F1'     :f"{cv_f1*100:.2f}%±{cv_std*100:.2f}%" if cv_f1 else 'N/A',
        'Time'      :f"{res.get('training_time',0):.1f}s",
        'Pros'      :model_pros(name),
        'Cons'      :model_cons(name),
    })
rows.sort(key=lambda r: float(r['F1-Score'].replace('%','')), reverse=True)
st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
