# =============================================================================
# FILE 11/14 — pages/3_Live_Simulation.py
# PURPOSE : Real-time network traffic simulation.  Every tick one traffic
#           record is generated (normal or random attack), classified by the
#           ML model, and the result is shown on the live chart.
#
# AUTHOR  : Muhammad Rafay Imtiaz | 2022-ag-6278 | BSCS 7th Sem
# ADVISOR : Mr. Sohaib Nawaz | UAF Sub Campus Toba Tek Singh
# =============================================================================

import time, random
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.express as px

from utils.simulation import (
    generate_normal_traffic, ATTACK_GENERATORS)

st.set_page_config(page_title='Live Simulation — CyberGuard AI',
                   page_icon='📡', layout='wide')

# =============================================================================
# SECTION 1 — SESSION STATE
# =============================================================================

for k, v in [('sim_running',False),('sim_history',[]),
             ('sim_tick',0),('sim_alerts',[])]:
    if k not in st.session_state:
        st.session_state[k] = v

# =============================================================================
# SECTION 2 — LOAD MODEL
# =============================================================================

@st.cache_resource
def load_model():
    try:
        return (joblib.load('models/saved/random_forest.pkl'),
                joblib.load('data/processed/scaler.pkl'),
                joblib.load('data/processed/label_encoder.pkl'),
                joblib.load('data/processed/feature_names.pkl'))
    except Exception:
        return None, None, None, None

# =============================================================================
# SECTION 3 — SINGLE-RECORD PREDICTION
# =============================================================================

def predict_one(record_df, model, scaler, le, feature_names):
    """Predict class of one traffic record; return (label, confidence%)."""
    record_df.columns = record_df.columns.str.strip()
    feat = []
    for f in feature_names:
        col = f.strip()
        val = float(record_df[col].values[0]) if col in record_df.columns else 0.0
        feat.append(0.0 if (np.isnan(val) or np.isinf(val)) else val)
    X = np.array(feat, dtype=np.float32).reshape(1, -1)
    X_scaled = scaler.transform(X)
    pred     = le.inverse_transform(model.predict(X_scaled))[0]
    conf     = float(np.max(model.predict_proba(X_scaled))) * 100 \
               if hasattr(model,'predict_proba') else 0.0
    return pred, conf

# =============================================================================
# SECTION 4 — PAGE HEADER + CONTROLS
# =============================================================================

st.title('📡 Live Network Traffic Simulation')
st.markdown('*Watch network traffic being classified by the ML model in real time*')
st.markdown('---')

model, scaler, le, features = load_model()
if model is None:
    st.error("Models not found.  Run `python train_model.py --fast` first!")
    st.stop()

c1,c2,c3,c4 = st.columns(4)
with c1: atk_prob   = st.slider('🎲 Attack probability', 0.0, 1.0, 0.30, 0.05)
with c2:
    speed_lbl = st.selectbox('⚡ Speed', ['Slow (1s)','Normal (0.5s)','Fast (0.2s)'], index=1)
    delay     = {'Slow (1s)':1.0,'Normal (0.5s)':0.5,'Fast (0.2s)':0.2}[speed_lbl]
with c3: max_hist = st.slider('📜 History size', 20, 150, 60, 10)
with c4:
    st.markdown('### Controls')
    bc1, bc2 = st.columns(2)
    if bc1.button('▶️ Start', use_container_width=True, type='primary'):
        st.session_state.sim_running = True
    if bc2.button('⏹ Stop',  use_container_width=True):
        st.session_state.sim_running = False
    if st.button('🗑️ Clear', use_container_width=True):
        st.session_state.sim_history = []
        st.session_state.sim_alerts  = []
        st.session_state.sim_tick    = 0

st.markdown('---')

# ── Placeholders ─────────────────────────────────────────────────────────────
status_ph  = st.empty()
metric_phs = [c.empty() for c in st.columns(5)]
chart_ph   = st.empty()
st.markdown('### 🔬 Latest Record')
latest_ph  = st.empty()
st.markdown('### 🚨 Recent Alerts')
alert_ph   = st.empty()

# =============================================================================
# SECTION 5 — SIMULATION LOOP
# =============================================================================

if st.session_state.sim_running:
    status_ph.success('🟢 **SIMULATION RUNNING** — ML model classifying traffic live')

    # Generate one record
    if random.random() < atk_prob:
        gen  = random.choice(list(ATTACK_GENERATORS.values()))
        rec  = gen(1)
    else:
        rec  = generate_normal_traffic(1)

    pred, conf = predict_one(rec.copy(), model, scaler, le, features)

    entry = {
        'Tick'           : st.session_state.sim_tick,
        'Time'           : pd.Timestamp.now().strftime('%H:%M:%S'),
        'True_Label'     : rec['Label'].values[0],
        'Predicted'      : pred,
        'Confidence (%)'  : round(conf, 1),
        'Flow Packets/s' : rec['Flow Packets/s'].values[0],
        'Is_Attack'      : pred != 'Normal',
    }
    st.session_state.sim_history.append(entry)
    st.session_state.sim_tick += 1
    if len(st.session_state.sim_history) > max_hist:
        st.session_state.sim_history = st.session_state.sim_history[-max_hist:]

    if pred != 'Normal':
        st.session_state.sim_alerts.insert(0, {
            'Time':entry['Time'],'Attack':pred,
            'Confidence':f"{conf:.1f}%",
            'Packets/s':f"{entry['Flow Packets/s']:.0f}"})
        if len(st.session_state.sim_alerts) > 20:
            st.session_state.sim_alerts = st.session_state.sim_alerts[:20]

    hist = pd.DataFrame(st.session_state.sim_history)
    total  = len(hist)
    n_atk  = int(hist['Is_Attack'].sum())
    n_norm = total - n_atk
    rate   = n_atk / total * 100 if total else 0

    for ph, (lbl, val, delta) in zip(metric_phs, [
        ('📊 Total',  str(total),         None),
        ('✅ Normal', str(n_norm),         f'{100-rate:.0f}%'),
        ('🚨 Attacks',str(n_atk),         f'{rate:.0f}%'),
        ('🎯 Last',   pred,               None),
        ('💪 Conf.',  f'{conf:.1f}%',     None),
    ]):
        ph.metric(lbl, val, delta)

    if len(hist) > 1:
        hist['Type'] = hist['Is_Attack'].map({True:'Attack',False:'Normal'})
        fig = px.scatter(hist.tail(50), x='Tick', y='Flow Packets/s',
                         color='Type',
                         color_discrete_map={'Normal':'#56d364','Attack':'#ff7b72'},
                         size='Confidence (%)',
                         hover_data=['Predicted','Confidence (%)'],
                         title='Live Monitor — last 50 flows')
        fig.update_layout(height=300, margin=dict(t=40,b=20,l=40,r=20))
        chart_ph.plotly_chart(fig, use_container_width=True)

    clr = '#3d0000' if pred != 'Normal' else '#003d1a'
    brd = '#ff7b72' if pred != 'Normal' else '#56d364'
    ico = '🚨' if pred != 'Normal' else '✅'
    latest_ph.markdown(f"""
    <div style="background:{clr};border-left:4px solid {brd};
                padding:10px 16px;border-radius:4px">
      {ico} <strong>Prediction:</strong>
      <span style="color:{brd};font-size:1.1rem"> {pred}</span>
      &nbsp;|&nbsp; <strong>Confidence:</strong> {conf:.1f}%
      &nbsp;|&nbsp; <strong>Packets/s:</strong> {entry['Flow Packets/s']:.0f}
      &nbsp;|&nbsp; <strong>Time:</strong> {entry['Time']}
    </div>""", unsafe_allow_html=True)

    if st.session_state.sim_alerts:
        alert_ph.dataframe(pd.DataFrame(st.session_state.sim_alerts),
                           use_container_width=True, hide_index=True)
    else:
        alert_ph.success('✅ No attacks detected yet.')

    time.sleep(delay)
    st.rerun()

else:
    status_ph.info("⏸️ **PAUSED** — Press ▶️ Start to begin monitoring")
    if st.session_state.sim_history:
        hist  = pd.DataFrame(st.session_state.sim_history)
        total = len(hist); n_atk = int(hist['Is_Attack'].sum())
        for ph, (l,v) in zip(metric_phs,[
            ('📊 Total',str(total)),('✅ Normal',str(total-n_atk)),
            ('🚨 Attacks',str(n_atk)),
            ('📈 Rate',f"{n_atk/total*100:.1f}%"),
            ('🔢 Ticks', str(st.session_state.sim_tick))]):
            ph.metric(l, v)
        hist['Type'] = hist['Is_Attack'].map({True:'Attack',False:'Normal'})
        fig = px.histogram(hist, x='Predicted', color='Predicted',
                           title='Attack Type Distribution (last run)')
        chart_ph.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Press ▶️ Start to begin the live simulation!")
