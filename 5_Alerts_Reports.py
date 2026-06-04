# =============================================================================
# FILE 13/14 — pages/5_Alerts_Reports.py
# PURPOSE : Display attack alert log (from live simulation + sample alerts),
#           filter by type/severity, show distribution charts, and let the
#           user download a CSV security report.
#
# AUTHOR  : Muhammad Rafay Imtiaz | 2022-ag-6278 | BSCS 7th Sem
# ADVISOR : Mr. Sohaib Nawaz | UAF Sub Campus Toba Tek Singh
# =============================================================================

import streamlit as st
import pandas as pd
import plotly.express as px
from datetime import datetime

st.set_page_config(page_title='Alerts & Reports — CyberGuard AI',
                   page_icon='🚨', layout='wide')

# =============================================================================
# SECTION 1 — SAMPLE ALERTS (always visible for demo)
# =============================================================================

SAMPLE_ALERTS = [
    {'Time':'14:32:01','Attack Type':'DDoS Attack',  'Source IP':'192.168.1.105','Dest IP':'10.0.0.1', 'Confidence':'98.2%','Packets/s':'45000','Severity':'CRITICAL'},
    {'Time':'14:31:45','Attack Type':'Port Scan',    'Source IP':'192.168.1.200','Dest IP':'10.0.0.1', 'Confidence':'95.7%','Packets/s':'1200', 'Severity':'HIGH'},
    {'Time':'14:30:22','Attack Type':'Brute Force',  'Source IP':'192.168.1.77', 'Dest IP':'10.0.0.5', 'Confidence':'91.3%','Packets/s':'85',   'Severity':'HIGH'},
    {'Time':'14:29:58','Attack Type':'DoS Attack',   'Source IP':'192.168.1.33', 'Dest IP':'10.0.0.1', 'Confidence':'97.8%','Packets/s':'28000','Severity':'CRITICAL'},
    {'Time':'14:28:10','Attack Type':'Web Attack',   'Source IP':'192.168.1.151','Dest IP':'10.0.0.10','Confidence':'88.1%','Packets/s':'42',   'Severity':'MEDIUM'},
    {'Time':'14:27:33','Attack Type':'Port Scan',    'Source IP':'192.168.1.200','Dest IP':'10.0.0.3', 'Confidence':'93.4%','Packets/s':'900',  'Severity':'HIGH'},
    {'Time':'14:26:05','Attack Type':'DDoS Attack',  'Source IP':'192.168.1.105','Dest IP':'10.0.0.1', 'Confidence':'99.1%','Packets/s':'52000','Severity':'CRITICAL'},
    {'Time':'14:25:44','Attack Type':'Brute Force',  'Source IP':'192.168.1.88', 'Dest IP':'10.0.0.5', 'Confidence':'87.6%','Packets/s':'72',   'Severity':'HIGH'},
    {'Time':'14:24:18','Attack Type':'Web Attack',   'Source IP':'192.168.1.60', 'Dest IP':'10.0.0.10','Confidence':'82.3%','Packets/s':'35',   'Severity':'MEDIUM'},
    {'Time':'14:23:02','Attack Type':'DoS Attack',   'Source IP':'192.168.1.44', 'Dest IP':'10.0.0.2', 'Confidence':'94.5%','Packets/s':'19000','Severity':'CRITICAL'},
]

# Merge live simulation alerts with sample alerts
sim_alerts = st.session_state.get('sim_alerts', [])
all_alerts = SAMPLE_ALERTS.copy()
for a in sim_alerts:
    all_alerts.insert(0, {
        'Time'       : a.get('Time',''),
        'Attack Type': a.get('Attack',''),
        'Source IP'  : 'Simulated',
        'Dest IP'    : 'Simulated',
        'Confidence' : a.get('Confidence',''),
        'Packets/s'  : a.get('Packets/s',''),
        'Severity'   : 'HIGH',
    })

alerts_df = pd.DataFrame(all_alerts)

# =============================================================================
# SECTION 2 — PAGE HEADER + SUMMARY METRICS
# =============================================================================

st.title('🚨 Alerts & Reports')
st.markdown('*View attack alerts, filter by type/severity, download security report*')
st.markdown('---')

total    = len(alerts_df)
critical = (alerts_df['Severity']=='CRITICAL').sum()
high     = (alerts_df['Severity']=='HIGH').sum()
medium   = (alerts_df['Severity']=='MEDIUM').sum()

c1,c2,c3,c4 = st.columns(4)
c1.metric('🚨 Total Alerts', total)
c2.metric('🔴 Critical',     critical)
c3.metric('🟠 High',         high)
c4.metric('🟡 Medium',       medium)
st.markdown('---')

# =============================================================================
# SECTION 3 — FILTERS
# =============================================================================

st.markdown('### 🔍 Filter Alerts')
fc1, fc2 = st.columns(2)
with fc1:
    atk_types = ['All'] + sorted(alerts_df['Attack Type'].unique().tolist())
    sel_type  = st.selectbox('Attack Type:', atk_types)
with fc2:
    sel_sev   = st.selectbox('Severity:', ['All','CRITICAL','HIGH','MEDIUM'])

filtered = alerts_df.copy()
if sel_type != 'All': filtered = filtered[filtered['Attack Type']==sel_type]
if sel_sev  != 'All': filtered = filtered[filtered['Severity']==sel_sev]
st.markdown(f"*Showing {len(filtered)} alerts*")

# =============================================================================
# SECTION 4 — STYLED ALERTS TABLE
# =============================================================================

st.markdown('### 📋 Alert Log')

def sev_color(val):
    return ('background-color:#5c1a1a;color:#ff7b72;font-weight:bold' if val=='CRITICAL'
       else 'background-color:#3d2200;color:#ffa657;font-weight:bold' if val=='HIGH'
       else 'background-color:#3d3000;color:#d29922;font-weight:bold' if val=='MEDIUM'
       else '')

def atk_color(val):
    if 'DDoS' in val or 'DoS' in val: return 'color:#ff7b72;font-weight:bold'
    if 'Brute' in val:                 return 'color:#ffa657;font-weight:bold'
    if 'Port'  in val:                 return 'color:#d29922;font-weight:bold'
    if 'Web'   in val or 'SQL' in val: return 'color:#58a6ff;font-weight:bold'
    return ''

styled = (filtered.style
          .applymap(sev_color, subset=['Severity'])
          .applymap(atk_color, subset=['Attack Type']))
st.dataframe(styled, use_container_width=True, hide_index=True)

# =============================================================================
# SECTION 5 — CHARTS
# =============================================================================

st.markdown('---')
st.markdown('### 📊 Distribution Charts')
ch1, ch2 = st.columns(2)

with ch1:
    counts = filtered['Attack Type'].value_counts()
    fig_b  = px.bar(x=counts.index, y=counts.values,
                    title='Attacks by Type', labels={'x':'Type','y':'Count'},
                    color=counts.values, color_continuous_scale='Reds')
    fig_b.update_layout(height=300, coloraxis_showscale=False)
    st.plotly_chart(fig_b, use_container_width=True)

with ch2:
    scnts = filtered['Severity'].value_counts()
    fig_p = px.pie(values=scnts.values, names=scnts.index,
                   title='Alerts by Severity', hole=0.4,
                   color=scnts.index,
                   color_discrete_map={'CRITICAL':'#ff7b72','HIGH':'#ffa657',
                                       'MEDIUM':'#d29922','LOW':'#56d364'})
    fig_p.update_layout(height=300)
    st.plotly_chart(fig_p, use_container_width=True)

# =============================================================================
# SECTION 6 — DOWNLOAD REPORT
# =============================================================================

st.markdown('---')
st.markdown('### 📄 Generate Security Report')

rc1, rc2 = st.columns(2)
with rc1:
    rpt_title   = st.text_input('Report Title:', 'CyberGuard AI — Security Report')
    analyst     = st.text_input('Analyst Name:', 'Muhammad Rafay Imtiaz')
    inc_summary = st.checkbox('Include Summary Statistics', True)
    inc_alerts  = st.checkbox('Include Full Alert Log',     True)

with rc2:
    st.markdown('#### Preview:')
    st.code(f"""{rpt_title}
Generated : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Analyst   : {analyst}

SUMMARY
  Total Alerts : {total}
  Critical     : {critical}
  High         : {high}
  Medium       : {medium}""", language='text')

if st.button('📥 Generate & Download CSV Report', type='primary'):
    lines = [rpt_title,
             f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
             f"Analyst:   {analyst}",
             "System:    CyberGuard AI — ML-Based Cyber Attack Detection",
             "FYP:       Muhammad Rafay Imtiaz | UAF Sub Campus TTS", ""]
    if inc_summary:
        lines += [f"Total Alerts: {total}",f"Critical: {critical}",
                  f"High: {high}",f"Medium: {medium}",""]
    if inc_alerts:
        lines.append("ALERT LOG")
    report = "\n".join(lines) + "\n\n" + filtered.to_csv(index=False)
    st.download_button(
        '⬇️ Download CSV',
        report.encode(),
        f"security_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
        'text/csv')
    st.success("✅ Report ready — click Download CSV above.")

st.markdown('---')
if st.button('🗑️ Clear Session Alerts'):
    if 'sim_alerts' in st.session_state:
        st.session_state.sim_alerts = []
    st.success('Session alerts cleared.')
    st.rerun()
