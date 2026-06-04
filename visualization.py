# =============================================================================
# FILE 6/14 — utils/visualization.py
# PURPOSE : All chart/graph helper functions used by the Streamlit pages.
#           Returns Plotly Figure objects that Streamlit renders with
#           st.plotly_chart().
#
# FUNCTIONS:
#   plot_confusion_matrix    — heatmap of true vs predicted labels
#   plot_model_comparison    — grouped bar chart for all models
#   plot_attack_distribution — donut pie chart of label counts
#   plot_feature_importance  — horizontal bar chart (Random Forest)
#   plot_metric_gauge        — speedometer gauge for one metric
#
# AUTHOR  : Muhammad Rafay Imtiaz | 2022-ag-6278 | BSCS 7th Sem
# ADVISOR : Mr. Sohaib Nawaz | UAF Sub Campus Toba Tek Singh
# =============================================================================

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import confusion_matrix


# =============================================================================
# SECTION 1 — CONFUSION MATRIX
# =============================================================================

def plot_confusion_matrix(y_true, y_pred, class_names, title='Confusion Matrix'):
    """
    Normalised confusion matrix heatmap.
    Rows = actual labels, Columns = predicted labels.
    Diagonal cells = correct predictions (higher % is better).
    """
    cm = confusion_matrix(y_true, y_pred)
    # Normalise each row so values are 0–1 (percentage correctly classified)
    cm_norm = cm.astype('float') / (cm.sum(axis=1, keepdims=True) + 1e-9)

    fig = px.imshow(
        cm_norm,
        labels=dict(x='Predicted', y='Actual', color='Rate'),
        x=class_names, y=class_names,
        color_continuous_scale='Blues',
        title=title,
        text_auto='.2f',
    )
    fig.update_layout(height=500,
                      xaxis_title='Predicted Attack Type',
                      yaxis_title='Actual Attack Type')
    return fig


# =============================================================================
# SECTION 2 — MODEL COMPARISON BAR CHART
# =============================================================================

def plot_model_comparison(results_dict):
    """
    Grouped bar chart comparing Accuracy, Precision, Recall, F1
    for every model in results_dict.

    Args:
        results_dict: {model_name: {accuracy, precision, recall, f1}}
    """
    models  = list(results_dict.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    labels  = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    colors  = ['#636EFA', '#EF553B', '#00CC96', '#AB63FA']

    fig = go.Figure()
    for metric, label, color in zip(metrics, labels, colors):
        values = [results_dict[m].get(metric, 0) * 100 for m in models]
        fig.add_trace(go.Bar(
            name=label, x=models, y=values,
            text=[f'{v:.1f}%' for v in values],
            textposition='outside',
            marker_color=color,
        ))

    fig.update_layout(
        barmode='group',
        title='Model Performance Comparison',
        xaxis_title='ML Model',
        yaxis_title='Score (%)',
        yaxis=dict(range=[0, 115]),
        height=450,
        legend_title='Metric',
    )
    return fig


# =============================================================================
# SECTION 3 — ATTACK DISTRIBUTION PIE CHART
# =============================================================================

def plot_attack_distribution(label_series, title='Attack Distribution'):
    """
    Donut chart showing the proportion of each attack type.

    Args:
        label_series: pd.Series of label strings
    """
    counts = label_series.value_counts()
    fig = px.pie(
        values=counts.values, names=counts.index,
        title=title, hole=0.4,
        color_discrete_sequence=px.colors.qualitative.Set3,
    )
    fig.update_traces(textposition='inside', textinfo='percent+label')
    fig.update_layout(height=400)
    return fig


# =============================================================================
# SECTION 4 — FEATURE IMPORTANCE (Random Forest only)
# =============================================================================

def plot_feature_importance(model, feature_names, top_n=15):
    """
    Horizontal bar chart of the top_n most important features.
    Only works with tree-based models that expose feature_importances_.

    Args:
        model        : trained sklearn model
        feature_names: list of feature column names
        top_n        : how many features to display
    """
    if not hasattr(model, 'feature_importances_'):
        return None

    feat_df = pd.DataFrame({
        'Feature'   : [f.strip() for f in feature_names],
        'Importance': model.feature_importances_,
    }).sort_values('Importance', ascending=True).tail(top_n)

    fig = px.bar(
        feat_df, x='Importance', y='Feature',
        orientation='h',
        title=f'Top {top_n} Most Important Features',
        color='Importance',
        color_continuous_scale='Viridis',
    )
    fig.update_layout(height=500,
                      xaxis_title='Importance Score',
                      coloraxis_showscale=False)
    return fig


# =============================================================================
# SECTION 5 — METRIC GAUGE (speedometer)
# =============================================================================

def plot_metric_gauge(value, title, color='blue'):
    """
    Speedometer-style gauge for a single metric value (0–1).

    Args:
        value : float between 0 and 1
        title : gauge label
        color : needle/bar color
    """
    fig = go.Figure(go.Indicator(
        mode='gauge+number+delta',
        value=value * 100,
        number={'suffix': '%', 'font': {'size': 24}},
        title={'text': title, 'font': {'size': 14}},
        delta={'reference': 90},
        gauge={
            'axis': {'range': [0, 100]},
            'bar' : {'color': color},
            'steps': [
                {'range': [0,  60], 'color': '#ffcccc'},
                {'range': [60, 80], 'color': '#ffffcc'},
                {'range': [80,100], 'color': '#ccffcc'},
            ],
            'threshold': {
                'line'     : {'color': 'red', 'width': 4},
                'thickness': 0.75,
                'value'    : 90,
            },
        },
    ))
    fig.update_layout(height=250, margin=dict(t=40, b=0))
    return fig
