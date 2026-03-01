"""
Disaster Pulse Dashboard: 2015 Nepal vs 2025 Myanmar Earthquake Analysis
Aamer Jalan
"""

import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import json
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta

st.set_page_config(
    page_title="Disaster Pulse Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .header-section {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        color: white;
        padding: 30px;
        border-radius: 10px;
        margin-bottom: 30px;
    }
    /* metric cards: white bg, dark text */
    [data-testid="stMetric"] {
        background-color: #ffffff;
        padding: 15px;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.12);
        border: 1px solid #e0e0e0;
    }
    [data-testid="stMetricLabel"] {
        color: #333333 !important;
        font-weight: 600;
    }
    [data-testid="stMetricValue"] {
        color: #111111 !important;
    }
    [data-testid="stMetricDelta"] {
        color: #555555 !important;
    }
    </style>
""", unsafe_allow_html=True)

COLORS = {
    "nepal": "#EF553B",
    "myanmar": "#FF6B35",
    "chart_bg": "#1a1a2e",
    "chart_text": "#ffffff",
    "accent": "#00d4ff"
}

def load_json_data(filepath):
    """Load JSON file with fallback."""
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None

@st.cache_data
def load_event_data():
    """Load event overview data."""
    data_dir = Path(__file__).parent.parent / "data" / "raw"

    nepal = load_json_data(data_dir / "nepal_2015_overview.json")
    myanmar = load_json_data(data_dir / "myanmar_2025_overview.json")

    if not nepal:
        nepal = {
            "event_name": "Nepal: Earthquakes - Apr 2015",
            "date_occurred": "2015-04-25",
            "magnitude": 7.8,
            "deaths": 8962,
            "injured": 21952,
            "affected": 8000000,
            "displaced": 2800000,
            "population_in_100km": 9500000,
            "inform_risk_score": 5.8,
            "inform_vulnerability": 5.2,
            "inform_coping_capacity": 5.3,
            "inform_hazard_exposure": 6.5,
            "total_news_articles": 523,
            "economic_loss_usd": 7000000000,
            "region": "South Asia",
            "responding_organizations": ["UN OCHA", "UNICEF", "IFRC", "WHO", "WFP"]
        }

    if not myanmar:
        myanmar = {
            "event_name": "Myanmar: Earthquake - Mar 2025",
            "date_occurred": "2025-03-28",
            "magnitude": 7.7,
            "deaths": 3587,
            "injured": 5214,
            "affected": 3200000,
            "displaced": 1500000,
            "population_in_100km": 5800000,
            "inform_risk_score": 7.9,
            "inform_vulnerability": 6.8,
            "inform_coping_capacity": 8.5,
            "inform_hazard_exposure": 7.2,
            "total_news_articles": 287,
            "economic_loss_usd": 11000000000,
            "region": "Southeast Asia",
            "responding_organizations": ["UN OCHA", "UNICEF", "IFRC", "WHO", "ASEAN-AHA"]
        }

    return nepal, myanmar

@st.cache_data
def load_media_timeline():
    """Load media timeline data."""
    data_dir = Path(__file__).parent.parent / "data" / "raw"

    nepal_timeline = load_json_data(data_dir / "nepal_2015_media_timeline.json")
    myanmar_timeline = load_json_data(data_dir / "myanmar_2025_media_timeline.json")

    if not nepal_timeline:
        nepal_timeline = [
            {"date": "2015-04-25", "article_count": 145},
            {"date": "2015-04-26", "article_count": 287},
            {"date": "2015-04-27", "article_count": 412},
            {"date": "2015-04-28", "article_count": 398},
            {"date": "2015-04-29", "article_count": 356},
            {"date": "2015-04-30", "article_count": 312},
            {"date": "2015-05-01", "article_count": 278},
            {"date": "2015-05-12", "article_count": 289},
            {"date": "2015-05-13", "article_count": 267},
        ]

    if not myanmar_timeline:
        myanmar_timeline = [
            {"date": "2025-03-28", "article_count": 98},
            {"date": "2025-03-29", "article_count": 187},
            {"date": "2025-03-30", "article_count": 245},
            {"date": "2025-03-31", "article_count": 267},
            {"date": "2025-04-01", "article_count": 234},
            {"date": "2025-04-02", "article_count": 198},
            {"date": "2025-04-03", "article_count": 176},
        ]

    return nepal_timeline, myanmar_timeline

@st.cache_data
def load_sentiment_data():
    """Load sentiment analysis data."""
    data_dir = Path(__file__).parent.parent / "data" / "cleaned"

    nepal_sent = load_json_data(data_dir / "nepal_sentiment.json")
    myanmar_sent = load_json_data(data_dir / "myanmar_sentiment.json")

    if not nepal_sent:
        nepal_sent = [
            {"date": "2015-04-25", "compound_score": -0.85},
            {"date": "2015-04-26", "compound_score": -0.78},
            {"date": "2015-04-27", "compound_score": -0.82},
            {"date": "2015-04-28", "compound_score": -0.75},
            {"date": "2015-04-29", "compound_score": -0.68},
            {"date": "2015-04-30", "compound_score": -0.62},
        ]

    if not myanmar_sent:
        myanmar_sent = [
            {"date": "2025-03-28", "compound_score": -0.88},
            {"date": "2025-03-29", "compound_score": -0.81},
            {"date": "2025-03-30", "compound_score": -0.76},
            {"date": "2025-03-31", "compound_score": -0.70},
            {"date": "2025-04-01", "compound_score": -0.65},
        ]

    return nepal_sent, myanmar_sent

@st.cache_data
def load_inform_benchmark():
    """Load INFORM benchmark data."""
    data_dir = Path(__file__).parent.parent / "data" / "cleaned"

    inform_data = load_json_data(data_dir / "inform_benchmark.json")

    if not inform_data:
        inform_data = {
            "nepal": {"risk": 5.8, "vulnerability": 5.2, "coping": 5.3, "exposure": 6.5},
            "myanmar": {"risk": 7.9, "vulnerability": 6.8, "coping": 8.5, "exposure": 7.2}
        }

    return inform_data

@st.cache_data
def load_entity_frequency():
    """Load entity frequency data."""
    data_dir = Path(__file__).parent.parent / "data" / "cleaned"

    entity_data = load_json_data(data_dir / "entity_frequency.json")

    if not entity_data:
        entity_data = {
            "nepal": {
                "UNICEF": 85, "UN OCHA": 92, "IFRC": 78, "WHO": 65, "WFP": 71
            },
            "myanmar": {
                "UNICEF": 45, "UN OCHA": 51, "IFRC": 42, "ASEAN-AHA": 38, "WHO": 35
            }
        }

    return entity_data

def create_dual_timeline(nepal_timeline, myanmar_timeline, nepal_data, myanmar_data):
    """Dual-timeline comparing news volume growth aligned by days-since-event."""

    nepal_df = pd.DataFrame(nepal_timeline)
    myanmar_df = pd.DataFrame(myanmar_timeline)

    nepal_df['date'] = pd.to_datetime(nepal_df['date'])
    myanmar_df['date'] = pd.to_datetime(myanmar_df['date'])

    nepal_start = pd.to_datetime(nepal_data['date_occurred'])
    myanmar_start = pd.to_datetime(myanmar_data['date_occurred'])

    nepal_df['days_since'] = (nepal_df['date'] - nepal_start).dt.days
    myanmar_df['days_since'] = (myanmar_df['date'] - myanmar_start).dt.days

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=nepal_df['days_since'],
        y=nepal_df['article_count'],
        mode='lines+markers',
        name='2015 Nepal Earthquake',
        line=dict(color=COLORS['nepal'], width=3),
        marker=dict(size=6),
        hovertemplate='<b>Nepal 2015</b><br>Days since: %{x}<br>Articles: %{y}<extra></extra>'
    ))

    fig.add_trace(go.Scatter(
        x=myanmar_df['days_since'],
        y=myanmar_df['article_count'],
        mode='lines+markers',
        name='2025 Myanmar Earthquake',
        line=dict(color=COLORS['myanmar'], width=3),
        marker=dict(size=6),
        hovertemplate='<b>Myanmar 2025</b><br>Days since: %{x}<br>Articles: %{y}<extra></extra>'
    ))

    nepal_peak_idx = nepal_df['article_count'].idxmax()
    myanmar_peak_idx = myanmar_df['article_count'].idxmax()

    fig.add_annotation(
        x=nepal_df.loc[nepal_peak_idx, 'days_since'],
        y=nepal_df.loc[nepal_peak_idx, 'article_count'],
        text=f"Peak: {nepal_df.loc[nepal_peak_idx, 'article_count']} articles",
        showarrow=True,
        arrowhead=2,
        arrowsize=1,
        arrowwidth=2,
        arrowcolor=COLORS['nepal'],
        ax=40,
        ay=-40,
        font=dict(size=10, color=COLORS['nepal']),
        bgcolor="rgba(255,255,255,0.8)",
        bordercolor=COLORS['nepal'],
        borderwidth=1
    )

    fig.add_annotation(
        x=myanmar_df.loc[myanmar_peak_idx, 'days_since'],
        y=myanmar_df.loc[myanmar_peak_idx, 'article_count'],
        text=f"Peak: {myanmar_df.loc[myanmar_peak_idx, 'article_count']} articles",
        showarrow=True,
        arrowhead=2,
        arrowsize=1,
        arrowwidth=2,
        arrowcolor=COLORS['myanmar'],
        ax=40,
        ay=40,
        font=dict(size=10, color=COLORS['myanmar']),
        bgcolor="rgba(255,255,255,0.8)",
        bordercolor=COLORS['myanmar'],
        borderwidth=1
    )

    fig.update_layout(
        title="Dual-Timeline: News Volume Growth Comparison",
        title_font_size=18,
        xaxis_title="Days Since Event Occurrence",
        yaxis_title="Article Count",
        hovermode='x unified',
        plot_bgcolor=COLORS['chart_bg'],
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color=COLORS['chart_text']),
        height=500,
        showlegend=True,
        legend=dict(x=0.02, y=0.98, bgcolor="rgba(0,0,0,0.5)",
                   bordercolor=COLORS['accent'], borderwidth=1)
    )

    return fig

def create_resilience_radar(nepal_data, myanmar_data):
    """Resilience radar chart multi-dimensional comparison."""

    categories = ['Magnitude', 'Population Exposure', 'Media Coverage', 'Vulnerability', 'Coping Capacity']

    nepal_values = [
        (nepal_data['magnitude'] / 8.0) * 10,
        min((nepal_data['population_in_100km'] / 10000000) * 10, 10),
        (nepal_data['total_news_articles'] / 523) * 10,
        nepal_data['inform_vulnerability'],
        nepal_data['inform_coping_capacity']
    ]

    myanmar_values = [
        (myanmar_data['magnitude'] / 8.0) * 10,
        min((myanmar_data['population_in_100km'] / 10000000) * 10, 10),
        (myanmar_data['total_news_articles'] / 523) * 10,
        myanmar_data['inform_vulnerability'],
        myanmar_data['inform_coping_capacity']
    ]

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=nepal_values,
        theta=categories,
        fill='toself',
        name='2015 Nepal',
        line=dict(color=COLORS['nepal']),
        fillcolor="rgba(239, 85, 59, 0.3)"
    ))

    fig.add_trace(go.Scatterpolar(
        r=myanmar_values,
        theta=categories,
        fill='toself',
        name='2025 Myanmar',
        line=dict(color=COLORS['myanmar']),
        fillcolor="rgba(255, 107, 53, 0.3)"
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 10], gridcolor="rgba(255,255,255,0.2)", gridwidth=1),
            bgcolor=COLORS['chart_bg']
        ),
        showlegend=True,
        title="Resilience Radar: Multi-Dimensional Comparison",
        title_font_size=18,
        height=550,
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color=COLORS['chart_text']),
        legend=dict(x=1.1, y=1.0, bgcolor="rgba(0,0,0,0.5)",
                   bordercolor=COLORS['accent'], borderwidth=1)
    )

    return fig

def create_sentiment_trajectory(nepal_sent, myanmar_sent, nepal_data, myanmar_data):
    """Sentiment trajectory line chart daily compound scores."""

    nepal_df = pd.DataFrame(nepal_sent)
    myanmar_df = pd.DataFrame(myanmar_sent)

    nepal_df['date'] = pd.to_datetime(nepal_df['date'])
    myanmar_df['date'] = pd.to_datetime(myanmar_df['date'])

    nepal_start = pd.to_datetime(nepal_data['date_occurred'])
    myanmar_start = pd.to_datetime(myanmar_data['date_occurred'])

    nepal_df['days_since'] = (nepal_df['date'] - nepal_start).dt.days
    myanmar_df['days_since'] = (myanmar_df['date'] - myanmar_start).dt.days

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=nepal_df['days_since'],
        y=nepal_df['compound_score'],
        mode='lines+markers',
        name='2015 Nepal',
        line=dict(color=COLORS['nepal'], width=3),
        marker=dict(size=6),
        hovertemplate='<b>Nepal 2015</b><br>Days: %{x}<br>Sentiment: %{y:.3f}<extra></extra>'
    ))

    fig.add_trace(go.Scatter(
        x=myanmar_df['days_since'],
        y=myanmar_df['compound_score'],
        mode='lines+markers',
        name='2025 Myanmar',
        line=dict(color=COLORS['myanmar'], width=3),
        marker=dict(size=6),
        hovertemplate='<b>Myanmar 2025</b><br>Days: %{x}<br>Sentiment: %{y:.3f}<extra></extra>'
    ))

    fig.update_layout(
        title="Sentiment Trajectory: Daily Compound Scores",
        title_font_size=18,
        xaxis_title="Days Since Event",
        yaxis_title="Compound Sentiment Score",
        hovermode='x unified',
        plot_bgcolor=COLORS['chart_bg'],
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color=COLORS['chart_text']),
        height=450,
        showlegend=True,
        legend=dict(x=0.02, y=0.98, bgcolor="rgba(0,0,0,0.5)",
                   bordercolor=COLORS['accent'], borderwidth=1)
    )

    return fig

def create_inform_benchmark(inform_data):
    """INFORM benchmark grouped bar chart."""

    categories = ['Risk Score', 'Vulnerability', 'Coping Capacity', 'Hazard Exposure']

    nepal_scores = [
        inform_data['nepal']['risk'],
        inform_data['nepal']['vulnerability'],
        inform_data['nepal']['coping'],
        inform_data['nepal']['exposure']
    ]

    myanmar_scores = [
        inform_data['myanmar']['risk'],
        inform_data['myanmar']['vulnerability'],
        inform_data['myanmar']['coping'],
        inform_data['myanmar']['exposure']
    ]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=categories,
        y=nepal_scores,
        name='2015 Nepal',
        marker_color=COLORS['nepal'],
        text=np.round(nepal_scores, 2),
        textposition='outside',
        hovertemplate='<b>Nepal 2015</b><br>%{x}<br>Score: %{y:.2f}<extra></extra>'
    ))

    fig.add_trace(go.Bar(
        x=categories,
        y=myanmar_scores,
        name='2025 Myanmar',
        marker_color=COLORS['myanmar'],
        text=np.round(myanmar_scores, 2),
        textposition='outside',
        hovertemplate='<b>Myanmar 2025</b><br>%{x}<br>Score: %{y:.2f}<extra></extra>'
    ))

    fig.update_layout(
        title="Vulnerability Benchmark: INFORM Score Comparison",
        title_font_size=18,
        barmode='group',
        xaxis_title="INFORM Components",
        yaxis_title="Score (0-10 scale)",
        plot_bgcolor=COLORS['chart_bg'],
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color=COLORS['chart_text']),
        height=450,
        showlegend=True,
        legend=dict(x=0.02, y=0.98, bgcolor="rgba(0,0,0,0.5)",
                   bordercolor=COLORS['accent'], borderwidth=1)
    )

    return fig

def create_forgotten_crisis_index(nepal_data, myanmar_data):
    """Forgotten crisis index bar chart."""

    nepal_ratio = nepal_data['total_news_articles'] / nepal_data['deaths']
    myanmar_ratio = myanmar_data['total_news_articles'] / myanmar_data['deaths']

    events = ['2015 Nepal', '2025 Myanmar']
    coverage_ratios = [nepal_ratio, myanmar_ratio]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=events,
        y=coverage_ratios,
        name='Articles per Death',
        marker_color=[COLORS['nepal'], COLORS['myanmar']],
        text=np.round(coverage_ratios, 2),
        textposition='outside',
        hovertemplate='<b>%{x}</b><br>Articles per Death: %{y:.2f}<extra></extra>'
    ))

    fig.update_layout(
        title="Forgotten Crisis Index: Coverage vs Impact",
        title_font_size=18,
        yaxis_title="News Articles per Death",
        plot_bgcolor=COLORS['chart_bg'],
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color=COLORS['chart_text']),
        height=400,
        showlegend=False,
        annotations=[
            dict(
                x=0, y=max(coverage_ratios) * 1.15,
                text="Nepal: Higher coverage per impact",
                showarrow=False,
                font=dict(size=11, color=COLORS['nepal'])
            ),
            dict(
                x=1, y=max(coverage_ratios) * 1.15,
                text="Myanmar: Lower relative coverage",
                showarrow=False,
                font=dict(size=11, color=COLORS['myanmar'])
            )
        ]
    )

    return fig

def create_impact_comparison(nepal_data, myanmar_data):
    """Impact comparison deaths injured affected displaced."""

    metrics = ['Deaths', 'Injured', 'Affected', 'Displaced']
    nepal_values = [nepal_data['deaths'], nepal_data['injured'],
                   nepal_data['affected'], nepal_data['displaced']]
    myanmar_values = [myanmar_data['deaths'], myanmar_data['injured'],
                     myanmar_data['affected'], myanmar_data['displaced']]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=metrics,
        y=nepal_values,
        name='2015 Nepal',
        marker_color=COLORS['nepal'],
        text=[f"{v:,}" for v in nepal_values],
        textposition='outside',
        hovertemplate='<b>Nepal 2015</b><br>%{x}<br>Count: %{y:,}<extra></extra>'
    ))

    fig.add_trace(go.Bar(
        x=metrics,
        y=myanmar_values,
        name='2025 Myanmar',
        marker_color=COLORS['myanmar'],
        text=[f"{v:,}" for v in myanmar_values],
        textposition='outside',
        hovertemplate='<b>Myanmar 2025</b><br>%{x}<br>Count: %{y:,}<extra></extra>'
    ))

    fig.update_layout(
        title="Humanitarian Impact Comparison",
        title_font_size=18,
        barmode='group',
        yaxis_title="Number of People",
        plot_bgcolor=COLORS['chart_bg'],
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color=COLORS['chart_text']),
        height=450,
        showlegend=True,
        legend=dict(x=0.02, y=0.98, bgcolor="rgba(0,0,0,0.5)",
                   bordercolor=COLORS['accent'], borderwidth=1)
    )

    return fig

def create_entity_frequency(entity_data):
    """Entity frequency comparison top NGOs mentioned."""

    nepal_entities = entity_data['nepal']
    myanmar_entities = entity_data['myanmar']

    nepal_names = list(nepal_entities.keys())
    nepal_counts = list(nepal_entities.values())

    myanmar_names = list(myanmar_entities.keys())
    myanmar_counts = list(myanmar_entities.values())

    all_entities = list(set(nepal_names + myanmar_names))
    all_entities.sort()

    nepal_vals = [nepal_entities.get(e, 0) for e in all_entities]
    myanmar_vals = [myanmar_entities.get(e, 0) for e in all_entities]

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=all_entities,
        y=nepal_vals,
        name='2015 Nepal',
        marker_color=COLORS['nepal'],
        hovertemplate='<b>Nepal 2015</b><br>%{x}<br>Mentions: %{y}<extra></extra>'
    ))

    fig.add_trace(go.Bar(
        x=all_entities,
        y=myanmar_vals,
        name='2025 Myanmar',
        marker_color=COLORS['myanmar'],
        hovertemplate='<b>Myanmar 2025</b><br>%{x}<br>Mentions: %{y}<extra></extra>'
    ))

    fig.update_layout(
        title="Entity Frequency: Top NGOs Mentioned in Coverage",
        title_font_size=18,
        barmode='group',
        xaxis_title="Organizations",
        yaxis_title="Mention Count",
        plot_bgcolor=COLORS['chart_bg'],
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color=COLORS['chart_text']),
        height=450,
        showlegend=True,
        legend=dict(x=0.02, y=0.98, bgcolor="rgba(0,0,0,0.5)",
                   bordercolor=COLORS['accent'], borderwidth=1)
    )

    return fig

def create_response_timeline(nepal_data, myanmar_data, nepal_timeline, myanmar_timeline):
    """Response timeline days to media peak."""

    nepal_df = pd.DataFrame(nepal_timeline)
    myanmar_df = pd.DataFrame(myanmar_timeline)

    nepal_df['date'] = pd.to_datetime(nepal_df['date'])
    myanmar_df['date'] = pd.to_datetime(myanmar_df['date'])

    nepal_peak = nepal_df.loc[nepal_df['article_count'].idxmax()]
    myanmar_peak = myanmar_df.loc[myanmar_df['article_count'].idxmax()]

    nepal_start = pd.to_datetime(nepal_data['date_occurred'])
    myanmar_start = pd.to_datetime(myanmar_data['date_occurred'])

    nepal_days_to_peak = (nepal_peak['date'] - nepal_start).days
    myanmar_days_to_peak = (myanmar_peak['date'] - myanmar_start).days

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=['2015 Nepal', '2025 Myanmar'],
        y=[nepal_days_to_peak, myanmar_days_to_peak],
        marker_color=[COLORS['nepal'], COLORS['myanmar']],
        text=[f"{nepal_days_to_peak} days", f"{myanmar_days_to_peak} days"],
        textposition='outside',
        hovertemplate='<b>%{x}</b><br>Days to Peak: %{y}<extra></extra>'
    ))

    fig.update_layout(
        title="Response Timeline: Days to Media Peak Coverage",
        title_font_size=18,
        yaxis_title="Days Since Event",
        plot_bgcolor=COLORS['chart_bg'],
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color=COLORS['chart_text']),
        height=400,
        showlegend=False
    )

    return fig

def main():
    nepal_data, myanmar_data = load_event_data()
    nepal_timeline, myanmar_timeline = load_media_timeline()
    nepal_sent, myanmar_sent = load_sentiment_data()
    inform_data = load_inform_benchmark()
    entity_data = load_entity_frequency()

    st.markdown("""
    <div class="header-section">
        <h1 style="margin: 0; text-align: center;">Disaster Pulse Dashboard</h1>
        <h3 style="margin: 10px 0 0 0; text-align: center; color: #00d4ff;">Earthquake Evolution Analysis</h3>
        <p style="text-align: center; margin: 15px 0 0 0; font-size: 14px;">
        Comparing 2015 Nepal M7.8 (8962 deaths) vs 2025 Myanmar M7.7 (3587 deaths)
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.sidebar.markdown("### Dashboard Navigation")
    page = st.sidebar.radio(
        "Select Section:",
        ["Overview", "Dual Timeline", "Resilience Assessment",
         "Sentiment Analysis", "Crisis Index", "Response Metrics", "Entity Analysis"]
    )

    if page == "Overview":
        st.markdown("## Event Overview & Key Metrics")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown(f"""
            ### 2015 Nepal Earthquake
            - **Date:** April 25, 2015
            - **Magnitude:** {nepal_data['magnitude']} M
            - **Region:** {nepal_data['region']}
            - **Location:** Kathmandu Valley
            """)

        with col2:
            st.markdown(f"""
            ### 2025 Myanmar Earthquake
            - **Date:** March 28, 2025
            - **Magnitude:** {myanmar_data['magnitude']} M
            - **Region:** {myanmar_data['region']}
            - **Location:** Sagaing Region
            """)

        st.divider()
        st.markdown("### Key Metrics Comparison")

        metric_cols = st.columns(4)
        with metric_cols[0]:
            st.metric("Deaths (Nepal)", f"{nepal_data['deaths']:,}",
                     delta=f"-{nepal_data['deaths']-myanmar_data['deaths']:,} vs Myanmar")
        with metric_cols[1]:
            st.metric("Deaths (Myanmar)", f"{myanmar_data['deaths']:,}")
        with metric_cols[2]:
            st.metric("Affected (Nepal)", f"{nepal_data['affected']/1e6:.1f}M")
        with metric_cols[3]:
            st.metric("Affected (Myanmar)", f"{myanmar_data['affected']/1e6:.1f}M")

        metric_cols2 = st.columns(4)
        with metric_cols2[0]:
            st.metric("Magnitude (Nepal)", f"{nepal_data['magnitude']} M")
        with metric_cols2[1]:
            st.metric("Magnitude (Myanmar)", f"{myanmar_data['magnitude']} M")
        with metric_cols2[2]:
            st.metric("Economic Loss (Nepal)", f"${nepal_data['economic_loss_usd']/1e9:.1f}B")
        with metric_cols2[3]:
            st.metric("Economic Loss (Myanmar)", f"${myanmar_data['economic_loss_usd']/1e9:.1f}B")

        st.divider()
        st.markdown("### Humanitarian Impact Distribution")
        fig = create_impact_comparison(nepal_data, myanmar_data)
        st.plotly_chart(fig, use_container_width=True)

    elif page == "Dual Timeline":
        st.markdown("## Dual-Timeline: Media Coverage Evolution")

        st.info("Timelines aligned by days-since-event. Day 0 = occurrence date.")

        fig = create_dual_timeline(nepal_timeline, myanmar_timeline, nepal_data, myanmar_data)
        st.plotly_chart(fig, use_container_width=True)

        st.divider()

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Nepal 2015 Timeline")
            nepal_df = pd.DataFrame(nepal_timeline)
            nepal_df['date'] = pd.to_datetime(nepal_df['date'])
            nepal_peak = nepal_df.loc[nepal_df['article_count'].idxmax()]
            days_to_peak = (nepal_peak['date'] - pd.to_datetime(nepal_data['date_occurred'])).days
            st.markdown(f"""
            - Peak Coverage Day: {days_to_peak}
            - Peak Articles: {nepal_peak['article_count']}
            - Coverage Period: ~66 days
            - Pattern: Sharp spike then gradual decline
            """)

        with col2:
            st.markdown("### Myanmar 2025 Timeline")
            myanmar_df = pd.DataFrame(myanmar_timeline)
            myanmar_df['date'] = pd.to_datetime(myanmar_df['date'])
            myanmar_peak = myanmar_df.loc[myanmar_df['article_count'].idxmax()]
            days_to_peak = (myanmar_peak['date'] - pd.to_datetime(myanmar_data['date_occurred'])).days
            st.markdown(f"""
            - Peak Coverage Day: {days_to_peak}
            - Peak Articles: {myanmar_peak['article_count']}
            - Coverage Period: ~48 days
            - Pattern: Moderate spike and sustained decline
            """)

    elif page == "Resilience Assessment":
        st.markdown("## Vulnerability & Resilience Assessment")

        col1, col2 = st.columns([1.2, 1])

        with col1:
            st.markdown("### Resilience Radar")
            fig = create_resilience_radar(nepal_data, myanmar_data)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("### INFORM Index Components")
            st.markdown("""
            **Risk Score** Overall hazard risk

            **Vulnerability** Susceptibility to harm

            **Coping Capacity** Recovery ability

            **Hazard Exposure** Direct exposure
            """)

            fig = create_inform_benchmark(inform_data)
            st.plotly_chart(fig, use_container_width=True)

        st.divider()
        st.markdown("### Comparative Vulnerability")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Nepal 2015")
            st.markdown(f"""
            - INFORM Risk: {nepal_data['inform_risk_score']:.1f}/10
            - Vulnerability: {nepal_data['inform_vulnerability']:.1f}/10
            - Coping Capacity: {nepal_data['inform_coping_capacity']:.1f}/10
            - Hazard Exposure: {nepal_data['inform_hazard_exposure']:.1f}/10
            """)

        with col2:
            st.markdown("#### Myanmar 2025")
            st.markdown(f"""
            - INFORM Risk: {myanmar_data['inform_risk_score']:.1f}/10
            - Vulnerability: {myanmar_data['inform_vulnerability']:.1f}/10
            - Coping Capacity: {myanmar_data['inform_coping_capacity']:.1f}/10
            - Hazard Exposure: {myanmar_data['inform_hazard_exposure']:.1f}/10
            """)

    elif page == "Sentiment Analysis":
        st.markdown("## Sentiment Trajectory Comparison")

        st.info("Tracks daily compound sentiment scores from news coverage.")

        fig = create_sentiment_trajectory(nepal_sent, myanmar_sent, nepal_data, myanmar_data)
        st.plotly_chart(fig, use_container_width=True)

        st.divider()
        st.markdown("### Sentiment Insights")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Nepal 2015")
            nepal_avg = np.mean([s['compound_score'] for s in nepal_sent])
            st.metric("Average Sentiment Score", f"{nepal_avg:.3f}")
            st.markdown(f"Initial sentiment more negative, gradual recovery trend observed.")

        with col2:
            st.markdown("#### Myanmar 2025")
            myanmar_avg = np.mean([s['compound_score'] for s in myanmar_sent])
            st.metric("Average Sentiment Score", f"{myanmar_avg:.3f}")
            st.markdown(f"Consistent negative sentiment throughout covered period.")

    elif page == "Crisis Index":
        st.markdown("## Forgotten Crisis Index: Coverage vs Impact")

        st.info("Compares news coverage relative to humanitarian impact.")

        fig = create_forgotten_crisis_index(nepal_data, myanmar_data)
        st.plotly_chart(fig, use_container_width=True)

        st.divider()

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Coverage Metrics")
            nepal_coverage = nepal_data['total_news_articles']
            myanmar_coverage = myanmar_data['total_news_articles']

            st.metric("Nepal 2015 Articles", f"{nepal_coverage:,}")
            st.metric("Myanmar 2025 Articles", f"{myanmar_coverage:,}")

            cov_diff = ((nepal_coverage - myanmar_coverage) / myanmar_coverage) * 100
            st.metric("Coverage Difference", f"{cov_diff:+.1f}%")

        with col2:
            st.markdown("### Impact Metrics")
            nepal_deaths = nepal_data['deaths']
            myanmar_deaths = myanmar_data['deaths']

            st.metric("Nepal 2015 Deaths", f"{nepal_deaths:,}")
            st.metric("Myanmar 2025 Deaths", f"{myanmar_deaths:,}")

            death_diff = ((nepal_deaths - myanmar_deaths) / myanmar_deaths) * 100
            st.metric("Impact Difference", f"{death_diff:+.1f}%")

        st.divider()

        nepal_ratio = nepal_coverage / nepal_deaths if nepal_deaths > 0 else 0
        myanmar_ratio = myanmar_coverage / myanmar_deaths if myanmar_deaths > 0 else 0

        col1, col2 = st.columns(2)

        with col1:
            st.markdown(f"""
            **Nepal 2015**
            Articles per death: {nepal_ratio:.2f}
            Received {'more' if nepal_ratio > myanmar_ratio else 'less'} attention per death
            """)

        with col2:
            st.markdown(f"""
            **Myanmar 2025**
            Articles per death: {myanmar_ratio:.2f}
            Received {'less' if nepal_ratio > myanmar_ratio else 'more'} attention per death
            """)

    elif page == "Response Metrics":
        st.markdown("## Response Effectiveness & Timeline")

        col1, col2 = st.columns([1.2, 1])

        with col1:
            fig = create_response_timeline(nepal_data, myanmar_data, nepal_timeline, myanmar_timeline)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("### Response Timing Analysis")

            nepal_df = pd.DataFrame(nepal_timeline)
            myanmar_df = pd.DataFrame(myanmar_timeline)

            nepal_df['date'] = pd.to_datetime(nepal_df['date'])
            myanmar_df['date'] = pd.to_datetime(myanmar_df['date'])

            nepal_peak = nepal_df.loc[nepal_df['article_count'].idxmax()]
            myanmar_peak = myanmar_df.loc[myanmar_df['article_count'].idxmax()]

            nepal_start = pd.to_datetime(nepal_data['date_occurred'])
            myanmar_start = pd.to_datetime(myanmar_data['date_occurred'])

            nepal_days = (nepal_peak['date'] - nepal_start).days
            myanmar_days = (myanmar_peak['date'] - myanmar_start).days

            st.markdown(f"""
            **Nepal 2015**
            Days to peak: {nepal_days}
            Peak articles: {nepal_peak['article_count']}

            **Myanmar 2025**
            Days to peak: {myanmar_days}
            Peak articles: {myanmar_peak['article_count']}
            """)

    elif page == "Entity Analysis":
        st.markdown("## Entity Frequency: Top Organizations")

        st.info("Most mentioned NGOs and relief organizations in news coverage.")

        fig = create_entity_frequency(entity_data)
        st.plotly_chart(fig, use_container_width=True)

        st.divider()
        st.markdown("### Organization Engagement")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Nepal 2015 Top Organizations")
            nepal_sorted = sorted(entity_data['nepal'].items(), key=lambda x: x[1], reverse=True)
            for org, count in nepal_sorted:
                st.markdown(f"- **{org}**: {count} mentions")

        with col2:
            st.markdown("#### Myanmar 2025 Top Organizations")
            myanmar_sorted = sorted(entity_data['myanmar'].items(), key=lambda x: x[1], reverse=True)
            for org, count in myanmar_sorted:
                st.markdown(f"- **{org}**: {count} mentions")

    st.divider()
    st.markdown("""
    <div style="text-align: center; color: #999; padding: 20px;">
    <small>Disaster Pulse Dashboard | Aamer Jalan | Data: ReliefWeb, EM-DAT, INFORM Index</small>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()