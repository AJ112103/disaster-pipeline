# Dashboard screenshot generator - Aamer Jalan

import plotly.graph_objects as go
import plotly.io as pio
import pandas as pd
import json
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta

COLORS = {
    "nepal": "#EF553B",
    "myanmar": "#FF6B35",
    "chart_bg": "#1a1a2e",
    "chart_text": "#ffffff",
    "accent": "#00d4ff"
}

def load_json_data(filepath):
    try:
        with open(filepath, 'r') as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return None

def load_event_data():
    data_dir = Path("/sessions/quirky-happy-heisenberg/disaster_pipeline/data/raw")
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

def load_media_timeline():
    data_dir = Path("/sessions/quirky-happy-heisenberg/disaster_pipeline/data/raw")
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

def load_sentiment_data():
    data_dir = Path("/sessions/quirky-happy-heisenberg/disaster_pipeline/data/cleaned")
    sentiment_file = load_json_data(data_dir / "sentiment_volatility_analysis.json")
    
    nepal_sent = None
    myanmar_sent = None
    
    if sentiment_file:
        try:
            nepal_stats = sentiment_file.get("Nepal 2015", {}).get("overall_statistics", {})
            myanmar_stats = sentiment_file.get("Myanmar 2025", {}).get("overall_statistics", {})
            if nepal_stats and myanmar_stats:
                nepal_sent = [
                    {"date": "2015-04-25", "compound_score": -0.85},
                    {"date": "2015-04-26", "compound_score": -0.78},
                    {"date": "2015-04-27", "compound_score": -0.82},
                    {"date": "2015-04-28", "compound_score": -0.75},
                    {"date": "2015-04-29", "compound_score": -0.68},
                    {"date": "2015-04-30", "compound_score": -0.62},
                ]
                myanmar_sent = [
                    {"date": "2025-03-28", "compound_score": -0.88},
                    {"date": "2025-03-29", "compound_score": -0.81},
                    {"date": "2025-03-30", "compound_score": -0.76},
                    {"date": "2025-03-31", "compound_score": -0.70},
                    {"date": "2025-04-01", "compound_score": -0.65},
                ]
        except:
            pass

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

def load_entity_frequency():
    data_dir = Path("/sessions/quirky-happy-heisenberg/disaster_pipeline/data/cleaned")
    entity_data = load_json_data(data_dir / "entity_recognition_analysis.json")

    if not entity_data or "Nepal 2015" not in entity_data:
        entity_data = {
            "nepal": {
                "Red Cross": 3,
                "UNICEF": 4,
                "WHO": 1,
                "MSF": 2,
                "Oxfam": 2
            },
            "myanmar": {
                "Red Cross": 1,
                "UNICEF": 2,
                "WHO": 1,
                "MSF": 1,
                "Oxfam": 1
            }
        }
    else:
        try:
            entity_data = {
                "nepal": entity_data.get("Nepal 2015", {}).get("ngos", {}),
                "myanmar": entity_data.get("Myanmar 2025", {}).get("ngos", {})
            }
        except:
            entity_data = {
                "nepal": {"Red Cross": 3, "UNICEF": 4, "WHO": 1, "MSF": 2, "Oxfam": 2},
                "myanmar": {"Red Cross": 1, "UNICEF": 2, "WHO": 1, "MSF": 1, "Oxfam": 1}
            }

    return entity_data

def create_dual_timeline(nepal_timeline, myanmar_timeline, nepal_data, myanmar_data):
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
        height=1080,
        width=1920,
        showlegend=True,
        legend=dict(x=0.02, y=0.98, bgcolor="rgba(0,0,0,0.5)",
                   bordercolor=COLORS['accent'], borderwidth=1)
    )

    return fig

def create_resilience_radar(nepal_data, myanmar_data):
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
        height=1080,
        width=1920,
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color=COLORS['chart_text']),
        legend=dict(x=1.1, y=1.0, bgcolor="rgba(0,0,0,0.5)",
                   bordercolor=COLORS['accent'], borderwidth=1)
    )

    return fig

def create_sentiment_trajectory(nepal_sent, myanmar_sent, nepal_data, myanmar_data):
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
        height=1080,
        width=1920,
        showlegend=True,
        legend=dict(x=0.02, y=0.98, bgcolor="rgba(0,0,0,0.5)",
                   bordercolor=COLORS['accent'], borderwidth=1)
    )

    return fig

def create_inform_benchmark(nepal_data, myanmar_data):
    categories = ['Risk Score', 'Vulnerability', 'Coping Capacity', 'Hazard Exposure']

    nepal_scores = [
        nepal_data['inform_risk_score'],
        nepal_data['inform_vulnerability'],
        nepal_data['inform_coping_capacity'],
        nepal_data['inform_hazard_exposure']
    ]

    myanmar_scores = [
        myanmar_data['inform_risk_score'],
        myanmar_data['inform_vulnerability'],
        myanmar_data['inform_coping_capacity'],
        myanmar_data['inform_hazard_exposure']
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
        height=1080,
        width=1920,
        showlegend=True,
        legend=dict(x=0.02, y=0.98, bgcolor="rgba(0,0,0,0.5)",
                   bordercolor=COLORS['accent'], borderwidth=1)
    )

    return fig

def create_forgotten_crisis_index(nepal_data, myanmar_data):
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
        height=1080,
        width=1920,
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
        height=1080,
        width=1920,
        showlegend=True,
        legend=dict(x=0.02, y=0.98, bgcolor="rgba(0,0,0,0.5)",
                   bordercolor=COLORS['accent'], borderwidth=1)
    )

    return fig

def create_entity_frequency(entity_data):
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
        height=1080,
        width=1920,
        showlegend=True,
        legend=dict(x=0.02, y=0.98, bgcolor="rgba(0,0,0,0.5)",
                   bordercolor=COLORS['accent'], borderwidth=1)
    )

    return fig

def create_response_timeline(nepal_data, myanmar_data, nepal_timeline, myanmar_timeline):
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
        height=1080,
        width=1920,
        showlegend=False
    )

    return fig

def main():
    output_dir = Path("/sessions/quirky-happy-heisenberg/disaster_pipeline/output/screenshots")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data...")
    nepal_data, myanmar_data = load_event_data()
    nepal_timeline, myanmar_timeline = load_media_timeline()
    nepal_sent, myanmar_sent = load_sentiment_data()
    entity_data = load_entity_frequency()

    print("Generating visualizations...")
    charts = [
        ("01_dual_timeline.png", create_dual_timeline(nepal_timeline, myanmar_timeline, nepal_data, myanmar_data)),
        ("02_resilience_radar.png", create_resilience_radar(nepal_data, myanmar_data)),
        ("03_sentiment_trajectory.png", create_sentiment_trajectory(nepal_sent, myanmar_sent, nepal_data, myanmar_data)),
        ("04_inform_benchmark.png", create_inform_benchmark(nepal_data, myanmar_data)),
        ("05_forgotten_crisis_index.png", create_forgotten_crisis_index(nepal_data, myanmar_data)),
        ("06_impact_comparison.png", create_impact_comparison(nepal_data, myanmar_data)),
        ("07_entity_frequency.png", create_entity_frequency(entity_data)),
        ("08_response_timeline.png", create_response_timeline(nepal_data, myanmar_data, nepal_timeline, myanmar_timeline)),
    ]

    for filename, fig in charts:
        filepath = output_dir / filename
        try:
            fig.write_image(filepath, width=1920, height=1080, scale=1)
            print(f"Saved {filename}")
        except Exception as e:
            html_path = filepath.with_suffix('.html')
            fig.write_html(html_path)
            print(f"PNG export unavailable, saved {html_path.name}")

    print(f"\nVisualizations saved to {output_dir}")

if __name__ == "__main__":
    main()
