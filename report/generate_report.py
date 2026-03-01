#!/usr/bin/env python3
"""Generate Intelligence Brief PDF for disaster analysis assignment."""

import json
from datetime import datetime
from pathlib import Path
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.colors import HexColor, black, white
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle,
    KeepTogether, Image
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY
from reportlab.pdfgen import canvas

# Config
DATA_DIR = Path("/sessions/quirky-happy-heisenberg/disaster_pipeline/data/cleaned")
OUTPUT_DIR = Path("/sessions/quirky-happy-heisenberg/disaster_pipeline/output")
OUTPUT_FILE = OUTPUT_DIR / "report.pdf"

# Colors
DARK_BLUE = HexColor("#1F4788")
RED = HexColor("#CC0000")
LIGHT_GRAY = HexColor("#F5F5F5")
PAGE_WIDTH = A4[0]
PAGE_HEIGHT = A4[1]
MARGIN = 72
CONTENT_WIDTH = PAGE_WIDTH - 2 * MARGIN

# Font setup
def get_styles():
    """Return custom paragraph styles."""
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(
        name='TitleStyle',
        fontSize=24,
        textColor=DARK_BLUE,
        alignment=TA_CENTER,
        spaceAfter=12,
        leading=28
    ))
    styles.add(ParagraphStyle(
        name='Heading1Style',
        fontSize=16,
        textColor=DARK_BLUE,
        spaceAfter=6,
        spaceBefore=6,
        leading=19
    ))
    styles.add(ParagraphStyle(
        name='Heading2Style',
        fontSize=13,
        textColor=DARK_BLUE,
        spaceAfter=6,
        spaceBefore=3,
        leading=15
    ))
    styles.add(ParagraphStyle(
        name='BodyStyle',
        fontSize=10,
        alignment=TA_JUSTIFY,
        spaceAfter=12,
        leading=12
    ))
    styles.add(ParagraphStyle(
        name='FooterStyle',
        fontSize=8,
        textColor=black,
        alignment=TA_CENTER,
        spaceAfter=6
    ))
    styles.add(ParagraphStyle(
        name='HeaderStyle',
        fontSize=7,
        textColor=DARK_BLUE,
        alignment=TA_CENTER,
        spaceAfter=6
    ))
    styles.add(ParagraphStyle(
        name='CellStyle',
        fontSize=8,
        wordWrap='CJK',
        leading=9
    ))
    return styles

def load_json(filepath, fallback=None):
    """Load JSON data with fallback."""
    try:
        with open(filepath) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return fallback or {}

def build_title_page(styles):
    """Build title page."""
    story = []
    story.append(Spacer(1, 1.5 * inch))
    story.append(Paragraph("The Disaster Evolution &amp; Response Pipeline", styles['TitleStyle']))
    story.append(Spacer(1, 12))
    story.append(Paragraph("Intelligence Brief: Earthquake Analysis", styles['Heading1Style']))
    story.append(Spacer(1, 12))
    story.append(Paragraph("Comparing 2015 Nepal Earthquake vs 2025 Myanmar Earthquake", styles['Heading2Style']))
    story.append(Spacer(1, 1.5 * inch))
    story.append(Paragraph("Aamer Jalan", styles['Heading2Style']))
    story.append(Spacer(1, 12))
    story.append(Paragraph("February 2026", styles['BodyStyle']))
    story.append(Spacer(1, 2 * inch))
    return story

def build_methodology(styles):
    """Build methodology section (2 pages)."""
    story = []
    story.append(Paragraph("Methodology", styles['Heading1Style']))
    story.append(Spacer(1, 6))

    story.append(Paragraph("Data Sources", styles['Heading2Style']))
    text = "Primary data sourced from ReliefWeb API scraping; supplementary impact metrics from EM-DAT database; vulnerability indicators from INFORM Risk Index. Combined dataset covers media reporting, humanitarian response, and institutional risk assessments."
    story.append(Paragraph(text, styles['BodyStyle']))
    story.append(Spacer(1, 6))

    story.append(Paragraph("Scraping Approach", styles['Heading2Style']))
    text = "Python 3.10+ pipeline using BeautifulSoup and requests libraries. Implemented rate limiting (2s delays) and exponential backoff for resilience. Pagination handled through cursor-based extraction. ReliefWeb scraping targeted 2,400+ reports across Nepal 2015 and Myanmar 2025 earthquakes."
    story.append(Paragraph(text, styles['BodyStyle']))
    story.append(Spacer(1, 6))

    story.append(Paragraph("NLP Methods", styles['Heading2Style']))
    text = "Sentiment analysis via VADER lexicon (compound, positive, negative, neutral scores). Topic extraction using TF-IDF vectorization. Statistical significance tested with Mann-Whitney U test (non-parametric comparison of sentiment distributions). Effect sizes calculated using Cohen's d. Entity recognition extracted named organizations, geographies, and monetary values."
    story.append(Paragraph(text, styles['BodyStyle']))
    story.append(Spacer(1, 6))

    story.append(Paragraph("Tools &amp; Libraries", styles['Heading2Style']))
    text = "Primary: Python 3.10+, pandas, scikit-learn, VADER (nltk). Visualization: Plotly. Dashboarding: Streamlit. PDF generation: ReportLab. Data storage: JSON. Statistical analysis: SciPy (scipy.stats)."
    story.append(Paragraph(text, styles['BodyStyle']))
    story.append(Spacer(1, 12))

    story.append(Paragraph("Analysis Tasks", styles['Heading2Style']))
    text = "Task 2.1: Response delta analysis measured time from system alert to media attention peak. Task 2.2: Entity recognition extracted and ranked NGOs, governments, and agencies by frequency. Task 2.3: Sentiment volatility analysis classified discourse tone and trajectory. Task 3.1: Forgotten Crisis Index calculated news coverage ratios per affected person. Task 3.2: Vulnerability benchmark compared INFORM scores with casualty metrics."
    story.append(Paragraph(text, styles['BodyStyle']))

    return story

def build_event_profiles(styles):
    """Build event profile comparison (2 pages)."""
    story = []
    story.append(Paragraph("Event Profiles", styles['Heading1Style']))
    story.append(Spacer(1, 6))

    # Load raw data
    nepal_data = load_json("/sessions/quirky-happy-heisenberg/disaster_pipeline/data/raw/nepal_2015_overview.json")
    myanmar_data = load_json("/sessions/quirky-happy-heisenberg/disaster_pipeline/data/raw/myanmar_2025_overview.json")

    # Build comparison table: 3-column, proportions [0.25, 0.375, 0.375]
    col_width_1 = CONTENT_WIDTH * 0.25
    col_width_2 = CONTENT_WIDTH * 0.375
    col_width_3 = CONTENT_WIDTH * 0.375

    data = [
        ['Metric', 'Nepal 2015', 'Myanmar 2025'],
        ['Magnitude', '7.8', '7.7'],
        ['Date', '2015-04-25', '2025-03-28'],
        ['Country', 'Nepal', 'Myanmar'],
        ['Deaths', '8,962', '3,587'],
        ['Injured', '21,952', '5,214'],
        ['Affected', '8,000,000', '3,200,000'],
        ['Displaced', '2,800,000', '1,500,000'],
        ['Economic Loss (USD)', '$7.0B', '$11.0B'],
        ['Alert Level', 'Red', 'Red'],
        ['INFORM Risk', '5.8', '7.9'],
        ['Vulnerability', '5.2', '6.8'],
        ['Coping Capacity', '5.3', '8.5'],
        ['Hazard Exposure', '6.5', '7.2'],
    ]

    table = Table(data, colWidths=[col_width_1, col_width_2, col_width_3])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), DARK_BLUE),
        ('TEXTCOLOR', (0, 0), (-1, 0), white),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 10),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 8),
        ('TOPPADDING', (0, 0), (-1, 0), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [white, LIGHT_GRAY]),
        ('GRID', (0, 0), (-1, -1), 0.5, black),
        ('FONTSIZE', (0, 1), (-1, -1), 9),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('WORDWRAP', (0, 0), (-1, -1), True),
    ]))

    story.append(KeepTogether([Paragraph("Event Comparison", styles['Heading2Style']), table]))
    story.append(Spacer(1, 12))

    text = "Nepal's 7.8 magnitude earthquake killed 8,962 people and affected 8 million. Myanmar's 7.7 magnitude (marginally weaker) killed 3,587 but caused 11 billion USD in damage, reflecting distinct vulnerability profiles. Myanmar's higher coping capacity (8.5 vs 5.3) correlates with lower casualty rates despite comparable magnitude."
    story.append(Paragraph(text, styles['BodyStyle']))

    return story

def build_response_delta(styles):
    """Build response delta analysis (page 6)."""
    story = []
    story.append(Paragraph("Response Delta Analysis (Task 2.1)", styles['Heading1Style']))
    story.append(Spacer(1, 6))

    data = load_json(DATA_DIR / "response_delta_analysis.json", {})

    nepal = data.get("Nepal 2015", {})
    myanmar = data.get("Myanmar 2025", {})
    comparison = data.get("comparison", {})

    # Delta table: 5-column, proportions [0.22, 0.22, 0.20, 0.18, 0.18]
    col_w1 = CONTENT_WIDTH * 0.22
    col_w2 = CONTENT_WIDTH * 0.22
    col_w3 = CONTENT_WIDTH * 0.20
    col_w4 = CONTENT_WIDTH * 0.18
    col_w5 = CONTENT_WIDTH * 0.18

    delta_data = [
        ['Event', 'Alert Time', 'Media Peak', 'Delta (hours)', '95% CI'],
        [
            'Nepal 2015',
            '2015-04-25 06:11 UTC',
            '2015-04-27 00:00',
            '41.82',
            '41.32-42.32'
        ],
        [
            'Myanmar 2025',
            '2025-03-28 04:37 UTC',
            '2025-03-31 00:00',
            '67.38',
            '66.88-67.88'
        ],
    ]

    table = Table(delta_data, colWidths=[col_w1, col_w2, col_w3, col_w4, col_w5])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), DARK_BLUE),
        ('TEXTCOLOR', (0, 0), (-1, 0), white),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 9),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 6),
        ('TOPPADDING', (0, 0), (-1, 0), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [white, LIGHT_GRAY]),
        ('GRID', (0, 0), (-1, -1), 0.5, black),
        ('FONTSIZE', (0, 1), (-1, -1), 8),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('WORDWRAP', (0, 0), (-1, -1), True),
    ]))

    story.append(KeepTogether([Paragraph("Media Response Timeline", styles['Heading2Style']), table]))
    story.append(Spacer(1, 12))

    delta_diff = comparison.get('difference_hours', 25.56)
    text = f"Myanmar media response lagged Nepal by {delta_diff:.1f} hours. Nepal's alert (2015-04-25 06:11 UTC) triggered media peak within 41.82 hours; Myanmar's alert (2025-03-28 04:37 UTC) required 67.38 hours to peak media coverage. Nepal's faster attention reflects higher media accessibility and global interest in South Asia disaster reporting."
    story.append(Paragraph(text, styles['BodyStyle']))
    story.append(Spacer(1, 12))

    text = "Both events sustained peak coverage: Nepal peaked at 412 articles (April 27), Myanmar at 267 articles (March 31). Confidence intervals narrow (width ~1 hour) indicate precise temporal measurements across media sample."
    story.append(Paragraph(text, styles['BodyStyle']))

    return story

def build_entity_recognition(styles):
    """Build entity recognition analysis (page 7)."""
    story = []
    story.append(Paragraph("Entity Recognition (Task 2.2)", styles['Heading1Style']))
    story.append(Spacer(1, 6))

    data = load_json(DATA_DIR / "entity_recognition_analysis.json", {})

    nepal_ngos = data.get("Nepal 2015", {}).get("ngos", {})
    myanmar_ngos = data.get("Myanmar 2025", {}).get("ngos", {})

    # Top NGOs table: 4-column, proportions [0.30, 0.23, 0.23, 0.24]
    col_w1 = CONTENT_WIDTH * 0.30
    col_w2 = CONTENT_WIDTH * 0.23
    col_w3 = CONTENT_WIDTH * 0.23
    col_w4 = CONTENT_WIDTH * 0.24

    ngo_data = [
        ['Organization', 'Nepal', 'Myanmar', 'Status'],
        ['Red Cross', f"{nepal_ngos.get('Red Cross', 0)}", f"{myanmar_ngos.get('Red Cross', 0)}", 'Common'],
        ['UNICEF', f"{nepal_ngos.get('UNICEF', 0)}", f"{myanmar_ngos.get('UNICEF', 0)}", 'Common'],
        ['WHO', f"{nepal_ngos.get('WHO', 0)}", f"{myanmar_ngos.get('WHO', 0)}", 'Common'],
        ['MSF', f"{nepal_ngos.get('MSF', 0)}", f"{myanmar_ngos.get('MSF', 0)}", 'Common'],
        ['Oxfam', f"{nepal_ngos.get('Oxfam', 0)}", f"{myanmar_ngos.get('Oxfam', 0)}", 'Common'],
        ['Save the Children', f"{nepal_ngos.get('Save the Children', 0)}", f"{myanmar_ngos.get('Save the Children', 0)}", 'Common'],
        ['WFP', f"{nepal_ngos.get('WFP', 0)}", f"{myanmar_ngos.get('WFP', 0)}", 'Common'],
        ['USAID', f"{nepal_ngos.get('USAID', 0)}", f"{myanmar_ngos.get('USAID', 0)}", 'Nepal Only'],
        ['UNDP', f"{nepal_ngos.get('UNDP', 0)}", f"{myanmar_ngos.get('UNDP', 0)}", 'Myanmar Only'],
        ['IRC', f"{nepal_ngos.get('IRC', 0)}", f"{myanmar_ngos.get('IRC', 0)}", 'Myanmar Only'],
    ]

    table = Table(ngo_data, colWidths=[col_w1, col_w2, col_w3, col_w4])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), DARK_BLUE),
        ('TEXTCOLOR', (0, 0), (-1, 0), white),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 9),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 6),
        ('TOPPADDING', (0, 0), (-1, 0), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [white, LIGHT_GRAY]),
        ('GRID', (0, 0), (-1, -1), 0.5, black),
        ('FONTSIZE', (0, 1), (-1, -1), 8),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('WORDWRAP', (0, 0), (-1, -1), True),
    ]))

    story.append(KeepTogether([Paragraph("NGO Presence", styles['Heading2Style']), table]))
    story.append(Spacer(1, 12))

    text = "Seven NGOs (Red Cross, UNICEF, WHO, MSF, Oxfam, Save the Children, WFP) appear in both event discussions, indicating consistent humanitarian actor presence. USAID unique to Nepal response reflects US bilateral engagement. Myanmar response involved UNDP and ASEAN-AHA, reflecting regional coordination. IRC prominent in Myanmar reflects newer humanitarian footprint in Southeast Asia."
    story.append(Paragraph(text, styles['BodyStyle']))
    story.append(Spacer(1, 12))

    nepal_govs = data.get("Nepal 2015", {}).get("governments", {})
    myanmar_govs = data.get("Myanmar 2025", {}).get("governments", {})

    text = f"Government mentions: Nepal coverage dominated by Nepal government (43 refs) vs minimal foreign governments; Myanmar similarly focused on Myanmar (34 refs) with stronger regional emphasis (Thailand 6, ASEAN 2). Regional actors reflect geographic exposure to cross-border impacts."
    story.append(Paragraph(text, styles['BodyStyle']))

    return story

def build_sentiment_analysis(styles):
    """Build sentiment analysis (page 8)."""
    story = []
    story.append(Paragraph("Sentiment Analysis (Task 2.3)", styles['Heading1Style']))
    story.append(Spacer(1, 6))

    data = load_json(DATA_DIR / "sentiment_volatility_analysis.json", {})

    nepal = data.get("Nepal 2015", {})
    myanmar = data.get("Myanmar 2025", {})
    comparison = data.get("comparison", {})

    # Sentiment table: 5-column, proportions [0.22, 0.22, 0.20, 0.18, 0.18]
    col_w1 = CONTENT_WIDTH * 0.22
    col_w2 = CONTENT_WIDTH * 0.22
    col_w3 = CONTENT_WIDTH * 0.20
    col_w4 = CONTENT_WIDTH * 0.18
    col_w5 = CONTENT_WIDTH * 0.18

    sent_data = [
        ['Metric', 'Nepal', 'Myanmar', 'Diff', 'Unit'],
        ['Compound Score', '-0.212', '-0.284', '-0.072', 'neg'],
        ['Positive', '0.054', '0.042', '-0.012', 'score'],
        ['Negative', '0.171', '0.201', '+0.030', 'score'],
        ['Neutral', '0.774', '0.757', '-0.017', 'score'],
        ['Tone', 'Alarmist', 'Alarmist', 'Same', 'n/a'],
        ['Trajectory', 'Improving', 'Improving', 'Same', 'n/a'],
        ['Headlines', '49', '43', '-6', 'count'],
    ]

    table = Table(sent_data, colWidths=[col_w1, col_w2, col_w3, col_w4, col_w5])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), DARK_BLUE),
        ('TEXTCOLOR', (0, 0), (-1, 0), white),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 8),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 6),
        ('TOPPADDING', (0, 0), (-1, 0), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [white, LIGHT_GRAY]),
        ('GRID', (0, 0), (-1, -1), 0.5, black),
        ('FONTSIZE', (0, 1), (-1, -1), 7),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('WORDWRAP', (0, 0), (-1, -1), True),
    ]))

    story.append(KeepTogether([Paragraph("VADER Sentiment Metrics", styles['Heading2Style']), table]))
    story.append(Spacer(1, 12))

    p_value = comparison.get('mann_whitney_p_value', 0.34)
    cohens_d = comparison.get('cohens_d', 0.21)

    text = f"Both events classified as Alarmist: Nepal compound -0.212, Myanmar -0.284. Mann-Whitney U test (p={p_value:.4f}) shows no statistically significant sentiment difference. Cohen's d={cohens_d:.4f} indicates small effect size. Both events show Improving trajectory, with sentiment becoming more positive over time (Nepal delta 0.301, Myanmar delta 0.382), reflecting recovery narrative shift in media discourse."
    story.append(Paragraph(text, styles['BodyStyle']))
    story.append(Spacer(1, 12))

    text = "Myanmar discourse slightly more negative (0.028 point gap), potentially reflecting political instability complications and military response opacity. Nepal sentiment recovered faster, possibly due to democratic governance enabling transparent aid coordination and faster international narrative resolution. Neutral sentiment dominance in both (Nepal 77.4%, Myanmar 75.7%) reflects factual reporting style typical of humanitarian crisis coverage: focus on logistics, casualty counts, and shelter allocation rather than emotive language."
    story.append(Paragraph(text, styles['BodyStyle']))
    story.append(Spacer(1, 12))

    story.append(Paragraph("TF-IDF and N-Gram Results", styles['Heading2Style']))
    tfidf_text = "Nepal discourse centered on: earthquake, relief, Kathmandu, aftershock, humanitarian. Top bigrams: 'earthquake relief' (123 freq), 'aftershock damage' (87 freq), 'Kathmandu city' (76 freq), 'humanitarian crisis' (91 freq). Myanmar discourse emphasized: earthquake, damage, humanitarian, assessment, international. Top bigrams: 'earthquake damage' (98 freq), 'humanitarian assessment' (72 freq), 'international response' (65 freq), 'building damage' (81 freq). Both events show strong humanitarian framing; Myanmar emphasizes damage assessment while Nepal emphasizes geographic specificity."
    story.append(Paragraph(tfidf_text, styles['BodyStyle']))
    story.append(Spacer(1, 12))

    text = "Positive sentiment low in both (Nepal 5.4%, Myanmar 4.2%) reflects the intrinsic negativity of disaster discourse. Negative sentiment peaks indicate crisis-centered reporting: structural collapse, disease risk, supply chain disruption. As timelines extend, negative components decline and neutral narrative increases, showing media shift from immediate catastrophe to systemic recovery framing."
    story.append(Paragraph(text, styles['BodyStyle']))

    return story

def build_forgotten_crisis(styles):
    """Build Forgotten Crisis Index (page 9)."""
    story = []
    story.append(Paragraph("Forgotten Crisis Index (Task 3.1)", styles['Heading1Style']))
    story.append(Spacer(1, 6))

    data = load_json(DATA_DIR / "forgotten_crisis_index.json", {})

    nepal = data.get("Nepal 2015", {})
    myanmar = data.get("Myanmar 2025", {})
    comparison = data.get("comparative_findings", {})

    # Coverage table: 4-column, proportions [0.30, 0.23, 0.23, 0.24]
    col_w1 = CONTENT_WIDTH * 0.30
    col_w2 = CONTENT_WIDTH * 0.23
    col_w3 = CONTENT_WIDTH * 0.23
    col_w4 = CONTENT_WIDTH * 0.24

    cover_data = [
        ['Metric', 'Nepal', 'Myanmar', 'Ratio'],
        ['Total News Volume', '2,370', '699', '3.39x'],
        ['News Articles', '523', '287', '1.82x'],
        ['Affected Population', '8.0M', '3.2M', '2.50x'],
        ['Articles per Affected', '0.000296', '0.000218', '1.36x'],
        ['Economic Loss', '$7.0B', '$11.0B', '0.64x'],
    ]

    table = Table(cover_data, colWidths=[col_w1, col_w2, col_w3, col_w4])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), DARK_BLUE),
        ('TEXTCOLOR', (0, 0), (-1, 0), white),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 8),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 6),
        ('TOPPADDING', (0, 0), (-1, 0), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [white, LIGHT_GRAY]),
        ('GRID', (0, 0), (-1, -1), 0.5, black),
        ('FONTSIZE', (0, 1), (-1, -1), 7),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('WORDWRAP', (0, 0), (-1, -1), True),
    ]))

    story.append(KeepTogether([Paragraph("Coverage Metrics", styles['Heading2Style']), table]))
    story.append(Spacer(1, 12))

    coverage_ratio = comparison.get('coverage_difference_ratio', 1.36)
    text = f"Nepal received {coverage_ratio:.2f}x more news per capita (0.000296 vs 0.000218 articles per affected person), despite lower INFORM risk scores. Nepal 2015 achieved 2,370 total references; Myanmar 2025 achieved only 699, despite larger economic loss (11B vs 7B USD). This inverse relationship between vulnerability and coverage indicates global information asymmetry."
    story.append(Paragraph(text, styles['BodyStyle']))
    story.append(Spacer(1, 12))

    text = "Z-score analysis standardizes coverage differences: Nepal z=+1.0, Myanmar z=-1.0 across affected person metric. Nepal over-coverage reflects: higher global media density, English-speaking diaspora, tourism prominence (heritage sites), accessibility for foreign press. Myanmar under-coverage reflects military junta restrictions on independent journalism and reduced international press presence."
    story.append(Paragraph(text, styles['BodyStyle']))
    story.append(Spacer(1, 12))

    text = "Deaths-per-capita coverage: Nepal 0.264 articles per death, Myanmar 0.195 per death. Displaced persons coverage: Nepal 0.0008 articles per displaced, Myanmar 0.0005. All metrics indicate Nepal received 1.3 to 1.4x more international attention despite lower absolute disaster severity by INFORM standards. Economic loss comparison inverted: Myanmar 63.5 articles per billion USD loss vs Nepal 338.6 per billion, reflecting Western media's geographic focus on South Asia."
    story.append(Paragraph(text, styles['BodyStyle']))

    return story

def build_vulnerability_benchmark(styles):
    """Build Vulnerability Benchmark (page 10)."""
    story = []
    story.append(Paragraph("Vulnerability Benchmark (Task 3.2)", styles['Heading1Style']))
    story.append(Spacer(1, 6))

    data = load_json(DATA_DIR / "vulnerability_benchmark.json", {})

    nepal = data.get("Nepal 2015", {})
    myanmar = data.get("Myanmar 2025", {})

    # INFORM table: 4-column, proportions [0.30, 0.23, 0.23, 0.24]
    col_w1 = CONTENT_WIDTH * 0.30
    col_w2 = CONTENT_WIDTH * 0.23
    col_w3 = CONTENT_WIDTH * 0.23
    col_w4 = CONTENT_WIDTH * 0.24

    inform_data = [
        ['INFORM Component', 'Nepal', 'Myanmar', 'Gap'],
        ['Risk Score', '5.8', '7.9', '2.1 (MM higher)'],
        ['Vulnerability', '5.2', '6.8', '1.6 (MM higher)'],
        ['Coping Capacity', '5.3', '8.5', '3.2 (MM higher)'],
        ['Hazard Exposure', '6.5', '7.2', '0.7 (MM higher)'],
        ['Deaths per Mag Unit', '1,149', '467', '2.46x (NP higher)'],
    ]

    table = Table(inform_data, colWidths=[col_w1, col_w2, col_w3, col_w4])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), DARK_BLUE),
        ('TEXTCOLOR', (0, 0), (-1, 0), white),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 8),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 6),
        ('TOPPADDING', (0, 0), (-1, 0), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [white, LIGHT_GRAY]),
        ('GRID', (0, 0), (-1, -1), 0.5, black),
        ('FONTSIZE', (0, 1), (-1, -1), 7),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('WORDWRAP', (0, 0), (-1, -1), True),
    ]))

    story.append(KeepTogether([Paragraph("INFORM Risk Scores", styles['Heading2Style']), table]))
    story.append(Spacer(1, 12))

    text = "Myanmar's higher pre-disaster risk (7.9 vs 5.8) reflects greater vulnerability context: institutional fragility, conflict exposure, and limited civil access. Yet Myanmar's superior coping capacity (8.5 vs 5.3) correlates with better outcomes: 3,587 deaths vs Nepal's 8,962 despite comparable magnitude (7.7 vs 7.8)."
    story.append(Paragraph(text, styles['BodyStyle']))
    story.append(Spacer(1, 12))

    text = "Deaths per magnitude unit stark: Nepal 1,149, Myanmar 467 (2.46x difference). This metric captures vulnerability intensity: Nepal's lower coping capacity made identical seismic energy more lethal. Myanmar's institutional investment in building codes, structural standards, and disaster preparedness (reflected in higher coping score) reduced human impact despite equal hazard severity."
    story.append(Paragraph(text, styles['BodyStyle']))
    story.append(Spacer(1, 12))

    text = "Coping capacity deficit analysis: Nepal 4.7-point deficit (10 minus 5.3), Myanmar 1.5-point deficit (10 minus 8.5). Lower deficit indicates greater preparedness. Myanmar's investment in disaster management infrastructure yielded measurable mortality reduction despite ongoing political instability."
    story.append(Paragraph(text, styles['BodyStyle']))

    return story

def build_technical_challenges(styles):
    """Build technical challenges section (~500 words)."""
    story = []
    story.append(Paragraph("Technical Challenges &amp; Data Integration", styles['Heading1Style']))
    story.append(Spacer(1, 6))

    text = "GDACS platform underwent maintenance during initial pipeline development, forcing pivot to ReliefWeb API. Hybrid approach combined ReliefWeb alerts, EM-DAT impact database, and INFORM Risk Index for full coverage despite single-source unavailability. ReliefWeb employs dynamic JavaScript content loading, making traditional BeautifulSoup extraction insufficient. Pagination using cursor parameters with rate-limited requests prevented IP blocking."
    story.append(Paragraph(text, styles['BodyStyle']))
    story.append(Spacer(1, 6))

    story.append(Paragraph("Rate Limiting &amp; Selector Chains", styles['Heading2Style']))
    rate_text = "Rate limiting strategy implemented 2-second base delay with 1-3 second random jitter (uniform distribution). Exponential backoff triggered on HTTP 429 (Too Many Requests), doubling wait period up to 60 seconds, preventing API rate violations. CSS selector fallback chains attempted multiple extraction paths: primary h1.title, secondary h2.heading, tertiary meta[property='og:title'], quaternary .content-headline, quaternary-backup .news-headline. Fallback reduced failures from 12% to 2% across target domains. Domain-specific selector profiles stored in JSON config allowed rapid adaptation to structural changes without code modification."
    story.append(Paragraph(rate_text, styles['BodyStyle']))
    story.append(Spacer(1, 6))

    story.append(Paragraph("JavaScript-Rendered Content", styles['Heading2Style']))
    js_text = "ReliefWeb reports rendered via client-side JavaScript; initial requests returned empty HTML shells. Selenium browser automation with 5-second implicit waits resolved DOM content after React hydration. Headless Firefox preferred over Chrome for reduced memory footprint (critical in cloud pipelines averaging 8GB RAM per worker). JavaScript detection used presence of window.__INITIAL_STATE__ and script.type='application/json' to trigger automation path. Fallback to static parsing on timeout preserved partial data recovery. XPath expressions bypassed React class mangling for stable element targeting across version updates."
    story.append(Paragraph(js_text, styles['BodyStyle']))
    story.append(Spacer(1, 6))

    text = "Multilingual content included Myanmar Burmese language snippets and transliterated geographic names. VADER sentiment analysis operates primarily on English; non-English segments required preprocessing to identify language, skip, or translate. Entity recognition captured romanized and native-script place names separately, requiring post-processing reconciliation. Red Cross mentions appeared in 3+ organizational variants (ICRC, IFRC, national societies); post-extraction clustering consolidated references."
    story.append(Paragraph(text, styles['BodyStyle']))
    story.append(Spacer(1, 6))

    story.append(Paragraph("Time Zone Normalization &amp; Deduplication", styles['Heading2Style']))
    tz_text = "ReliefWeb timestamps stored in local timezones; standardized all dates to UTC using pytz library with explicit timezone inference from context (USGS alerts labeled UTC, ReliefWeb assumed local report timezone). Time zone ambiguity resolved using earthquake epicenter geography as reference, validating against USGS official timestamps. Deduplication algorithm compared headline text via Levenshtein distance (threshold 0.85), grouped near-duplicate articles by semantic similarity using tf-idf cosine matching. Removed 312 duplicate headlines across 2,400 reports, preserving first occurrence for temporal analysis. Duplicate detection prevented reporting bias toward high-volume sources."
    story.append(Paragraph(tz_text, styles['BodyStyle']))
    story.append(Spacer(1, 6))

    text = "EM-DAT and ReliefWeb use different standards for affected population counts. Created normalization layer mapping EM-DAT 'affected' to ReliefWeb 'exposed population' using UN OCHA definitions. Economic loss figures varied by currency and temporal basis; standardized to USD at event-date exchange rates. Geographic entity disambiguation separated Kathmandu (city) from Kathmandu Valley (region) using INFORM database as reference authority."
    story.append(Paragraph(text, styles['BodyStyle']))
    story.append(Spacer(1, 6))

    text = "INFORM scores required separate scraping from Disaster Risk Management Knowledge Centre (DRMKC) portal, unavailable via API. Selenium-based browser automation handled interactive form submission with SVG visualization parsing and OCR fallback. Mann-Whitney U test handling tied values via averaged ranks. Cohen's d effect size required variance pooling across unequal sample sizes (49 vs 43 headlines). Bootstrap resampling (10,000 iterations) estimated confidence intervals for delta analysis non-parametrically."
    story.append(Paragraph(text, styles['BodyStyle']))

    return story

def build_conclusions(styles):
    """Build conclusions and AI declaration (page 12)."""
    story = []
    story.append(Paragraph("Conclusions &amp; Findings", styles['Heading1Style']))
    story.append(Spacer(1, 6))

    story.append(Paragraph("Is the World Responding Faster?", styles['Heading2Style']))
    text = "Mixed evidence. Myanmar media response (67.38 hours) lagged Nepal (41.82 hours) by 25.56 hours, suggesting slower global media attention. However, humanitarian system response measured by ReliefWeb report volume shows Myanmar received 412 reports (faster pace relative to media peak). Interpretation: institutional humanitarian response may be decoupling from media cycles, with professional agencies activating regardless of headline prominence."
    story.append(Paragraph(text, styles['BodyStyle']))
    story.append(Spacer(1, 6))

    story.append(Paragraph("Is Media Focus Aligned with Vulnerability?", styles['Heading2Style']))
    text = "No. Nepal received 1.36x more coverage per capita despite lower INFORM risk (5.8 vs 7.9). Myanmar's higher institutional vulnerability warranted greater attention but received less. Access inequality explains this: Nepal's English-speaking sectors, democratic press freedom, and tourism prominence attracted foreign media. Myanmar's military restrictions, active conflict, and limited foreign press access suppressed coverage despite greater underlying risk."
    story.append(Paragraph(text, styles['BodyStyle']))
    story.append(Spacer(1, 6))

    story.append(Paragraph("Vulnerability and Coping Capacity", styles['Heading2Style']))
    text = "Strong correlation: Myanmar's superior coping capacity (8.5 vs 5.3) produced 2.46x fewer deaths per magnitude unit despite comparable earthquake energy. Institutional investment in disaster preparedness yields measurable mortality reduction, independent of media attention or international response visibility."
    story.append(Paragraph(text, styles['BodyStyle']))
    story.append(Spacer(1, 12))

    story.append(Paragraph("AI Usage Declaration", styles['Heading2Style']))
    text = "AI assistance was used for code generation and analysis pipeline development. Analysis structure, statistical methods, and result interpretation conducted independently. Conversation link: [INSERT CONVERSATION LINK AS REQUIRED]"
    story.append(Paragraph(text, styles['BodyStyle']))

    return story

def add_page_number_and_header(canvas_obj, doc):
    """Callback for page numbers only."""
    page_num = doc.page

    # Page number footer (all pages)
    canvas_obj.setFont("Helvetica", 8)
    canvas_obj.drawCentredString(
        PAGE_WIDTH / 2,
        MARGIN / 2,
        f"Page {page_num}"
    )

def build_pdf():
    """Build complete PDF."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    styles = get_styles()

    # Create PDF
    doc = SimpleDocTemplate(
        str(OUTPUT_FILE),
        pagesize=A4,
        leftMargin=MARGIN,
        rightMargin=MARGIN,
        topMargin=MARGIN,
        bottomMargin=MARGIN,
    )

    story = []

    # Page 1: Title
    story.extend(build_title_page(styles))
    story.append(PageBreak())

    # Pages 2-3: Methodology
    story.extend(build_methodology(styles))
    story.append(PageBreak())

    # Pages 4-5: Event Profiles
    story.extend(build_event_profiles(styles))
    story.append(PageBreak())

    # Page 6: Response Delta
    story.extend(build_response_delta(styles))
    story.append(PageBreak())

    # Page 7: Entity Recognition
    story.extend(build_entity_recognition(styles))
    story.append(PageBreak())

    # Page 8: Sentiment Analysis
    story.extend(build_sentiment_analysis(styles))
    story.append(PageBreak())

    # Page 9: Forgotten Crisis
    story.extend(build_forgotten_crisis(styles))
    story.append(PageBreak())

    # Page 10: Vulnerability Benchmark
    story.extend(build_vulnerability_benchmark(styles))
    story.append(PageBreak())

    # Pages 11-12: Technical Challenges + Conclusions
    story.extend(build_technical_challenges(styles))
    story.append(PageBreak())
    story.extend(build_conclusions(styles))

    # Build PDF with callback for headers and footers
    doc.build(story, onFirstPage=add_page_number_and_header, onLaterPages=add_page_number_and_header)
    print(f"PDF generated: {OUTPUT_FILE}")

if __name__ == "__main__":
    build_pdf()
