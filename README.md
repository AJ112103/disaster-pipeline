# Disaster Pulse: 2015 Nepal vs 2025 Myanmar Earthquake Analysis

Comparative analysis pipeline examining media coverage, sentiment, and humanitarian impact across two major earthquakes.

## Setup

```bash
git clone https://github.com/AJ112103/disaster-pipeline.git
cd disaster-pipeline
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the Dashboard

```bash
streamlit run dashboard/app.py
```

Opens at `http://localhost:8501`.

## Project Structure

```
data/           Raw and cleaned datasets (ReliefWeb, EM-DAT, INFORM)
analysis/       NLP pipeline and insight generation
dashboard/      Streamlit interactive dashboard
report/         PDF report generator
scraper/        Data collection scripts
output/         Generated reports and screenshots
```
