# Job Search Agent

Automates job discovery using:
- SerpAPI (Google Jobs)
- Adzuna
- JSearch (RapidAPI)
- LinkedIn RapidAPI

## Features
- 24-hour job filtering
- Remote + US job search
- Deduplication
- Streamlit dashboard
- Email notifications

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

Create .env:

SERPAPI_API_KEY=
ADZUNA_APP_ID=
ADZUNA_APP_KEY=
JSEARCH_API_KEY=
LINKEDIN_RAPIDAPI_KEY=
EMAIL_SENDER=
EMAIL_PASSWORD=
EMAIL_RECIPIENT=

run

python job_search_agent_updated.py
streamlit run dashboard.py

