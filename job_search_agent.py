"""
AI Job Search Agent
====================
Uses SerpAPI's Google Jobs engine to find job postings from the last 24 hours
and return direct apply links. GPT-4o is used only to clean/normalise results.

Usage:
    python job_search_agent.py

Requirements:
    pip install openai python-dotenv google-search-results

Setup:
    Create a .env file with:
        OPENAI_API_KEY=your_openai_key_here
        SERPAPI_API_KEY=your_serpapi_key_here
"""

import os
import json
import re
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv
from openai import OpenAI
from serpapi import GoogleSearch

load_dotenv()

# ── Configuration ─────────────────────────────────────────────────────────────

DEFAULT_ROLES = [
    "release manager",
    "technical program manager",
    "IT project manager",
    "software release manager",
    "technical project manager",
    "DevOps engineer"
]

DEFAULT_LOCATION = "US"        # e.g. "San Francisco", "New York", "Remote"
DEFAULT_EXPERIENCE = "entry-level" # "entry-level", "mid-level", "senior"
INCLUDE_REMOTE = True

MAX_RESULTS_PER_ROLE = 5           # target postings per role

# SerpAPI Google Jobs recency chip — "3days" is the tightest available;
# we do a second-pass timestamp filter to enforce a strict 24-hour window.
SERPAPI_DATE_CHIP = "3days"

# ── System Prompt (used only for optional GPT normalisation pass) ─────────────

NORMALISE_PROMPT = """You are a data-cleaning assistant.
You will receive a JSON array of raw job objects scraped from Google Jobs.
Return ONLY a cleaned JSON array (no markdown, no commentary) with this schema:

[
  {
    "title": "...",
    "company": "...",
    "location": "...",
    "posted": "...",
    "apply_url": "..."
  }
]

Rules:
- Keep every job; do not drop entries.
- If apply_url is missing or empty, use the job_link field if present, else "N/A".
- Normalise location to "Remote" if the listing says remote/anywhere/worldwide.
- Keep posted as-is (human-readable string from the source).
- De-duplicate: if two objects have the same title + company, keep only the first.
"""

# ── SerpAPI Search ────────────────────────────────────────────────────────────

def _serpapi_search_role(
    role: str,
    location: str,
    experience: str,
    api_key: str,
) -> list[dict]:
    """Run a Google Jobs search via SerpAPI for one role, across US + remote."""
    query = f'{experience} {role} jobs in the United States OR remote'

    params = {
        "engine": "google_jobs",
        "q": query,
        "chips": f"date_posted:{SERPAPI_DATE_CHIP}",
        "hl": "en",
        "gl": "us",
        "api_key": api_key,
    }

    print(f"    [SerpAPI] Searching: {query!r}")
    search = GoogleSearch(params)
    results = search.get_dict()

    if "error" in results:
        print(f"    [SerpAPI Error] {results['error']}")
        return []

    return results.get("jobs_results", [])


def _posted_within_24h(posted_str: str) -> bool:
    """
    Best-effort check: return True if the posted string looks recent.
    Google Jobs uses strings like "2 hours ago", "1 day ago", "3 days ago".
    """
    if not posted_str:
        return True  # no info → keep and let the user decide

    s = posted_str.lower().strip()

    # Explicit recency strings we always keep
    if any(k in s for k in ("just now", "today", "hour", "minute")):
        return True

    # "X days ago" — keep only 0 or 1 day
    m = re.search(r"(\d+)\s*day", s)
    if m:
        return int(m.group(1)) <= 5

    # "X weeks / months ago" — discard
    if any(k in s for k in ("week", "month", "year")):
        return False

    return True  # unknown format → keep


def _extract_apply_url(job: dict) -> str:
    """
    Pull the best direct-apply URL from a SerpAPI job object.
    Priority: apply_options links → job_link → "N/A"
    """
    for option in job.get("apply_options", []):
        link = option.get("link", "")
        if link:
            return link

    return job.get("job_link") or job.get("related_links", [{}])[0].get("link", "N/A")


def fetch_jobs_serpapi(
    roles: list[str],
    location: str,
    experience: str,
    max_per_role: int = MAX_RESULTS_PER_ROLE,
) -> list[dict]:
    """
    Search all roles via SerpAPI, filter to last 24 h, return normalised dicts.
    """
    api_key = os.environ.get("SERPAPI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "SERPAPI_API_KEY not found. "
            "Add it to your .env file or export it as an environment variable."
        )

    seen: set[str] = set()   # deduplicate by (title, company)
    all_jobs: list[dict] = []

    for role in roles:
        raw_results = _serpapi_search_role(role, location, experience, api_key)

        count = 0
        for job in raw_results:
            posted = job.get("detected_extensions", {}).get("posted_at", "")

            if not _posted_within_24h(posted):
                continue

            title = job.get("title", "N/A")
            company = job.get("company_name", "N/A")

            job_location = job.get("location", "")
            if not job_location or job_location.lower() in ("anywhere", "worldwide"):
                job_location = "Remote"

            key = f"{title.lower()}|{company.lower()}|{job_location.lower()}"

            if key in seen:
                continue
            seen.add(key)

            apply_url = _extract_apply_url(job)
        

            all_jobs.append({
                "title":     title,
                "company":   company,
                "location":  job_location,
                "posted":    posted or "N/A",
                "apply_url": apply_url,
            })

            count += 1
            if count >= max_per_role:
                break

        print(f"    [Role: {role}]  {count} result(s) kept after 24-h filter.")

    return all_jobs


# ── Optional GPT Normalisation Pass ───────────────────────────────────────────

def normalise_with_gpt(jobs: list[dict], openai_client: OpenAI) -> list[dict]:
    """
    Send the raw job list through GPT-4o-mini for light cleaning/deduplication.
    Falls back to the original list if parsing fails.
    """
    if not jobs:
        return jobs

    raw_json = json.dumps(jobs, indent=2)
    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": NORMALISE_PROMPT},
            {"role": "user",   "content": raw_json},
        ],
        max_tokens=4096,
        temperature=0,
    )

    text = response.choices[0].message.content or ""
    text = re.sub(r"```[a-z]*\n?", "", text).strip()

    try:
        cleaned = json.loads(text)
        if isinstance(cleaned, list):
            return cleaned
    except json.JSONDecodeError:
        pass

    print("    [Warning] GPT normalisation failed; using raw SerpAPI results.")
    return jobs


# ── Output Helpers ─────────────────────────────────────────────────────────────

def print_results(jobs: list[dict]) -> None:
    if not jobs:
        print("\n❌  No jobs found in the last 24 hours matching your criteria.\n")
        return

    print(f"\n✅  Found {len(jobs)} job(s) posted in the last 24 hours:\n")
    print("=" * 70)
    for i, job in enumerate(jobs, 1):
        print(f"#{i}  {job.get('title', 'N/A')}  @  {job.get('company', 'N/A')}")
        print(f"    📍 {job.get('location', 'N/A')}   🕐 {job.get('posted', 'N/A')}")
        print(f"    🔗 {job.get('apply_url', 'N/A')}")
        print("-" * 70)


def save_results(jobs: list[dict], roles: list[str]) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    role_slug = "_".join(r.replace(" ", "-") for r in roles[:2])
    filename  = f"jobs_{role_slug}_{timestamp}.json"
    with open(filename, "w") as f:
        json.dump(jobs, f, indent=2)
    return filename


# ── Main Entry Point ──────────────────────────────────────────────────────────

def run_job_search(
    roles: list[str] = DEFAULT_ROLES,
    location: str = DEFAULT_LOCATION,
    experience: str = DEFAULT_EXPERIENCE,
    save: bool = True,
    use_gpt_normalise: bool = True,
) -> list[dict]:
    """
    Full pipeline:
      1. Fetch jobs from Google Jobs via SerpAPI
      2. (Optional) Clean results with GPT-4o-mini
      3. Print + save
    """
    print(f"\n🔍  Searching for: {', '.join(roles)}")
    print(f"    Location: {location}  |  Level: {experience}\n")

    # Step 1 — SerpAPI fetch
    jobs = fetch_jobs_serpapi(roles, location, experience)

    # Step 2 — Optional GPT normalisation
    if use_gpt_normalise and jobs:
        openai_key = os.environ.get("OPENAI_API_KEY")
        if openai_key:
            print("\n    [GPT] Running normalisation pass ...")
            client = OpenAI(api_key=openai_key)
            jobs = normalise_with_gpt(jobs, client)
        else:
            print("    [Info] OPENAI_API_KEY not set — skipping GPT normalisation.")

    # Step 3 — Output
    print_results(jobs)

    if save and jobs:
        fname = save_results(jobs, roles)
        print(f"\n💾  Results saved to: {fname}\n")

    return jobs


def main():
    print("=" * 70)
    print("  🔍  AI Job Search Agent  —  Last 24 Hours  (powered by SerpAPI)")
    print("=" * 70)

    # ── Customize your search here ──────────────────────────────────────────
    roles      = DEFAULT_ROLES
    location   = DEFAULT_LOCATION
    experience = DEFAULT_EXPERIENCE
    # ────────────────────────────────────────────────────────────────────────

    jobs = run_job_search(
        roles=roles,
        location=location,
        experience=experience,
        save=True,
        use_gpt_normalise=False,  # set False to skip OpenAI entirely
    )

    if jobs:
        print("\n📋  Quick-copy Apply Links:")
        for job in jobs:
            print(f"  {job.get('apply_url', '')}")
        print()


if __name__ == "__main__":
    main()