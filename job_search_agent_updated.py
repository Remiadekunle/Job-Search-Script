"""
AI Job Search Agent
====================
Uses SerpAPI (Google Jobs), Adzuna, and JSearch (RapidAPI) to find job postings
from the last 24 hours and return apply links.

Key behavior:
- Searches both in-person jobs across the U.S. and remote jobs.
- Uses actual job APIs/search APIs, not GPT hallucinated links.
- Keeps GPT normalization OFF by default so URLs are not rewritten.

Usage:
    python job_search_agent_updated.py

Requirements:
    pip install openai python-dotenv google-search-results requests

.env keys, add only the sources you have:
    SERPAPI_API_KEY=your_serpapi_key_here
    ADZUNA_APP_ID=your_adzuna_app_id_here
    ADZUNA_APP_KEY=your_adzuna_app_key_here
    JSEARCH_API_KEY=your_rapidapi_key_here
    OPENAI_API_KEY=your_openai_key_here   # optional
"""

from __future__ import annotations

import json
import os
import re
from html import escape
from datetime import datetime, timezone
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv
from openai import OpenAI
from serpapi import GoogleSearch

try:
    from .resume_generation import generate_resumes_for_jobs
except ImportError:
    try:
        from resume_generation import generate_resumes_for_jobs
    except ImportError:
        generate_resumes_for_jobs = None

load_dotenv()

# ── Configuration ─────────────────────────────────────────────────────────────

DEFAULT_ROLES = [
    "release manager",
    "DevOps engineer",
    "DevOps",
    "technical project manager",
    "IT project manager"
]

INCLUDE_KEYWORDS = [
    "software", "technical", "technology", "IT", "information technology",
    "SaaS", "cloud", "platform", "systems", "application", "digital",
    "engineering", "product", "release", "DevOps", "infrastructure",
    "data", "cybersecurity", "API", "agile", "scrum"
]

EXCLUDE_KEYWORDS = [
    "construction", "commercial construction", "general contractor",
    "subcontractor", "site superintendent", "superintendent",
    "bluebeam", "procore", "estimator", "estimating",
    "RFI", "submittals", "change orders", "jobsite",
    "field operations", "MEP", "HVAC", "civil", "real estate development"
]

# "United States" = in-person/hybrid anywhere in the U.S.
# The script also searches remote jobs separately when INCLUDE_REMOTE=True.
DEFAULT_LOCATION = "United States"
DEFAULT_EXPERIENCE = "entry-level"
INCLUDE_REMOTE = True

MAX_RESULTS_PER_ROLE = 5  # per role, per source/search mode
SERPAPI_DATE_CHIP = "3days"  # tightest Google Jobs chip; post-filter below
ADZUNA_COUNTRY = "us"

# Set True if you want to drop jobs whose URL returns an HTTP error.
# This makes the script slower and some job boards may block HEAD/GET checks.
VALIDATE_URLS = False

# ── Shared Helpers ────────────────────────────────────────────────────────────


def _clean_text(value: object, default: str = "N/A") -> str:
    if value is None:
        return default
    text = str(value).strip()
    return text if text else default


def _posted_within_24h(posted_str: str) -> bool:
    """
    Conservative best-effort check for human-readable timestamps.
    Unknown/missing timestamps are dropped to keep the result closer to 24h.
    """
    if not posted_str:
        return False

    s = posted_str.lower().strip()

    if any(k in s for k in ("just now", "today", "hour", "minute", "moment")):
        return True

    # Accept singular "1 day ago" only as a loose approximation.
    m = re.search(r"(\d+)\s*day", s)
    if m:
        return int(m.group(1)) <= 1

    if any(k in s for k in ("week", "month", "year")):
        return False

    # ISO-like dates are handled by individual source normalizers where possible.
    return False


def _is_remote_location(loc: str) -> bool:
    s = loc.lower()
    return any(k in s for k in ("remote", "anywhere", "worldwide", "work from home"))


def _normalize_location(loc: str, fallback: str = "N/A") -> str:
    loc = _clean_text(loc, fallback)
    if loc == "N/A":
        return loc
    return "Remote" if _is_remote_location(loc) else loc


def _is_probably_valid_url(url: str) -> bool:
    if not url or url == "N/A":
        return False
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _url_reachable(url: str) -> bool:
    if not _is_probably_valid_url(url):
        return False
    try:
        response = requests.head(url, timeout=8, allow_redirects=True)
        if response.status_code in (403, 405):
            response = requests.get(url, timeout=8, allow_redirects=True)
        return response.status_code < 400
    except requests.RequestException:
        return False


def _search_modes(location: str, include_remote: bool) -> list[dict[str, str | bool]]:
    modes: list[dict[str, str | bool]] = [{"label": "US", "location": location, "remote": False}]
    if include_remote:
        modes.append({"label": "Remote", "location": "Remote", "remote": True})
    return modes

def is_software_project_role(job: dict) -> bool:
    text = " ".join([
        str(job.get("title", "")),
        str(job.get("company", "")),
        str(job.get("description", "")),
        str(job.get("location", "")),
    ]).lower()

    include_score = sum(1 for kw in INCLUDE_KEYWORDS if kw.lower() in text)
    exclude_score = sum(1 for kw in EXCLUDE_KEYWORDS if kw.lower() in text)

    title = str(job.get("title", "")).lower()

    if any(kw.lower() in title for kw in EXCLUDE_KEYWORDS):
        return False

    if exclude_score >= 2 and include_score == 0:
        return False

    if "project manager" in title and include_score == 0:
        return False

    return True


# ── Source 1: SerpAPI (Google Jobs) ───────────────────────────────────────────


def _fetch_serpapi(
    role: str,
    location: str,
    experience: str,
    api_key: str,
    remote: bool = False,
) -> list[dict]:
    if remote:
        query = f"{experience} {role} remote jobs"
        chips = f"date_posted:{SERPAPI_DATE_CHIP},work_from_home:1"
    else:
        query = f"{experience} {role} jobs in {location}"
        chips = f"date_posted:{SERPAPI_DATE_CHIP}"

    params = {
        "engine": "google_jobs",
        "q": query,
        "chips": chips,
        "hl": "en",
        "gl": "us",
        "api_key": api_key,
    }

    print(f"      [SerpAPI] {query!r}")
    try:
        results = GoogleSearch(params).get_dict()
    except Exception as exc:
        print(f"      [SerpAPI Error] {exc}")
        return []

    if "error" in results:
        print(f"      [SerpAPI Error] {results['error']}")
        return []

    return results.get("jobs_results", [])


def _normalise_serpapi(raw: list[dict], search_mode: str) -> list[dict]:
    out = []
    for job in raw:
        posted = job.get("detected_extensions", {}).get("posted_at", "")
        if not _posted_within_24h(posted):
            continue

        loc = _normalize_location(job.get("location", ""), fallback="Remote" if search_mode == "Remote" else "N/A")

        apply_url = "N/A"
        for opt in job.get("apply_options", []):
            link = opt.get("link", "")
            if _is_probably_valid_url(link):
                apply_url = link
                break
        if apply_url == "N/A":
            fallback_link = job.get("job_link") or ""
            apply_url = fallback_link if _is_probably_valid_url(fallback_link) else "N/A"

        out.append({
            "title": _clean_text(job.get("title")),
            "company": _clean_text(job.get("company_name")),
            "location": loc,
            "posted": posted or "N/A",
            "apply_url": apply_url,
            "_source": "SerpAPI",
            "_search_mode": search_mode,
        })
    return out


def fetch_serpapi_jobs(roles: list[str], location: str, experience: str, max_per_role: int) -> list[dict]:
    api_key = os.environ.get("SERPAPI_API_KEY", "")
    if not api_key:
        print("  [SerpAPI] SERPAPI_API_KEY not set — skipping.")
        return []

    results = []
    for role in roles:
        for mode in _search_modes(location, INCLUDE_REMOTE):
            raw = _fetch_serpapi(role, str(mode["location"]), experience, api_key, bool(mode["remote"]))
            normalised = _normalise_serpapi(raw, str(mode["label"]))[:max_per_role]
            print(f"      [SerpAPI][{role}][{mode['label']}] {len(normalised)} result(s)")
            results.extend(normalised)
    return results


# ── Source 2: Adzuna ──────────────────────────────────────────────────────────


def _fetch_adzuna(
    role: str,
    location: str,
    experience: str,
    app_id: str,
    app_key: str,
    remote: bool = False,
) -> list[dict]:
    query = f"{experience} {role}"
    url = f"https://api.adzuna.com/v1/api/jobs/{ADZUNA_COUNTRY}/search/1"

    params = {
        "app_id": app_id,
        "app_key": app_key,
        "results_per_page": 10,
        "what": f"{query} remote" if remote else query,
        "max_days_old": 1,
        "content-type": "application/json",
    }

    if not remote and location.lower() not in {"us", "usa", "united states", "united states of america"}:
        params["where"] = location

    print(f"      [Adzuna] {params['what']!r} | where={params.get('where', 'US-wide')!r}")
    try:
        resp = requests.get(url, params=params, timeout=15)
        resp.raise_for_status()
        return resp.json().get("results", [])
    except requests.RequestException as exc:
        print(f"      [Adzuna Error] {exc}")
        return []


def _normalise_adzuna(raw: list[dict], search_mode: str) -> list[dict]:
    out = []
    now = datetime.now(timezone.utc)

    for job in raw:
        created = job.get("created", "")
        posted_display = "N/A"

        if created:
            try:
                dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                if (now - dt).total_seconds() > 24 * 60 * 60:
                    continue
                posted_display = dt.strftime("%Y-%m-%d %H:%M UTC")
            except ValueError:
                # If Adzuna returns a weird timestamp, keep it because max_days_old=1 already filtered.
                posted_display = created

        loc_obj = job.get("location", {}) or {}
        loc = loc_obj.get("display_name") or ((loc_obj.get("area") or [""])[-1]) or "N/A"
        if search_mode == "Remote" and not _is_remote_location(loc):
            loc = f"Remote / {loc}" if loc != "N/A" else "Remote"
        loc = _normalize_location(loc)

        apply_url = job.get("redirect_url") or job.get("apply_url") or "N/A"
        apply_url = apply_url if _is_probably_valid_url(apply_url) else "N/A"

        out.append({
            "title": _clean_text(job.get("title")),
            "company": _clean_text((job.get("company") or {}).get("display_name")),
            "location": loc,
            "posted": posted_display,
            "apply_url": apply_url,
            "_source": "Adzuna",
            "_search_mode": search_mode,
        })
    return out


def fetch_adzuna_jobs(roles: list[str], location: str, experience: str, max_per_role: int) -> list[dict]:
    app_id = os.environ.get("ADZUNA_APP_ID", "")
    app_key = os.environ.get("ADZUNA_APP_KEY", "")
    if not app_id or not app_key:
        print("  [Adzuna] ADZUNA_APP_ID / ADZUNA_APP_KEY not set — skipping.")
        return []

    results = []
    for role in roles:
        for mode in _search_modes(location, INCLUDE_REMOTE):
            raw = _fetch_adzuna(role, str(mode["location"]), experience, app_id, app_key, bool(mode["remote"]))
            normalised = _normalise_adzuna(raw, str(mode["label"]))[:max_per_role]
            print(f"      [Adzuna][{role}][{mode['label']}] {len(normalised)} result(s)")
            results.extend(normalised)
    return results


# ── Source 3: JSearch (RapidAPI) ──────────────────────────────────────────────


def _fetch_jsearch(
    role: str,
    location: str,
    experience: str,
    api_key: str,
    remote: bool = False,
) -> list[dict]:
    query = f"{experience} {role} remote" if remote else f"{experience} {role} in {location}"
    url = "https://jsearch.p.rapidapi.com/search"
    headers = {
        "X-RapidAPI-Key": api_key,
        "X-RapidAPI-Host": "jsearch.p.rapidapi.com",
    }
    params = {
        "query": query,
        "date_posted": "today",
        "num_pages": "2",
        "country": "us",
    }

    print(f"      [JSearch] {query!r}")
    try:
        resp = requests.get(url, headers=headers, params=params, timeout=15)
        resp.raise_for_status()
        return resp.json().get("data", [])
    except requests.RequestException as exc:
        print(f"      [JSearch Error] {exc}")
        return []


def _normalise_jsearch(raw: list[dict], search_mode: str) -> list[dict]:
    out = []
    now = datetime.now(timezone.utc)

    for job in raw:
        posted_display = "N/A"
        ts = job.get("job_posted_at_timestamp")

        if ts:
            try:
                dt = datetime.fromtimestamp(int(ts), timezone.utc)
                if (now - dt).total_seconds() > 24 * 60 * 60:
                    continue
                posted_display = dt.strftime("%Y-%m-%d %H:%M UTC")
            except (OSError, ValueError, TypeError):
                posted_display = job.get("job_posted_at_datetime_utc", "N/A")
        elif job.get("job_posted_at") and not _posted_within_24h(job.get("job_posted_at", "")):
            continue

        loc = "Remote" if job.get("job_is_remote") else (
            ", ".join(filter(None, [
                job.get("job_city"),
                job.get("job_state"),
                job.get("job_country"),
            ])) or "N/A"
        )
        if search_mode == "Remote" and loc != "Remote":
            loc = f"Remote / {loc}" if loc != "N/A" else "Remote"

        apply_url = job.get("job_apply_link") or job.get("job_url") or "N/A"
        apply_url = apply_url if _is_probably_valid_url(apply_url) else "N/A"

        out.append({
            "title": _clean_text(job.get("job_title")),
            "company": _clean_text(job.get("employer_name")),
            "location": _normalize_location(loc),
            "posted": posted_display,
            "apply_url": apply_url,
            "_source": "JSearch",
            "_search_mode": search_mode,
        })
    return out


def fetch_jsearch_jobs(roles: list[str], location: str, experience: str, max_per_role: int) -> list[dict]:
    api_key = os.environ.get("JSEARCH_API_KEY", "")
    if not api_key:
        print("  [JSearch] JSEARCH_API_KEY not set — skipping.")
        return []

    results = []
    for role in roles:
        for mode in _search_modes(location, INCLUDE_REMOTE):
            raw = _fetch_jsearch(role, str(mode["location"]), experience, api_key, bool(mode["remote"]))
            normalised = _normalise_jsearch(raw, str(mode["label"]))[:max_per_role]
            print(f"      [JSearch][{role}][{mode['label']}] {len(normalised)} result(s)")
            results.extend(normalised)
    return results

# ── Source 4: LinkedIn API (RapidAPI) ─────────────────────────────────────────


def _fetch_linkedin(
    role: str,
    location: str,
    experience: str,
    api_key: str,
    remote: bool = False,
) -> list[dict]:
    url = "https://linkedin-job-search-api.p.rapidapi.com/active-jb-24h"

    headers = {
        "X-RapidAPI-Key": api_key,
        "X-RapidAPI-Host": "linkedin-job-search-api.p.rapidapi.com",
    }

    title_filter = f"{experience} {role}"
    location_filter = "Remote" if remote else location

    params = {
        "limit": 10,
        "offset": 0,
        "title_filter": title_filter,
        "location_filter": location_filter,
        "description_type": "text",
    }

    print(f"      [LinkedIn API] {title_filter!r} | location={location_filter!r}")

    try:
        resp = requests.get(url, headers=headers, params=params, timeout=20)
        resp.raise_for_status()
        data = resp.json()

        if isinstance(data, dict):
            return data.get("data") or data.get("jobs") or data.get("results") or []
        if isinstance(data, list):
            return data

        return []

    except requests.RequestException as exc:
        print(f"      [LinkedIn API Error] {exc}")
        return []


def _normalise_linkedin(raw: list[dict], search_mode: str) -> list[dict]:
    out = []

    for job in raw:
        loc = (
            job.get("location")
            or job.get("job_location")
            or job.get("formattedLocation")
            or "N/A"
        )

        if search_mode == "Remote" and not _is_remote_location(loc):
            loc = f"Remote / {loc}" if loc != "N/A" else "Remote"

        loc = _normalize_location(loc)

        apply_url = (
            job.get("url")
            or job.get("job_url")
            or job.get("apply_url")
            or job.get("linkedin_url")
            or job.get("jobPostingUrl")
            or "N/A"
        )
        apply_url = apply_url if _is_probably_valid_url(apply_url) else "N/A"

        posted = (
            job.get("posted")
            or job.get("posted_at")
            or job.get("date_posted")
            or job.get("listedAt")
            or "N/A"
        )

        out.append({
            "title": _clean_text(job.get("title") or job.get("job_title")),
            "company": _clean_text(job.get("company") or job.get("company_name") or job.get("companyName")),
            "location": loc,
            "posted": _clean_text(posted),
            "apply_url": apply_url,
            "description": job.get("description", "") or job.get("job_description", ""),
            "_source": "LinkedIn API",
            "_search_mode": search_mode,
        })

    return out


def fetch_linkedin_jobs(
    roles: list[str],
    location: str,
    experience: str,
    max_per_role: int,
) -> list[dict]:
    api_key = os.environ.get("LINKEDIN_RAPIDAPI_KEY", "")

    if not api_key:
        print("  [LinkedIn API] LINKEDIN_RAPIDAPI_KEY not set — skipping.")
        return []

    results = []

    for role in roles:
        for mode in _search_modes(location, INCLUDE_REMOTE):
            raw = _fetch_linkedin(
                role=role,
                location=str(mode["location"]),
                experience=experience,
                api_key=api_key,
                remote=bool(mode["remote"]),
            )

            normalised = _normalise_linkedin(raw, str(mode["label"]))[:max_per_role]

            print(
                f"      [LinkedIn API][{role}][{mode['label']}] "
                f"{len(normalised)} result(s)"
            )

            results.extend(normalised)

    return results


# ── Source 3.5: Indeed (RapidAPI) ─────────────────────────────────────────────


def _rapidapi_get_json(host: str, path: str, params: dict, api_key: str) -> dict | list:
    url = f"https://{host}/{path.lstrip('/')}"
    headers = {
        "X-RapidAPI-Key": api_key,
        "X-RapidAPI-Host": host,
    }

    response = requests.get(url, headers=headers, params=params, timeout=20)
    if response.status_code >= 400:
        detail = response.text.strip()
        try:
            payload = response.json()
            detail = payload.get("message") or payload.get("error") or detail
        except ValueError:
            pass
        raise requests.HTTPError(
            f"{response.status_code} {response.reason}: {detail}",
            response=response,
        )
    response.raise_for_status()
    return response.json()


def _fetch_indeed(
    role: str,
    location: str,
    experience: str,
    api_key: str,
    remote: bool = False,
) -> list[dict]:
    """
    Uses the indeed12.p.rapidapi.com endpoints and returns a parsed JSON list.
    """
    host = "indeed12.p.rapidapi.com"
    # Use the generic search endpoint when available; the example curl uses company/{name}/jobs
    # but for role-based searches we'll query the search endpoint.
    path = "search"
    query = f"{experience} {role}" + (" remote" if remote else "")
    params = {
        "q": query,
        "locality": "us",
        "start": 1,
        "limit": 20,
    }

    print(f"      [Indeed API] {query!r} | locality={params['locality']!r}")
    try:
        data = _rapidapi_get_json(host, path, params, api_key)
        if isinstance(data, dict):
            # Some RapidAPI endpoints return dicts with 'data' or 'results'
            return data.get("data") or data.get("results") or data.get("jobs") or []
        if isinstance(data, list):
            return data
        return []
    except Exception as exc:
        print(f"      [Indeed Error] {exc}")
        return []


def _normalise_indeed(raw: list[dict], search_mode: str) -> list[dict]:
    out = []
    now = datetime.now(timezone.utc)

    for job in raw:
        # posted: try several common keys
        posted_display = "N/A"
        ts = job.get("posted_at_timestamp") or job.get("job_posted_at_timestamp") or job.get("created")
        if ts:
            try:
                # accept both unix ts and ISO strings
                if isinstance(ts, (int, float, str)) and str(ts).isdigit():
                    dt = datetime.fromtimestamp(int(ts), timezone.utc)
                else:
                    dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                if (now - dt).total_seconds() > 24 * 60 * 60:
                    continue
                posted_display = dt.strftime("%Y-%m-%d %H:%M UTC")
            except (ValueError, OSError):
                posted_display = str(ts)

        elif job.get("posted") and not _posted_within_24h(job.get("posted", "")):
            continue

        # location
        loc = job.get("location") or job.get("job_location") or job.get("formattedLocation") or "N/A"
        if search_mode == "Remote" and loc != "Remote":
            loc = f"Remote / {loc}" if loc != "N/A" else "Remote"
        loc = _normalize_location(loc)

        # apply URL heuristics
        apply_url = (
            job.get("job_link")
            or job.get("job_url")
            or job.get("url")
            or job.get("apply_link")
            or job.get("redirect_url")
            or "N/A"
        )
        apply_url = apply_url if _is_probably_valid_url(apply_url) else "N/A"

        out.append({
            "title": _clean_text(job.get("job_title") or job.get("title")),
            "company": _clean_text(job.get("company_name") or job.get("employer_name") or job.get("company")),
            "location": loc,
            "posted": posted_display,
            "apply_url": apply_url,
            "_source": "Indeed API",
            "_search_mode": search_mode,
            "description": job.get("description") or job.get("snippet") or "",
        })
    return out


def fetch_indeed_jobs(roles: list[str], location: str, experience: str, max_per_role: int) -> list[dict]:
    api_key = os.environ.get("INDEED_RAPIDAPI_KEY", "")
    if not api_key:
        print("  [Indeed API] INDEED_RAPIDAPI_KEY not set — skipping.")
        return []

    results = []
    for role in roles:
        for mode in _search_modes(location, INCLUDE_REMOTE):
            raw = _fetch_indeed(role, str(mode["location"]), experience, api_key, bool(mode["remote"]))
            normalised = _normalise_indeed(raw, str(mode["label"]))[:max_per_role]
            print(f"      [Indeed API][{role}][{mode['label']}] {len(normalised)} result(s)")
            results.extend(normalised)
    return results

# ── Merge, Deduplicate, Optional URL Validation ───────────────────────────────


def _job_quality_score(job: dict) -> int:
    score = 0
    if job.get("apply_url") != "N/A":
        score += 10
    if job.get("_source") in {"SerpAPI", "JSearch"}:
        score += 2
    if job.get("location") not in {"N/A", ""}:
        score += 1
    return score


def merge_and_deduplicate(all_jobs: list[dict]) -> list[dict]:
    """
    Deduplicate by title + company + normalized location.
    Keeps the best entry when duplicates exist.
    """
    best: dict[str, dict] = {}

    for job in all_jobs:
        title = _clean_text(job.get("title"))
        company = _clean_text(job.get("company"))
        location = _clean_text(job.get("location"))
        key = f"{title.lower()}|{company.lower()}|{location.lower()}"

        if key not in best or _job_quality_score(job) > _job_quality_score(best[key]):
            best[key] = job

    merged = list(best.values())

    if VALIDATE_URLS:
        before = len(merged)
        merged = [job for job in merged if _url_reachable(job.get("apply_url", ""))]
        print(f"  [URL validation] {before} -> {len(merged)} reachable apply URL(s).")

    print(f"\n  [Merge] {len(all_jobs)} total -> {len(merged)} after deduplication.")
    return merged


# ── Optional GPT Normalisation ────────────────────────────────────────────────

NORMALISE_PROMPT = """You are a strict data-cleaning assistant.
Return ONLY valid JSON. Do not invent, rewrite, or replace URLs.
Keep the exact apply_url values provided.
"""


def normalise_with_gpt(jobs: list[dict], openai_client: OpenAI) -> list[dict]:
    if not jobs:
        return jobs

    response = openai_client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": NORMALISE_PROMPT},
            {"role": "user", "content": json.dumps(jobs, indent=2)},
        ],
        max_tokens=4096,
        temperature=0,
    )

    text = re.sub(r"```[a-z]*\n?", "", response.choices[0].message.content or "").strip()
    try:
        cleaned = json.loads(text)
        if isinstance(cleaned, list):
            return cleaned
    except json.JSONDecodeError:
        pass

    print("    [Warning] GPT normalisation failed; using raw merged results.")
    return jobs


# ── Output Helpers ────────────────────────────────────────────────────────────


def print_results(jobs: list[dict]) -> None:
    if not jobs:
        print("\n  No jobs found matching your criteria.\n")
        return

    print(f"\n  Found {len(jobs)} unique job(s):\n")
    print("=" * 70)
    for i, job in enumerate(jobs, 1):
        source = job.get("_source", "?")
        mode = job.get("_search_mode", "?")
        print(f"#{i}  [{source} / {mode}]  {job.get('title', 'N/A')} @ {job.get('company', 'N/A')}")
        print(f"    Location: {job.get('location', 'N/A')}   Posted: {job.get('posted', 'N/A')}")
        print(f"    Apply: {job.get('apply_url', 'N/A')}")
        print("-" * 70)


def save_results(jobs: list[dict], roles: list[str]) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    role_slug = "_".join(r.replace(" ", "-") for r in roles[:2])
    filename = f"jobs_{role_slug}_{timestamp}.json"
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(jobs, f, indent=2)
    return filename

import smtplib
from email.message import EmailMessage


def _build_plain_text_email(jobs: list[dict]) -> str:
    lines = ["Daily Job Results:\n"]
    for i, job in enumerate(jobs, 1):
        lines.append(
            f"{i}. {job.get('title', 'N/A')} @ {job.get('company', 'N/A')}\n"
            f"   Location: {job.get('location', 'N/A')}\n"
            f"   Posted: {job.get('posted', 'N/A')}\n"
            f"   Source: {job.get('_source', 'N/A')} ({job.get('_search_mode', 'N/A')})\n"
            f"   Apply: {job.get('apply_url', 'N/A')}\n"
        )
    return "\n".join(lines)


def _source_summary(jobs: list[dict]) -> str:
    source_counts: dict[str, int] = {}
    for job in jobs:
        source = _clean_text(job.get("_source"), "Unknown")
        source_counts[source] = source_counts.get(source, 0) + 1
    return " • ".join(f"{escape(source)}: {count}" for source, count in sorted(source_counts.items()))


def render_job_results_html(jobs: list[dict]) -> str:
    generated_at = datetime.now().strftime("%b %d, %Y at %-I:%M %p")
    source_summary = _source_summary(jobs)

    cards = []
    for i, job in enumerate(jobs, 1):
        title = escape(_clean_text(job.get("title")))
        company = escape(_clean_text(job.get("company")))
        location = escape(_clean_text(job.get("location")))
        posted = escape(_clean_text(job.get("posted")))
        source = escape(_clean_text(job.get("_source"), "Unknown"))
        search_mode = escape(_clean_text(job.get("_search_mode"), "Unknown"))
        apply_url = _clean_text(job.get("apply_url"), "")
        safe_apply_url = escape(apply_url, quote=True) if _is_probably_valid_url(apply_url) else ""
        apply_button = (
            f"""
            <a href="{safe_apply_url}" target="_blank" style="display:inline-block;background:#111827;color:#ffffff;font-size:14px;font-weight:700;line-height:20px;text-decoration:none;padding:11px 18px;border-radius:8px;">
              Apply now
            </a>
            """
            if safe_apply_url
            else '<span style="display:inline-block;background:#e5e7eb;color:#6b7280;font-size:14px;font-weight:700;line-height:20px;padding:11px 18px;border-radius:8px;">No apply link</span>'
        )

        cards.append(f"""
          <tr>
            <td style="padding:0 0 14px;">
              <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="background:#ffffff;border:1px solid #e5e7eb;border-radius:12px;border-collapse:separate;box-shadow:0 10px 30px rgba(15,23,42,0.06);">
                <tr>
                  <td style="padding:22px 22px 18px;">
                    <table role="presentation" width="100%" cellspacing="0" cellpadding="0">
                      <tr>
                        <td style="vertical-align:top;padding-right:16px;">
                          <div style="color:#6b7280;font-size:12px;font-weight:700;letter-spacing:0.08em;text-transform:uppercase;margin-bottom:8px;">Match #{i}</div>
                          <h2 style="margin:0 0 8px;color:#111827;font-size:21px;line-height:28px;font-weight:800;">{title}</h2>
                          <div style="color:#374151;font-size:15px;line-height:22px;font-weight:700;">{company}</div>
                        </td>
                        <td align="right" style="vertical-align:top;width:112px;">
                          <span style="display:inline-block;background:#ecfeff;color:#155e75;border:1px solid #cffafe;border-radius:999px;font-size:12px;font-weight:800;line-height:16px;padding:6px 10px;">{search_mode}</span>
                        </td>
                      </tr>
                    </table>

                    <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="margin-top:18px;border-top:1px solid #f3f4f6;">
                      <tr>
                        <td style="padding-top:15px;color:#4b5563;font-size:14px;line-height:20px;">
                          <strong style="color:#111827;">Location</strong><br>{location}
                        </td>
                        <td style="padding-top:15px;color:#4b5563;font-size:14px;line-height:20px;">
                          <strong style="color:#111827;">Posted</strong><br>{posted}
                        </td>
                        <td style="padding-top:15px;color:#4b5563;font-size:14px;line-height:20px;">
                          <strong style="color:#111827;">Source</strong><br>{source}
                        </td>
                      </tr>
                    </table>

                    <div style="margin-top:18px;">
                      {apply_button}
                    </div>
                  </td>
                </tr>
              </table>
            </td>
          </tr>
        """)

    return f"""<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Daily Job Results</title>
  </head>
  <body style="margin:0;padding:0;background:#f5f7fb;font-family:Arial,Helvetica,sans-serif;color:#111827;">
    <div style="display:none;max-height:0;overflow:hidden;color:transparent;">{len(jobs)} fresh job matches from your search agent.</div>
    <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="background:#f5f7fb;">
      <tr>
        <td align="center" style="padding:28px 14px;">
          <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="max-width:720px;">
            <tr>
              <td style="background:#111827;border-radius:16px;padding:30px 28px;background-image:linear-gradient(135deg,#111827 0%,#1f2937 52%,#164e63 100%);">
                <div style="color:#a7f3d0;font-size:12px;font-weight:800;letter-spacing:0.12em;text-transform:uppercase;margin-bottom:10px;">Daily Job Search</div>
                <h1 style="margin:0;color:#ffffff;font-size:32px;line-height:38px;font-weight:900;">{len(jobs)} fresh role matches</h1>
                <p style="margin:12px 0 0;color:#d1d5db;font-size:15px;line-height:23px;">Generated {escape(generated_at)}. Review the best new postings below and jump straight to the apply page.</p>
              </td>
            </tr>
            <tr>
              <td style="padding:16px 0 18px;">
                <table role="presentation" width="100%" cellspacing="0" cellpadding="0" style="background:#ffffff;border:1px solid #e5e7eb;border-radius:12px;">
                  <tr>
                    <td style="padding:14px 18px;color:#374151;font-size:14px;line-height:22px;">
                      <strong style="color:#111827;">Sources:</strong> {source_summary}
                    </td>
                  </tr>
                </table>
              </td>
            </tr>
            {''.join(cards)}
            <tr>
              <td align="center" style="padding:12px 8px 4px;color:#6b7280;font-size:12px;line-height:18px;">
                Sent by your AI Job Search Agent.
              </td>
            </tr>
          </table>
        </td>
      </tr>
    </table>
  </body>
</html>"""


def send_email_gmail(jobs: list[dict]) -> None:
    if not jobs:
        print("  [Email] No jobs to send.")
        return

    sender = os.environ.get("EMAIL_SENDER")
    password = os.environ.get("EMAIL_PASSWORD")
    recipient = os.environ.get("EMAIL_RECIPIENT")

    if not sender or not password or not recipient:
        print("  [Email] Missing EMAIL credentials.")
        return

    # Normalize recipients (allow comma-separated)
    recipients = [r.strip() for r in recipient.split(",") if r.strip()]
    if not recipients:
        print("  [Email] No valid recipient address found.")
        return

    msg = EmailMessage()
    msg["Subject"] = f"Job Results — {datetime.now().strftime('%Y-%m-%d')}"
    msg["From"] = sender
    msg["To"] = ", ".join(recipients)
    msg.set_content(_build_plain_text_email(jobs))
    msg.add_alternative(render_job_results_html(jobs), subtype="html")

    # Try SSL (port 465). If you prefer STARTTLS, switch to smtplib.SMTP and starttls().
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(sender, password)
            server.send_message(msg)
        print("  [Email] Sent successfully")
    except smtplib.SMTPAuthenticationError:
        print("  [Email Error] Authentication failed. For Gmail use an App Password or OAuth2.")
    except Exception as e:
        print(f"  [Email Error] {e}")


# ── Main Pipeline ─────────────────────────────────────────────────────────────


def run_job_search(
    roles: list[str] = DEFAULT_ROLES,
    location: str = DEFAULT_LOCATION,
    experience: str = DEFAULT_EXPERIENCE,
    save: bool = True,
    use_gpt_normalise: bool = False,
    generate_resumes: bool = False,
) -> list[dict]:
    print(f"\n  Searching for: {', '.join(roles)}")
    print(f"  Location: {location} + Remote={INCLUDE_REMOTE} | Level: {experience}\n")

    print("  -- SerpAPI -------------------------------------------------")
    serpapi_jobs = fetch_serpapi_jobs(roles, location, experience, MAX_RESULTS_PER_ROLE)

    print("  -- Adzuna --------------------------------------------------")
    adzuna_jobs = fetch_adzuna_jobs(roles, location, experience, MAX_RESULTS_PER_ROLE)

    print("  -- JSearch -------------------------------------------------")
    jsearch_jobs = fetch_jsearch_jobs(roles, location, experience, MAX_RESULTS_PER_ROLE)
    
    print("  -- Indeed API ----------------------------------------------")
    indeed_jobs = fetch_indeed_jobs(roles, location, experience, MAX_RESULTS_PER_ROLE)
    
    print("  -- LinkedIn API --------------------------------------------")
    linkedin_jobs = fetch_linkedin_jobs(
        roles=roles,
        location=location,
        experience=experience,
        max_per_role=MAX_RESULTS_PER_ROLE,
    )

    jobs = merge_and_deduplicate(
        serpapi_jobs + adzuna_jobs + jsearch_jobs + indeed_jobs + linkedin_jobs
    )
    
    jobs = [job for job in jobs if is_software_project_role(job)]
    
    if use_gpt_normalise and jobs:
        openai_key = os.environ.get("OPENAI_API_KEY", "")
        if openai_key:
            print("\n    [GPT] Running normalisation pass ...")
            jobs = normalise_with_gpt(jobs, OpenAI(api_key=openai_key))
        else:
            print("    [Info] OPENAI_API_KEY not set — skipping GPT normalisation.")

    print_results(jobs)
    
    if jobs:
        send_email_gmail(jobs)

    if generate_resumes and jobs:
        if generate_resumes_for_jobs:
            generate_resumes_for_jobs(jobs)
        else:
            print("  [Resume] Resume generation module is unavailable.")

    if save and jobs:
        fname = save_results(jobs, roles)
        print(f"\n  Results saved to: {fname}\n")

    return jobs


def main() -> None:
    print("=" * 70)
    print("  AI Job Search Agent  (SerpAPI + Adzuna + JSearch)")
    print("=" * 70)

    jobs = run_job_search(
        roles=DEFAULT_ROLES,
        location=DEFAULT_LOCATION,
        experience=DEFAULT_EXPERIENCE,
        save=True,
        use_gpt_normalise=False,
    )

    if jobs:
        print("\n  Quick-copy Apply Links:")
        for job in jobs:
            print(f"  [{job.get('_source', '?')} / {job.get('_search_mode', '?')}] {job.get('apply_url', '')}")
        print()


if __name__ == "__main__":
    main()
