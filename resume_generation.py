from __future__ import annotations

import os
import re
from datetime import datetime
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DEFAULT_BASE_RESUME_PATH = Path(__file__).with_name("resume.html")
DEFAULT_OUTPUT_DIR = Path(__file__).with_name("generated_resumes")
DEFAULT_MODEL = os.environ.get("OPENAI_RESUME_MODEL", "gpt-4o-mini")


class _ReadableTextParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript", "svg"}:
            self._skip_depth += 1
        if tag in {"p", "br", "li", "div", "section", "article", "h1", "h2", "h3"}:
            self._chunks.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript", "svg"} and self._skip_depth:
            self._skip_depth -= 1
        if tag in {"p", "li", "div", "section", "article"}:
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        text = data.strip()
        if text:
            self._chunks.append(text)

    def text(self) -> str:
        text = " ".join(self._chunks)
        text = re.sub(r"[ \t\r\f\v]+", " ", text)
        text = re.sub(r"\n\s+", "\n", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()


def _is_probably_valid_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _html_to_text(html: str) -> str:
    parser = _ReadableTextParser()
    parser.feed(html)
    return parser.text()


def _clean_model_html(content: str) -> str:
    text = content.strip()
    text = re.sub(r"^```(?:html)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _safe_filename_part(value: object, fallback: str = "Untitled Job") -> str:
    text = str(value or "").strip() or fallback
    text = re.sub(r"[^\w\s.-]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:90] or fallback


def build_resume_filename(job: dict, date: datetime | None = None) -> str:
    generated_date = (date or datetime.now()).strftime("%Y-%m-%d")
    title = _safe_filename_part(job.get("title"))
    return f"{generated_date} {title}.html"


def load_base_resume(path: str | Path = DEFAULT_BASE_RESUME_PATH) -> str:
    return Path(path).read_text(encoding="utf-8")


def fetch_job_description(job: dict, timeout: int = 15) -> str:
    existing_description = str(job.get("description") or "").strip()
    if existing_description:
        return existing_description

    apply_url = str(job.get("apply_url") or "").strip()
    if not _is_probably_valid_url(apply_url):
        return ""

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
        )
    }

    try:
        response = requests.get(apply_url, headers=headers, timeout=timeout, allow_redirects=True)
        response.raise_for_status()
    except requests.RequestException as exc:
        print(f"      [Resume] Could not fetch job description: {exc}")
        return ""

    content_type = response.headers.get("content-type", "")
    if "html" not in content_type.lower():
        return response.text[:8000].strip()

    return _html_to_text(response.text)[:12000]


def _job_context(job: dict, job_description: str) -> str:
    fields = {
        "title": job.get("title", "N/A"),
        "company": job.get("company", "N/A"),
        "location": job.get("location", "N/A"),
        "posted": job.get("posted", "N/A"),
        "source": job.get("_source", "N/A"),
        "search_mode": job.get("_search_mode", "N/A"),
        "apply_url": job.get("apply_url", "N/A"),
    }
    lines = [f"{key}: {value}" for key, value in fields.items()]
    lines.append("\nJob description:")
    lines.append(job_description or "No full job description was available. Tailor using the job metadata only.")
    return "\n".join(lines)


RESUME_GENERATION_SYSTEM_PROMPT = """You tailor resumes for specific jobs.

Rules:
- Use only facts present in the base resume. Do not invent employers, titles, dates, degrees, certifications, metrics, tools, or projects.
- You may reorder, emphasize, trim, and rephrase existing resume content to better match the job.
- Add relevant job-description keywords only when supported by the base resume.
- Keep the resume concise, professional, ATS-friendly, and printable as a one-page HTML resume.
- Preserve the candidate's contact information from the base resume.
- Return only a complete HTML document. Do not wrap it in Markdown.
"""


def generate_tailored_resume_html(
    *,
    base_resume_html: str,
    job: dict,
    job_description: str,
    client: OpenAI | None = None,
    model: str = DEFAULT_MODEL,
) -> str:
    openai_client = client or OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    response = openai_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": RESUME_GENERATION_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    "Base resume HTML:\n"
                    f"{base_resume_html}\n\n"
                    "Target job:\n"
                    f"{_job_context(job, job_description)}\n\n"
                    "Create the tailored resume now."
                ),
            },
        ],
        temperature=0.2,
        max_tokens=4096,
    )
    return _clean_model_html(response.choices[0].message.content or "")


def save_resume_html(html: str, job: dict, output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    filename = build_resume_filename(job)
    destination = output_path / filename
    if not destination.exists():
        destination.write_text(html, encoding="utf-8")
        return destination

    base = destination.with_suffix("")
    suffix = destination.suffix
    counter = 2
    while True:
        candidate = Path(f"{base} {counter}{suffix}")
        if not candidate.exists():
            candidate.write_text(html, encoding="utf-8")
            return candidate
        counter += 1


def generate_resumes_for_jobs(
    jobs: list[dict],
    *,
    base_resume_path: str | Path = DEFAULT_BASE_RESUME_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    model: str = DEFAULT_MODEL,
) -> list[dict]:
    if not jobs:
        return []

    if not os.environ.get("OPENAI_API_KEY"):
        print("  [Resume] OPENAI_API_KEY not set — skipping resume generation.")
        return []

    base_resume_html = load_base_resume(base_resume_path)
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    generated: list[dict] = []

    print(f"\n  [Resume] Generating tailored resumes for {len(jobs)} job(s)...")
    for index, job in enumerate(jobs, 1):
        title = job.get("title", "N/A")
        company = job.get("company", "N/A")
        print(f"      [Resume] {index}/{len(jobs)} {title} @ {company}")

        try:
            job_description = fetch_job_description(job)
            html = generate_tailored_resume_html(
                base_resume_html=base_resume_html,
                job=job,
                job_description=job_description,
                client=client,
                model=model,
            )
        except Exception as exc:
            print(f"      [Resume] Generation failed: {exc}")
            continue

        if not html:
            print("      [Resume] Empty model response — skipping.")
            continue

        try:
            path = save_resume_html(html, job, output_dir)
        except OSError as exc:
            print(f"      [Resume] Could not save resume: {exc}")
            continue

        job["resume_html_path"] = str(path)
        generated.append({"job": job, "path": str(path)})
        print(f"      [Resume] Saved {path}")

    return generated


def render_generated_resume_link(path: str) -> str:
    safe_path = escape(path, quote=True)
    label = escape(Path(path).name)
    return f'<a href="{safe_path}" target="_blank">{label}</a>'
