import base64
from pathlib import Path

import streamlit as st
import pandas as pd
from job_search_agent_updated import run_job_search, DEFAULT_ROLES, DEFAULT_LOCATION, DEFAULT_EXPERIENCE
from resume_generation import generate_resumes_for_jobs


def html_file_data_url(path: str) -> str:
    html = Path(path).read_text(encoding="utf-8")
    encoded = base64.b64encode(html.encode("utf-8")).decode("ascii")
    return f"data:text/html;charset=utf-8;base64,{encoded}"


st.set_page_config(page_title="Daily Job Dashboard", layout="wide")

st.title("Daily Job Search Dashboard")

st.sidebar.header("Search Settings")

roles_input = st.sidebar.text_area(
    "Target roles",
    value="\n".join(DEFAULT_ROLES)
)

location = st.sidebar.text_input(
    "Location",
    value=DEFAULT_LOCATION
)

experience = st.sidebar.selectbox(
    "Experience level",
    ["entry-level", "mid-level", "senior"],
    index=0
)

generate_resumes = st.sidebar.checkbox("Generate tailored resumes", value=False)

run_search = st.sidebar.button("Run Job Search")

if run_search:
    roles = [r.strip() for r in roles_input.splitlines() if r.strip()]

    with st.spinner("Searching jobs..."):
        jobs = run_job_search(
            roles=roles,
            location=location,
            experience=experience,
            save=True,
            use_gpt_normalise=False,
            generate_resumes=False,
        )

    if not jobs:
        st.warning("No jobs found.")
    else:
        df = pd.DataFrame(jobs)

        st.success(f"Found {len(df)} jobs")

        source_filter = st.multiselect(
            "Filter by source",
            options=sorted(df["_source"].dropna().unique()),
            default=sorted(df["_source"].dropna().unique()),
        )

        mode_filter = st.multiselect(
            "Filter by search mode",
            options=sorted(df["_search_mode"].dropna().unique()),
            default=sorted(df["_search_mode"].dropna().unique()),
        )

        filtered = df[
            df["_source"].isin(source_filter)
            & df["_search_mode"].isin(mode_filter)
        ]

        filtered = filtered.copy()

        if generate_resumes:
            with st.spinner("Generating tailored resumes..."):
                generated_resumes = generate_resumes_for_jobs(filtered.to_dict("records"))
            if generated_resumes:
                resume_paths = {
                    item["job"].get("apply_url"): item["path"]
                    for item in generated_resumes
                }
                filtered["resume_html_path"] = filtered["apply_url"].map(resume_paths)
                st.success(f"Generated {len(generated_resumes)} tailored resume(s)")
            else:
                st.info("No tailored resumes were generated.")

        # Create clickable Apply button
        filtered["Apply"] = filtered["apply_url"].apply(
            lambda url: f'<a href="{url}" target="_blank" '
                        f'style="background:#2563eb;color:white;padding:6px 12px;'
                        f'border-radius:6px;text-decoration:none;">Apply</a>'
        )

        if "resume_html_path" in filtered.columns:
            filtered["Resume"] = filtered["resume_html_path"].fillna("").apply(
                lambda path: (
                    f'<a href="{html_file_data_url(path)}" target="_blank" '
                    f'style="background:#111827;color:white;padding:6px 12px;'
                    f'border-radius:6px;text-decoration:none;">Resume</a>'
                )
                if path
                else ""
            )
        else:
            filtered["Resume"] = ""

        # Display as HTML table (so buttons render)
        st.markdown(
            filtered[
                ["title", "company", "location", "posted", "_source", "_search_mode", "Apply", "Resume"]
            ].to_html(escape=False, index=False),
            unsafe_allow_html=True,
        )

        st.download_button(
            "Download CSV",
            filtered.to_csv(index=False),
            file_name="job_results.csv",
            mime="text/csv",
        )
