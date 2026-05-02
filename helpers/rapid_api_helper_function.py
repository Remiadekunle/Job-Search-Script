# helpers/rapidapi_helper.py

import os
import requests

def rapidapi_get_jobs(
    *,
    source_name: str,
    api_key_env: str,
    host: str,
    url: str,
    roles: list[str],
    location: str,
    experience: str,
    max_per_role: int,
    build_params_fn,
    extract_jobs_fn,
    normalise_fn,
    search_modes_fn,
):
    api_key = os.environ.get(api_key_env, "")

    if not api_key:
        print(f"  [{source_name}] {api_key_env} not set — skipping.")
        return []

    headers = {
        "X-RapidAPI-Key": api_key,
        "X-RapidAPI-Host": host,
    }

    results = []

    for role in roles:
        for mode in search_modes_fn(location):
            search_mode = mode["label"]
            is_remote = mode["remote"]

            params = build_params_fn(
                role=role,
                location=mode["location"],
                experience=experience,
                remote=is_remote,
                max_per_role=max_per_role,
            )

            print(f"      [{source_name}] {role!r} | mode={search_mode!r}")

            try:
                resp = requests.get(url, headers=headers, params=params, timeout=20)
                resp.raise_for_status()
                data = resp.json()

                raw_jobs = extract_jobs_fn(data)
                normalised = normalise_fn(raw_jobs, search_mode)[:max_per_role]

                results.extend(normalised)

            except requests.RequestException as exc:
                print(f"      [{source_name} Error] {exc}")

    return results