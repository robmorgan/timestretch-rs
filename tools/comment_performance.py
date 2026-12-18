"""Publish one performance comment per PR from a trusted workflow_run job."""

import io
import json
import os
import re
import subprocess
import zipfile
from pathlib import Path

from compare_performance import BACKENDS, markdown, validate

MARKER = "<!-- timestretch-performance "
WORKFLOW = ".github/workflows/performance.yml"


def api(path, *args, body=None):
    cmd = ["gh", "api", "repos/" + os.environ["GITHUB_REPOSITORY"] + "/" + path, *args]
    if body is not None:
        cmd.extend(["--input", "-"])
    return subprocess.check_output(cmd, input=json.dumps(body).encode() if body else None)


def pages(path):
    for page in json.loads(api(path, "--paginate", "--slurp")):
        yield from page


def matching_pr(run):
    # Fork runs may have an empty workflow_run.pull_requests array. Match
    # GitHub's repository ID, branch and commit, never an artifact's PR number.
    for pr in pages("pulls?state=open&base=main&per_page=100"):
        head = pr["head"]
        if (head["repo"] and head["repo"]["id"] == run["head_repository"]["id"]
                and head["ref"] == run["head_branch"] and head["sha"] == run["head_sha"]):
            return pr
    return None


def read_report(artifact, backend, head):
    if artifact["size_in_bytes"] > 5_000_000:
        raise ValueError("Unexpected performance archive size")
    data = api(f"actions/artifacts/{artifact['id']}/zip")
    # Never extract files onto the privileged runner or post supplied text.
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        info = archive.getinfo("performance.json")
        if info.file_size > 16_384:
            raise ValueError("Unexpected performance report size")
        report = json.loads(archive.read(info))
    validate(report, backend, head)
    return report


def render(run, pr, reports):
    base = pr["base"]["sha"]
    head = run["head_sha"]
    link = run["html_url"]
    lines = [
        f"{MARKER}{run['id']} {run['run_attempt']} -->",
        "### Performance comparison",
        "",
        f"Base `{base[:8]}` → PR `{head[:8]}` · [Run and raw measurements]({link})",
        "",
    ]
    if run["conclusion"] != "success" or set(reports) != set(BACKENDS):
        lines += ["**Incomplete comparison.** Check the run for failures or missing results.", ""]
    if reports:
        lines += [markdown(reports), "", "Portable runs on Linux and Accelerate runs on macOS. "
                  "Compare each row with its own base build on the same runner."]
    return "\n".join(lines)


def publish(run):
    if (run["event"] != "pull_request" or run["path"] != WORKFLOW
            or run["conclusion"] == "cancelled" or not run["head_repository"]):
        return
    pr = matching_pr(run)
    if not pr:
        print("No open PR matches this revision.")
        return
    number = pr["number"]
    path = f"issues/{number}/comments"
    method = "POST"
    for comment in pages(path + "?per_page=100"):
        if comment["user"]["login"] != "github-actions[bot]":
            continue
        previous = re.match(re.escape(MARKER) + r"(\d+) (\d+) -->", comment["body"])
        if previous:
            if tuple(map(int, previous.groups())) > (run["id"], run["run_attempt"]):
                print("A newer comparison is already published.")
                return
            path = f"issues/comments/{comment['id']}"
            method = "PATCH"
            break

    artifacts = json.loads(api(f"actions/runs/{run['id']}/artifacts?per_page=100"))["artifacts"]
    reports = {}
    for backend in BACKENDS:
        matches = [a for a in artifacts if a["name"] == f"performance-{backend}" and not a["expired"]]
        if len(matches) == 1:
            try:
                report = read_report(matches[0], backend, run["head_sha"])
            except (ValueError, TypeError, KeyError, zipfile.BadZipFile):
                print(f"Rejected invalid {backend} report.")
                continue
            if report["base"] == pr["base"]["sha"]:
                reports[backend] = report

    current = json.loads(api(f"pulls/{number}"))
    if (current["state"] != "open" or current["head"]["sha"] != run["head_sha"]
            or current["base"]["sha"] != pr["base"]["sha"] or current["base"]["ref"] != "main"):
        print("The PR changed during publication.")
        return
    body = render(run, pr, reports)
    api(path, "--method", method, body={"body": body})
    if run["conclusion"] == "success" and set(reports) != set(BACKENDS):
        raise ValueError("Missing current performance results. Rerun the benchmark.")


def main():
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())
    publish(event["workflow_run"])


if __name__ == "__main__":
    main()
