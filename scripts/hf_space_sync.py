"""Validate and publish a reviewed, allowlisted static demo. Never delete Hub files."""
import argparse
import hashlib
from html.parser import HTMLParser
import json
import os
import re
from pathlib import Path
import subprocess
import tempfile
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import yaml

ROOT = Path(__file__).resolve().parents[1] / "huggingface" / "space"
REPO = "bkullukcu/SemanticAVAS"
FILES = ["LICENSE","README.md","index.html"]
REQUIRED_JOBS = {"test (ubuntu-latest, 3.10)", "test (ubuntu-latest, 3.12)",
                 "test (ubuntu-latest, 3.13)", "test (windows-latest, 3.12)",
                 "test (macos-latest, 3.12)", "build"}


_PUBLIC_BOUNDARY = re.compile("|".join((
    r"\bsoft" r"warex\b", r"\bsoft" r"x\b",
    r"\b[a-z]{2,12}-d-\d{2}-\d{4,}\b",
    r"\bmanu" r"script(?:s)?\b", r"\bref" r"eree(?:s)?\b",
    r"\breview" r"er(?:s)?\b", r"\breview" r"er[_-]",
    r"\breview[_ -]+" r"response\b",
    r"\bpeer[_ -]+review[_ -]+" r"revision\b",
    r"\bmajor[_ -]+" r"revision\b",
    r"\bpaper[_ -]+(?:sub" r"mission|review|re" r"buttal)\b",
    r"\b(?:journal|editorial)[_ -]+(?:sub" r"mission|decision|response)\b",
    r"\bre" r"buttal\b", r"\bre" r"submission\b",
)), re.IGNORECASE)


def verify_public_text(name, content):
    if _PUBLIC_BOUNDARY.search(name) or _PUBLIC_BOUNDARY.search(content):
        raise ValueError("Non-public terminology detected in Space payload")


def validate():
    if not ROOT.is_dir() or ROOT.is_symlink() or ROOT.parent.is_symlink():
        raise ValueError("Missing or invalid huggingface/space directory")
    entries = list(ROOT.iterdir())
    if {p.name for p in entries} != set(FILES):
        raise ValueError("Unexpected or missing Space files; check the explicit allowlist")
    if any(not p.is_file() or p.is_symlink() or not 0 < p.stat().st_size <= 2_000_000 for p in entries):
        raise ValueError("Invalid Space file, symlink, or size")
    for p in entries:
        verify_public_text(p.name, p.read_text(encoding="utf-8"))
    parts = (ROOT / "README.md").read_text(encoding="utf-8").split("---", 2)
    if len(parts) != 3 or parts[0].strip():
        raise ValueError("Missing README YAML metadata")
    meta = yaml.safe_load(parts[1])
    if meta.get("sdk") != "static" or meta.get("app_file") != "index.html" or meta.get("license") != "mit":
        raise ValueError("Unexpected SDK, entrypoint, or license")
    if len(meta.get("short_description", "")) > 60:
        raise ValueError("Short description exceeds 60 characters")
    class Scripts(HTMLParser):
        def __init__(self):
            super().__init__()
            self.active = False
            self.buffer = []
            self.blocks = []
        def handle_starttag(self, tag, attrs):
            if tag != "script":
                return
            attrs = dict(attrs)
            if "src" in attrs:
                if attrs["src"] not in FILES or not attrs["src"].endswith(".js"):
                    raise ValueError("Unreviewed script dependency")
            else:
                self.active = True
                self.buffer = []
        def handle_data(self, data):
            if self.active:
                self.buffer.append(data)
        def handle_endtag(self, tag):
            if tag == "script" and self.active:
                self.blocks.append("".join(self.buffer))
                self.active = False
    parser = Scripts()
    parser.feed((ROOT / "index.html").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        for i, block in enumerate(parser.blocks):
            p = Path(tmp) / f"inline-{i}.js"
            p.write_text(block, encoding="utf-8")
            subprocess.run(["node", "--check", str(p)], check=True)
    for name in FILES:
        if name.endswith(".js"):
            subprocess.run(["node", "--check", str(ROOT / name)], check=True)
    if "test_engine.js" in FILES:
        subprocess.run(["node", "test_engine.js"], cwd=ROOT, check=True)
    print("Validated explicit payload, metadata and JavaScript syntax.")


def verify_trigger(event_name, ref, sha, repository, payload):
    if repository != REPO or ref != "refs/heads/main":
        raise RuntimeError("Only the expected main branch may deploy")
    if event_name == "workflow_dispatch":
        return
    if event_name != "workflow_run":
        raise RuntimeError("Unexpected deployment trigger")
    run = payload.get("workflow_run") or {}
    if not (
        run.get("name") == "Tests"
        and run.get("path") == ".github/workflows/ci.yml"
        and run.get("event") == "push"
        and run.get("status") == "completed"
        and run.get("conclusion") == "success"
        and run.get("head_branch") == "main"
        and run.get("head_sha") == sha
        and (run.get("head_repository") or {}).get("full_name") == REPO
        and (run.get("repository") or {}).get("full_name") == REPO
    ):
        raise RuntimeError("Untrusted or stale upstream CI event")


def verify_main():
    sha = os.environ["GITHUB_SHA"]
    with open(os.environ["GITHUB_EVENT_PATH"], encoding="utf-8") as event_file:
        payload = json.load(event_file)
    verify_trigger(os.environ["GITHUB_EVENT_NAME"], os.environ["GITHUB_REF"],
                   sha, os.environ["GITHUB_REPOSITORY"], payload)
    main = subprocess.check_output(["git", "ls-remote", "origin", "refs/heads/main"], text=True).split()
    if not main or main[0] != sha:
        raise RuntimeError("Only the current main commit may be deployed")
    if subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() != sha:
        raise RuntimeError("Checkout does not match the workflow SHA")

def github_api(path, query=None):
    url = "https://api.github.com/repos/" + REPO + "/" + path
    if query:
        url += "?" + urlencode(query)
    req = Request(url, headers={"Authorization": "Bearer " + os.environ["GH_TOKEN"],
                                "Accept": "application/vnd.github+json",
                                "User-Agent": "space-release-sync",
                                "X-GitHub-Api-Version": "2022-11-28"})
    with urlopen(req, timeout=30) as resp:
        return json.load(resp)

def verify_ci():
    verify_main()
    sha = os.environ["GITHUB_SHA"]
    data = github_api("actions/workflows/ci.yml/runs", {"head_sha": sha, "branch": "main", "event": "push", "per_page": 100})
    runs = [r for r in data["workflow_runs"] if r["head_sha"] == sha and r["head_branch"] == "main" and r["event"] == "push"]
    if not runs or data["total_count"] > 100:
        raise RuntimeError("Missing or ambiguous exact-SHA main CI history")
    run = max(runs, key=lambda r: (r["created_at"], r["id"]))
    if run["status"] != "completed" or run["conclusion"] != "success":
        raise RuntimeError("Latest exact-SHA main CI is not fully successful; retry after CI")
    data = github_api(f"actions/runs/{run['id']}/jobs", {"per_page": 100, "filter": "latest"})
    jobs = data["jobs"]
    if data["total_count"] != len(jobs) or not REQUIRED_JOBS <= {j["name"] for j in jobs}:
        raise RuntimeError("Missing or incomplete required CI contexts")
    if any(j["status"] != "completed" or j["conclusion"] != "success" for j in jobs):
        raise RuntimeError("At least one CI job did not succeed")
    print(f"Verified exact-SHA main CI run {run['id']} ({len(jobs)} jobs).")

def changes_at(api, revision):
    from huggingface_hub import hf_hub_download
    remote = set(api.list_repo_files(REPO, repo_type="space", revision=revision, token=False))
    result = []
    for name in FILES:
        local = ROOT / name
        if name not in remote:
            result.append(name)
            continue
        old = Path(hf_hub_download(REPO, name, repo_type="space", revision=revision, token=False))
        if hashlib.sha256(old.read_bytes()).digest() != hashlib.sha256(local.read_bytes()).digest():
            result.append(name)
    return result

def plan():
    from huggingface_hub import HfApi
    verify_ci()
    api = HfApi()
    sha = api.repo_info(REPO, repo_type="space", revision="main", token=False).sha
    if not sha:
        raise RuntimeError("Missing Hub revision")
    changed = changes_at(api, sha)
    print(f"Hub revision: {sha}; changed files: {', '.join(changed) or 'none'}")
    print("No files will be deleted.")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
        print(f"remote_sha={sha}", file=out)
        print(f"has_changes={'true' if changed else 'false'}", file=out)

def publish():
    from huggingface_hub import HfApi, CommitOperationAdd
    verify_ci()
    validate()
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("Configure the environment secret HF_TOKEN")
    api = HfApi()
    parent = os.environ["HF_PARENT_SHA"]
    if api.repo_info(REPO, repo_type="space", revision="main", token=False).sha != parent:
        raise RuntimeError("Hub changed since plan; rerun and review")
    changed = changes_at(api, parent)
    if not changed:
        print("Already synchronized.")
        return
    verify_main()
    info = api.create_commit(
        repo_id=REPO, repo_type="space", revision="main", token=token,
        parent_commit=parent,
        operations=[CommitOperationAdd(path_in_repo=n, path_or_fileobj=ROOT / n) for n in changed],
        commit_message=f"Sync reviewed Space from GitHub {os.environ['GITHUB_SHA'][:12]}",
        commit_description=f"Source: https://github.com/{REPO}/commit/{os.environ['GITHUB_SHA']}",
    )
    print(f"Hub commit: {info.commit_url}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["validate", "plan", "publish"])
    mode = p.parse_args().mode
    if mode == "validate":
        validate()
    elif mode == "plan":
        plan()
    else:
        publish()
