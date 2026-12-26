"""Uploads this folder to a Space of Hugging Face: ``HF_TOKEN=... python demo/publish.py``. PUBLISH.md has the steps."""

from __future__ import annotations

import argparse
import json
import os
import re
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent
ONLY_HERE = ["publish.py", "PUBLISH.md", "__pycache__/*", "*.pyc"]
# The first one is for PRO accounts. A free account can have two Spaces in ZeroGPU, if it is older than 30 days
HARDWARE = ("cpu-basic", "zero-a10g")


def _version(text: str) -> tuple:
    return tuple(int(n) for n in re.findall(r"\d+", text)[:3])


def check_release() -> None:
    """The Space installs musicaiz from PyPI, so the version that it needs has to be there."""
    needed = (HERE / "requirements.txt").read_text().split(">=")[1].strip()
    with urllib.request.urlopen("https://pypi.org/pypi/musicaiz/json", timeout=30) as response:
        published = json.load(response)["info"]["version"]
    if _version(published) < _version(needed):
        raise SystemExit(f"The demo needs musicaiz {needed}, and PyPI has {published}. Publish the release first.")


def create(api, repo: str, private: bool) -> None:
    """Creates the Space if it does not exist, in the first hardware that the account can use."""
    from huggingface_hub.errors import HfHubHTTPError

    if api.repo_exists(repo, repo_type="space"):
        return
    problems = []
    for hardware in HARDWARE:
        try:
            api.create_repo(repo, repo_type="space", space_sdk="gradio", space_hardware=hardware, private=private)
            print(f"Created in {hardware}.")
            return
        except HfHubHTTPError as error:
            if error.response.status_code not in (400, 402, 403):
                raise
            problems.append(f"- {hardware}: {error}")
    raise SystemExit(
        "Hugging Face did not let this account create the Space. The token needs permission to write, and the account "
        "has to be PRO, or be older than 30 days and have its email verified.\n" + "\n".join(problems)
    )


def main() -> None:
    from huggingface_hub import HfApi

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="musicaiz", help="Name of the Space, or owner/name.")
    parser.add_argument("--private", action="store_true", help="Only for a new Space.")
    args = parser.parse_args()
    if not os.environ.get("HF_TOKEN"):
        raise SystemExit("There is no HF_TOKEN. PUBLISH.md says how to get it.")
    check_release()
    api = HfApi(token=os.environ["HF_TOKEN"])
    repo = args.name if "/" in args.name else f"{api.whoami()['name']}/{args.name}"
    create(api, repo, args.private)
    api.upload_folder(
        repo_id=repo, repo_type="space", folder_path=HERE, ignore_patterns=ONLY_HERE, delete_patterns="*",
        commit_message="Update the demo",
    )
    print(f"https://huggingface.co/spaces/{repo}")


if __name__ == "__main__":
    main()
