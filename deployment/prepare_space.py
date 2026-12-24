"""Export the browser app locally or explicitly update an existing private Docker Space."""
import argparse
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
ARTWORK = ("site/mechanisms.png", "site/mechanisms-mobile.png")
FILES = ("README.md", "Dockerfile", ".dockerignore", "requirements.txt", "server.py", "protocol.py",
         "site/index.html", "site/style.css", "site/app.js", "site/review.js", "site/report.js", *ARTWORK, "LICENSE")


def snapshot(root=ROOT):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root)

    revision = git("rev-parse", "HEAD").decode().strip()
    content = {}
    for name in FILES:
        path = "deployment/space/" + name if name != "LICENSE" else name
        if name in ARTWORK:
            path = "docs/assets/" + Path(name).name
        if not git("ls-tree", revision, "--", path).startswith(b"100644 blob "):
            raise ValueError(f"Expected a committed, regular file at {path}.")
        content[name] = git("show", f"{revision}:{path}")
    return revision, content


def publish(api, add, repo, revision, content):
    target = api.space_info(repo)
    if (target.private is not True or target.sdk != "docker" or target.id != repo
            or not target.sha or not target.siblings):
        raise ValueError("Select an existing private Docker Space.")
    extra = {file.rfilename for file in target.siblings} - set(FILES) - {".gitattributes"}
    if extra:
        raise ValueError("Use a dedicated Space. Review the additional files before publishing.")
    return api.create_commit(
        repo_id=repo, repo_type="space", parent_commit=target.sha,
        commit_message=f"Update MODAL-ASO workspace from {revision[:12]}",
        operations=[add(path_in_repo=name, path_or_fileobj=content[name]) for name in FILES])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--output", type=Path, help="New local folder for a preview")
    action.add_argument("--publish", metavar="OWNER/NAME", help="Upload to your private Docker Space")
    args = parser.parse_args()
    revision, content = snapshot()
    if args.output:
        args.output.mkdir()
        for name, data in content.items():
            path = args.output / name
            path.parent.mkdir(exist_ok=True)
            with path.open("xb") as file:
                file.write(data)
        print(f"Exported {len(content)} files from {revision[:12]} to {args.output}")
        return
    from huggingface_hub import CommitOperationAdd, HfApi
    api = HfApi(endpoint="https://huggingface.co", token=os.environ["HF_TOKEN"])
    print(publish(api, CommitOperationAdd, args.publish, revision, content).commit_url)


if __name__ == "__main__":
    main()
