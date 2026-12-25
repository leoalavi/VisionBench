"""Deploy the demo to a Hugging Face Space, or roll it back.

    python deploy/space/deploy.py --space USER/STAGING     # test here first
    python deploy/space/deploy.py --space USER/LIVE
    python deploy/space/deploy.py --space USER/LIVE --rollback REVISION

Deploys the committed files of HEAD, never the working tree, so local checkpoints
and data cannot be uploaded. Uses the token saved by `hf auth login`.
"""

from __future__ import annotations

import argparse
import io
import subprocess
import tarfile
import tempfile
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[2]


def git(*args: str) -> bytes:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True).stdout


def build(folder: Path) -> str:
    """Export HEAD with the Space's own README header and pinned requirements."""
    with tarfile.open(fileobj=io.BytesIO(git("archive", "HEAD"))) as archive:
        archive.extractall(folder, filter="data")
    space = folder / "deploy" / "space"
    readme = folder / "README.md"
    readme.write_text((space / "header.yml").read_text() + "\n" + readme.read_text())
    (folder / "requirements.txt").write_text((space / "requirements.txt").read_text())
    return f"Deploy VisionBench {git('rev-parse', '--short', 'HEAD').decode().strip()}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--space", required=True, help="Space id, for example user/name")
    parser.add_argument("--rollback", metavar="REVISION",
                        help="redeploy the files of an earlier Space branch, tag or commit")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        if args.rollback:
            snapshot_download(args.space, repo_type="space", revision=args.rollback, local_dir=folder)
            message = f"Roll back to {args.rollback}"
        else:
            message = build(folder)
        # delete_patterns removes files that are no longer part of the demo.
        # Earlier versions stay in the Space's history.
        commit = HfApi().upload_folder(
            repo_id=args.space, repo_type="space", folder_path=folder,
            commit_message=message, delete_patterns="*", ignore_patterns=[".cache/**"],
        )
    print(commit.commit_url)


if __name__ == "__main__":
    main()
