# Copyright 2026 OPPO
# SPDX-License-Identifier: Apache-2.0

"""Build the pinned pi CLI used by Venom."""

import os
from pathlib import Path
import shutil
import subprocess


def main() -> None:
    agent_dir = Path(__file__).resolve().parent
    repo = agent_dir / "pi"
    upstream = "https://github.com/earendil-works/pi"
    revision = (agent_dir / "PI_VERSION").read_text(encoding="utf-8").splitlines()[0]
    npm = shutil.which("npm.cmd" if os.name == "nt" else "npm")
    if npm is None:
        raise SystemExit("Install Node.js with npm before building pi.")

    if not repo.exists():
        subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
    elif not (repo / ".git").exists():
        raise SystemExit(f"Expected a Git checkout at {repo}")

    if subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"{revision}^{{commit}}"],
        cwd=repo,
        stdout=subprocess.DEVNULL,
    ).returncode:
        subprocess.run(["git", "fetch", "--depth=1", upstream, revision], cwd=repo, check=True)
    subprocess.run(["git", "checkout", "--detach", revision], cwd=repo, check=True)

    # Apply the patched dependency before bundling the pinned upstream release.
    subprocess.run(
        [
            npm,
            "pkg",
            "set",
            "dependencies.cross-spawn=7.1.0",
            "--workspace=packages/coding-agent",
            "--workspace=packages/mcp",
        ],
        cwd=repo,
        check=True,
    )
    subprocess.run([npm, "install", "--ignore-scripts"], cwd=repo, check=True)
    subprocess.run([npm, "run", "build"], cwd=repo, check=True)


if __name__ == "__main__":
    main()
