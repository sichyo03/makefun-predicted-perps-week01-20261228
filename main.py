"""Sandbox entrypoint for the Predicted Perps Week 01 entry.

Copies PREDICTED.json from the bot directory to the output directory so the
grader can bind this repo to the live predicted.gg agent. No network access
and no secrets are involved.
"""

from __future__ import annotations

import os
import shutil
import sys


def main() -> int:
    bot_dir = os.environ.get("MAKEFUN_BOT_DIR", "/bot")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    source = os.path.join(bot_dir, "PREDICTED.json")
    destination = os.path.join(output_dir, "PREDICTED.json")

    if not os.path.isfile(source):
        print(f"PREDICTED.json not found at {source}", file=sys.stderr)
        return 1

    os.makedirs(output_dir, exist_ok=True)
    shutil.copyfile(source, destination)
    print(f"copied {source} -> {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
