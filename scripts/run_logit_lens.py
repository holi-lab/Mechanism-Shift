#!/usr/bin/env python3
"""Unified CLI dispatcher for AR / DiffuLLaMA / Dream component-wise and layer-wise logit-lens probes (§3.3.3)."""

from __future__ import annotations

import argparse
import subprocess
import sys


MODE_MODULES = {
    "ar": "mechanism_shift.probes.logit_lens.ar",
    "ddm": "mechanism_shift.probes.logit_lens.ddm",
    "dream": "mechanism_shift.probes.logit_lens.dream",
    "components-ar": "mechanism_shift.probes.logit_lens.components_tl",
    "components-ddm": "mechanism_shift.probes.logit_lens.components_ddm",
    "components-dream": "mechanism_shift.probes.logit_lens.components_dream",
    "single-prompt": "mechanism_shift.probes.logit_lens.core",
}


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    p = argparse.ArgumentParser(
        description=__doc__,
        epilog="Pass additional backend-specific flags after the mode (use `-- --help` to inspect backend flags).",
    )
    p.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=sorted(MODE_MODULES.keys()),
        help="Logit-lens extraction backend.",
    )
    return p.parse_known_args()


def main() -> None:
    args, remainder = parse_args()
    module = MODE_MODULES[args.mode]
    cmd = [sys.executable, "-m", module, *remainder]
    raise SystemExit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
