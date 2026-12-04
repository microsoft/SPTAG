#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Licensed under the MIT License.

"""Zero-config Boost.Test auto-discovery for SPTAGTest.

Parses `SPTAGTest --list_content` so any newly added C++ test file or enabled
test case under `Test/src/*.cpp` is automatically discovered and executed in CI
and local runs without editing `.github/workflows/ci.yml`, while never
accidentally enabling `*boost::unit_test::disabled()` cases.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXCLUSIONS = REPO_ROOT / "Tools/ci/test-exclusions.json"


def default_env():
    env = os.environ.copy()
    extra = Path.home() / ".local/sptag-deps/usr/lib/x86_64-linux-gnu"
    if extra.is_dir():
        cur = env.get("LD_LIBRARY_PATH", "")
        if str(extra) not in cur.split(":"):
            env["LD_LIBRARY_PATH"] = f"{extra}:{cur}" if cur else str(extra)
    return env


def parse_boost_list_content(text):
    """Parse `SPTAGTest --list_content` stderr/stdout into suite metadata.

    Returns a list of dicts:
      {
        "suite": str,
        "enabled": bool,
        "cases": [{"name": str, "enabled": bool}, ...]
      }
    """
    suites = []
    current = None
    for raw_line in text.splitlines():
        if not raw_line.strip():
            continue
        # Skip SPTAG instruction-set banner lines such as "[1] 2026-... Using AVX2..."
        if raw_line.lstrip().startswith("["):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        token = raw_line.strip()
        enabled = token.endswith("*")
        clean_name = token[:-1].strip() if enabled else token.strip()
        if not clean_name or " " in clean_name:
            continue
        if indent == 0:
            current = {"suite": clean_name, "enabled": enabled, "cases": []}
            suites.append(current)
        elif indent == 4 and current is not None:
            current["cases"].append({"name": clean_name, "enabled": enabled})
    return suites


def select_boost_selectors(suites, exclusions, mode="unit", only_suites=None):
    """Build exact Boost.Test `--run_test` selectors without activating disabled cases."""
    excluded_suites = set(exclusions.get("excluded_suites", {}).keys())
    excluded_cases = set(exclusions.get("excluded_cases", {}).keys())
    only_set = set(only_suites) if only_suites else None

    selectors = []
    for entry in suites:
        suite = entry["suite"]
        if only_set is not None:
            if suite not in only_set:
                continue
        else:
            if mode == "unit":
                if suite in excluded_suites or suite == "FileIOLayerTest":
                    continue
            elif mode == "dynamic-layer":
                if suite != "FileIOLayerTest":
                    continue

        if not entry["enabled"]:
            continue

        enabled_cases = [
            c["name"] for c in entry["cases"]
            if c["enabled"] and f"{suite}/{c['name']}" not in excluded_cases
        ]
        if not enabled_cases:
            continue

        # Only emit bare `SuiteName` when EVERY child case is enabled and unexcluded;
        # otherwise emit `SuiteName/CaseName` so Boost.Test does not force-enable
        # `*boost::unit_test::disabled()` benchmark cases inside that suite.
        if len(enabled_cases) == len(entry["cases"]):
            selectors.append(suite)
        else:
            for case_name in enabled_cases:
                selectors.append(f"{suite}/{case_name}")
    return selectors


def list_binary_suites(binary):
    proc = subprocess.run(
        [str(Path(binary).resolve()), "--list_content"],
        capture_output=True,
        text=True,
        env=default_env(),
        check=False,
    )
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    suites = parse_boost_list_content(combined)
    if not suites:
        raise RuntimeError(
            f"Failed to parse any Boost.Test suites from {binary} --list_content "
            f"(exit={proc.returncode}):\n{combined}"
        )
    return suites


def default_test_binary():
    exe_suffix = ".exe" if os.name == "nt" else ""
    rust_bin = REPO_ROOT / "target/release" / f"SPTAGTest{exe_suffix}"
    if rust_bin.is_file():
        return rust_bin
    return REPO_ROOT / "Release" / f"SPTAGTest{exe_suffix}"


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=default_test_binary(),
                        help="Path to compiled SPTAGTest executable")
    parser.add_argument("--exclusions", type=Path, default=DEFAULT_EXCLUSIONS,
                        help="JSON file listing legacy non-unit suites/cases to skip")
    parser.add_argument("--mode", choices=("unit", "dynamic-layer", "custom"), default="unit",
                        help="Discovery preset: fast unit suites (excluding FileIOLayerTest), dynamic-layer, or custom")
    parser.add_argument("--only-suite", action="append", default=[],
                        help="Discover all enabled non-excluded cases in specific suite(s)")
    parser.add_argument("--run", action="store_true",
                        help="Execute the discovered tests immediately instead of only printing --run_test")
    parser.add_argument("--working-dir", type=Path, default=None,
                        help="Working directory when --run is set (defaults to binary parent dir)")
    parser.add_argument("--log-level", default="test_suite")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    exclusions = json.loads(args.exclusions.read_text(encoding="utf-8")) if args.exclusions.is_file() else {}
    suites = list_binary_suites(args.binary)
    selectors = select_boost_selectors(
        suites,
        exclusions,
        mode="custom" if args.only_suite else args.mode,
        only_suites=args.only_suite or None,
    )
    if not selectors:
        print("ERROR: No enabled test cases matched discovery criteria.", file=sys.stderr)
        return 1

    run_filter = ":".join(selectors)
    if not args.run:
        print(run_filter)
        return 0

    cwd = (args.working_dir or args.binary.resolve().parent).resolve()
    cwd.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(args.binary.resolve()),
        f"--run_test={run_filter}",
        f"--log_level={args.log_level}",
        "--color_output=no",
    ]
    print(f"Discovered {len(selectors)} Boost.Test selector(s): {run_filter}", flush=True)
    completed = subprocess.run(cmd, cwd=cwd, env=default_env(), check=False)
    return completed.returncode


if __name__ == "__main__":
    sys.exit(main())
