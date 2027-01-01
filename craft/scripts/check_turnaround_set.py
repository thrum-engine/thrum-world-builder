"""Standalone CLI to measure a 10-view turnaround set for same-pose & same-body consistency.

Examples:
  .venv/bin/python scripts/check_turnaround_set.py workspace/mara-makehuman-10view
  .venv/bin/python scripts/check_turnaround_set.py workspace/ciara-makehuman-10view
  .venv/bin/python scripts/check_turnaround_set.py workspace/playground/cohort_henrik
  .venv/bin/python scripts/check_turnaround_set.py workspace/turnaround-mannequin --views-dir workspace/turnaround-mannequin --prefix mannequin_

Exit code: 0 on PASS, 2 on FAIL. No override flag exists.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from thrum_pipeline.playground.turnaround_check import ALL_VIEWS, check_turnaround_set


def resolve_views_and_baseline(
    target_dir: Path,
    *,
    views_dir: Path | None = None,
    prefix: str = "",
    hero_baseline: Path | None = None,
) -> tuple[dict[str, Path], Path | None]:
    target_dir = target_dir.resolve()
    view_paths: dict[str, Path] = {}

    if views_dir is not None:
        vdir = views_dir.resolve()
        for v in ALL_VIEWS:
            p = vdir / f"{prefix}{v}.png"
            if p.is_file():
                view_paths[v] = p
    elif (target_dir / "views").is_dir():
        vdir = target_dir / "views"
        for v in ALL_VIEWS:
            p = vdir / f"{prefix}{v}.png"
            if p.is_file():
                view_paths[v] = p
    elif (target_dir / "project.json").is_file():
        proj = json.loads((target_dir / "project.json").read_text(encoding="utf-8"))
        by_id = {g["id"]: g["image_relpath"] for g in proj.get("generations", [])}
        slots = proj.get("turnaround_slots", {})
        for v in ALL_VIEWS:
            gid = slots.get(v)
            if gid and gid in by_id:
                p = target_dir / by_id[gid]
                if p.is_file():
                    view_paths[v] = p
    else:
        for v in ALL_VIEWS:
            p = target_dir / f"{prefix}{v}.png"
            if p.is_file():
                view_paths[v] = p

    baseline = hero_baseline
    if baseline is None:
        cand = target_dir / "refs" / "hero_nude_baseline.png"
        if cand.is_file():
            baseline = cand
    return view_paths, baseline


def format_report(label: str, rep: dict) -> str:
    lines: list[str] = []
    status = "PASS" if rep["passed"] else "FAIL"
    lines.append(f"=== Turnaround Check: {label} | {status} ===")
    pose = rep["pose"]
    lines.append("Mirror outline pairs (1.7 m height, feet ignored, limit: med <= 3.0 mm, p90 <= 12.0 mm):")
    for key, pr in pose["mirror"]["pairs"].items():
        st = "PASS" if pr["passed"] else "FAIL"
        if "median_mm" in pr:
            lines.append(
                f"  {key:24s} [{st}]  med={pr['median_mm']:6.2f} mm  p90={pr['p90_mm']:6.2f} mm  shift={pr['shift_mm']:+6.2f} mm  size={pr['size_pct']:+.1f}%"
            )
        else:
            lines.append(f"  {key:24s} [{st}]  {pr.get('reason', 'failed')}")

    chin = pose["chin"]
    cst = "PASS" if chin["passed"] else "FAIL"
    lines.append(f"Chin height (limit <= {chin['max_spread_mm']:.1f} mm spread): [{cst}] spread={chin['spread_mm']} mm")
    if chin["y_mm"]:
        lines.append("  " + "  ".join(f"{k}={v:.1f}" for k, v in chin["y_mm"].items()))

    for label_l, key in (("Elbow height", "elbows"), ("Wrist height", "wrists")):
        lb = pose[key]
        lst = "PASS" if lb["passed"] else "FAIL"
        lines.append(
            f"{label_l} (spread <= {lb['max_spread_mm']:.1f} mm, front-vs-side <= {lb['max_front_side_mm']:.1f} mm): "
            f"[{lst}] L_spread={lb['left_spread_mm']} mm  R_spread={lb['right_spread_mm']} mm  "
            f"front_vs_side={lb['front_vs_side_mm']} mm (front={lb['front_med_mm']}, side={lb['side_med_mm']})"
        )
        if lb["left_y_mm"]:
            lines.append("  L: " + "  ".join(f"{k}={v:.1f}" for k, v in lb["left_y_mm"].items()))
        if lb["right_y_mm"]:
            lines.append("  R: " + "  ".join(f"{k}={v:.1f}" for k, v in lb["right_y_mm"].items()))

    if pose["missing_views"]:
        lines.append(f"Missing views: {pose['missing_views']}")
    if pose["margin_failures"]:
        lines.append(f"Margin failures: {pose['margin_failures']}")

    body = rep.get("body")
    if body is None:
        lines.append("Same body (neck/waist/hip <= 3.0%): SKIPPED (no hero baseline)")
    else:
        bst = "PASS" if body["passed"] else "FAIL"
        lines.append(f"Same body (limit <= ±{body.get('max_delta_pct', 3.0):.1f}% vs baseline): [{bst}]")
        for part in ("neck", "waist", "hip"):
            if part in body:
                it = body[part]
                pst = "PASS" if it["passed"] else "FAIL"
                lines.append(
                    f"  {part:6s} [{pst}]  baseline={it['baseline_mm']:6.1f} mm  "
                    f"posed={it['posed_mm']:6.1f} mm  delta={it['delta_pct']:+6.2f}%"
                )

    if rep["blocking_reasons"]:
        lines.append("Blocking reasons:")
        for r in rep["blocking_reasons"]:
            lines.append(f"  - {r}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check 10-view turnaround pose and body consistency (no overrides).")
    ap.add_argument("target_dir", type=Path, help="Character/turnaround directory")
    ap.add_argument("--views-dir", type=Path, default=None, help="Explicit directory containing view PNGs")
    ap.add_argument("--prefix", default="", help="Optional filename prefix (e.g. mannequin_)")
    ap.add_argument("--hero-baseline", type=Path, default=None, help="Optional hairless nude hero baseline PNG")
    ap.add_argument("--json", action="store_true", help="Emit JSON report")
    args = ap.parse_args(argv)

    view_paths, baseline = resolve_views_and_baseline(
        args.target_dir,
        views_dir=args.views_dir,
        prefix=args.prefix,
        hero_baseline=args.hero_baseline,
    )
    rep = check_turnaround_set(view_paths, hero_baseline_path=baseline)
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(format_report(args.target_dir.name, rep))
    return 0 if rep["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
