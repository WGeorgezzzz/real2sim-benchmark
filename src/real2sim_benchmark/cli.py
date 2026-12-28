from __future__ import annotations

import argparse
import json
from pathlib import Path

from .integrity import validate_bundle
from .report import build_comparison_report
from .scorer import score_task
from .synthetic_suite import run_synthetic_selftest


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(prog="r2s-score", description="Real2Sim Benchmark v1.0 CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate", help="Validate task and optional prediction bundle integrity")
    v.add_argument("--task", required=True)
    v.add_argument("--prediction", default=None)
    v.add_argument("--out", default=None)

    s = sub.add_parser("score", help="Score one task/prediction pair")
    s.add_argument("--task", required=True)
    s.add_argument("--prediction", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--profile", default=None)
    s.add_argument("--no-lpips", action="store_true")

    b = sub.add_parser("batch", help="Batch-score a suite manifest JSON")
    b.add_argument("--manifest", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--profile", default=None)
    b.add_argument("--strict", action="store_true")
    b.add_argument("--no-lpips", action="store_true")

    c = sub.add_parser("compare", help="Build JSON/Markdown/HTML comparison report from result JSON files")
    c.add_argument("--results", nargs="+", required=True)
    c.add_argument("--out-json", default=None)
    c.add_argument("--out-md", default=None)
    c.add_argument("--out-html", default=None)
    c.add_argument("--title", default="Real2Sim Benchmark Comparison")

    st = sub.add_parser("selftest", help="Run deterministic 6-method synthetic selftest suite")
    st.add_argument("--out-dir", required=True)

    a = p.parse_args()

    if a.cmd == "validate":
        report = validate_bundle(a.task, prediction_dir=a.prediction)
        if a.out:
            _write_json(Path(a.out), report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0 if report.get("ok") else 1

    if a.cmd == "score":
        result = score_task(
            a.task,
            a.prediction,
            profile=a.profile,
            compute_lpips=not a.no_lpips,
        )
        _write_json(Path(a.out), result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        status = result.get("status")
        if status == "PASS":
            return 0
        if status == "FAIL":
            return 1
        return 2

    if a.cmd == "batch":
        manifest_path = Path(a.manifest)
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        entries = raw["items"] if isinstance(raw, dict) and "items" in raw else raw
        results: list[dict] = []
        for entry in entries:
            task_p = Path(entry["task"])
            pred_p = Path(entry["prediction"])
            if not task_p.is_absolute():
                task_p = manifest_path.parent / task_p
            if not pred_p.is_absolute():
                pred_p = manifest_path.parent / pred_p
            entry_profile = entry.get("profile") or a.profile
            res = score_task(
                task_p,
                pred_p,
                profile=entry_profile,
                compute_lpips=not a.no_lpips,
            )
            if entry.get("out"):
                out_p = Path(entry["out"])
                if not out_p.is_absolute():
                    out_p = manifest_path.parent / out_p
                _write_json(out_p, res)
            results.append(res)

        pass_count = sum(1 for r in results if r.get("status") == "PASS")
        fail_count = sum(1 for r in results if r.get("status") == "FAIL")
        partial_count = sum(1 for r in results if r.get("status") == "PARTIAL")
        not_scored_count = sum(1 for r in results if r.get("status") == "NOT_SCORED")
        scored_count = pass_count + fail_count + partial_count

        summary = {
            "schema": "real2sim-benchmark/batch/1.0",
            "total": len(results),
            "scored_count": scored_count,
            "pass_count": pass_count,
            "fail_count": fail_count,
            "partial_count": partial_count,
            "not_scored_count": not_scored_count,
            "profile": a.profile,
            "strict": bool(a.strict),
            "results": results,
        }
        _write_json(Path(a.out), summary)
        print(json.dumps({k: v for k, v in summary.items() if k != "results"}, ensure_ascii=False, indent=2))
        if scored_count == 0:
            return 2
        if a.strict and pass_count != len(results):
            return 1
        return 0

    if a.cmd == "compare":
        summary = build_comparison_report(
            [Path(x) for x in a.results],
            out_json=Path(a.out_json) if a.out_json else None,
            out_md=Path(a.out_md) if a.out_md else None,
            out_html=Path(a.out_html) if a.out_html else None,
            title=a.title,
        )
        print(
            json.dumps(
                {
                    "schema": summary["schema"],
                    "title": summary["title"],
                    "counts": summary["counts"],
                    "out_json": a.out_json,
                    "out_md": a.out_md,
                    "out_html": a.out_html,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    if a.cmd == "selftest":
        summary = run_synthetic_selftest(a.out_dir)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if summary.get("ok") else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
