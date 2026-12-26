from __future__ import annotations
import argparse, json
from pathlib import Path
from .scorer import score_task

def main() -> int:
    p=argparse.ArgumentParser(prog="r2s-score")
    sub=p.add_subparsers(dest="cmd", required=True)
    s=sub.add_parser("score"); s.add_argument("--task",required=True); s.add_argument("--prediction",required=True); s.add_argument("--out",required=True)
    a=p.parse_args()
    if a.cmd=="score":
        result=score_task(a.task,a.prediction); Path(a.out).write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8"); print(json.dumps(result,ensure_ascii=False,indent=2)); return 0 if result["status"] in {"PASS","PARTIAL"} else 2
    return 2

if __name__ == "__main__":
    raise SystemExit(main())
