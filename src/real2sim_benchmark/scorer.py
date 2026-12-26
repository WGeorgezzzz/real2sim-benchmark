from __future__ import annotations
import json
from pathlib import Path
import math
from .metrics import aggregate, depth_mae_mm, mask_iou, psnr, read_image, read_mask, ssim

def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))

def score_photo(task_dir: Path, prediction_dir: Path, task: dict) -> dict:
    ref_dir = task_dir / task.get("photo", {}).get("reference_dir", "hidden/photo")
    pred_dir = prediction_dir / task.get("photo", {}).get("prediction_dir", "photo")
    refs = sorted(ref_dir.glob("*.png")) + sorted(ref_dir.glob("*.jpg"))
    rows, missing = [], []
    for ref in refs:
        pred = pred_dir / ref.name
        if not pred.exists():
            missing.append(ref.name); continue
        a, b = read_image(ref), read_image(pred)
        if a.shape != b.shape:
            missing.append(f"{ref.name}:shape"); continue
        rows.append({"frame": ref.name, "psnr_db": psnr(a,b), "ssim": ssim(a,b)})
    result = {"reference_count": len(refs), "covered_count": len(rows), "missing": missing, "frames": rows}
    result["psnr_db"] = aggregate([r["psnr_db"] for r in rows])
    result["ssim"] = aggregate([r["ssim"] for r in rows if r["ssim"] is not None])
    result["status"] = "PASS" if refs and not missing else ("PARTIAL" if rows else "NOT_SCORED")
    return result

def score_policy(prediction_dir: Path) -> dict:
    p = prediction_dir / "policy.json"
    if not p.exists(): return {"status":"NOT_SCORED", "reason":"policy.json missing"}
    d = load_json(p)
    real = d.get("real_success", [])
    sim = d.get("sim_success", [])
    out = {"status":"PASS" if real and sim and len(real)==len(sim) else "PARTIAL", "real_success":real, "sim_success":sim, "n":min(len(real),len(sim))}
    if real and sim and len(real)==len(sim):
        out["real_rate"] = float(sum(real) / len(real))
        out["sim_rate"] = float(sum(sim) / len(sim))
        out["absolute_rate_error"] = abs(out["real_rate"] - out["sim_rate"])
    return out

def score_geometry(task_dir: Path, prediction_dir: Path, task: dict) -> dict:
    cfg = task.get("geometry", {})
    ref_dir = task_dir / cfg.get("reference_mask_dir", "hidden/masks")
    pred_dir = prediction_dir / cfg.get("prediction_mask_dir", "geometry/masks")
    refs = sorted(ref_dir.glob("*.png"))
    rows, missing = [], []
    for ref in refs:
        pred = pred_dir / ref.name
        if not pred.exists():
            missing.append(ref.name); continue
        rows.append({"frame": ref.name, "mask_iou": mask_iou(read_mask(ref), read_mask(pred))})
    return {"reference_count":len(refs), "covered_count":len(rows), "missing":missing,
            "mask_iou":aggregate([r["mask_iou"] for r in rows]), "frames":rows,
            "status":"PASS" if refs and not missing else ("PARTIAL" if rows else "NOT_SCORED")}

def score_replay(task_dir: Path, prediction_dir: Path, task: dict) -> dict:
    cfg = task.get("replay", {})
    ref_path = task_dir / cfg.get("reference_trajectory", "hidden/replay/trajectory.json")
    pred_path = prediction_dir / cfg.get("prediction_trajectory", "replay/trajectory.json")
    if not ref_path.exists() or not pred_path.exists():
        return {"status":"NOT_SCORED", "reason":"trajectory reference or prediction missing"}
    ref, pred = load_json(ref_path), load_json(pred_path)
    key = cfg.get("key", "eef_xyz")
    rr, pp = ref.get(key, []), pred.get(key, [])
    n = min(len(rr), len(pp))
    if n == 0: return {"status":"NOT_SCORED", "reason":f"no samples for {key}"}
    errors = [math.sqrt(sum((float(a)-float(b))**2 for a,b in zip(rr[i], pp[i]))) for i in range(n)]
    return {"status":"PASS" if n==len(rr)==len(pp) else "PARTIAL", "key":key,
            "reference_count":len(rr), "covered_count":n, "rmse_m":float(math.sqrt(sum(e*e for e in errors)/n)),
            "max_error_m":float(max(errors))}

def score_task(task_path: str | Path, prediction_dir: str | Path) -> dict:
    task_path, prediction_dir = Path(task_path), Path(prediction_dir)
    task = load_json(task_path)
    task_dir = task_path.parent
    out = {"schema":"real2sim-benchmark/result/0.1", "task_id":task["task_id"], "method":load_json(prediction_dir/"prediction.json").get("method", "unknown"), "tracks":{}}
    if "photo" in task.get("tracks", []): out["tracks"]["photo"] = score_photo(task_dir, prediction_dir, task)
    if "geometry" in task.get("tracks", []): out["tracks"]["geometry"] = score_geometry(task_dir, prediction_dir, task)
    if "replay" in task.get("tracks", []): out["tracks"]["replay"] = score_replay(task_dir, prediction_dir, task)
    if "policy" in task.get("tracks", []): out["tracks"]["policy"] = score_policy(prediction_dir)
    statuses=[v.get("status") for v in out["tracks"].values()]
    out["status"] = "PASS" if statuses and all(s=="PASS" for s in statuses) else ("PARTIAL" if any(s in {"PASS","PARTIAL"} for s in statuses) else "NOT_SCORED")
    return out
