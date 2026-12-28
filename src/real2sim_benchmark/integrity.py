from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import Any

from jsonschema import Draft202012Validator

_SCHEMAS_DIR = Path(__file__).resolve().parents[2] / "schemas"
_VALIDATOR_CACHE: dict[str, Draft202012Validator] = {}
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _get_validator(schema_filename: str) -> Draft202012Validator:
    validator = _VALIDATOR_CACHE.get(schema_filename)
    if validator is None:
        schema_path = _SCHEMAS_DIR / schema_filename
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        validator = Draft202012Validator(schema)
        _VALIDATOR_CACHE[schema_filename] = validator
    return validator


def _validate_with_schema(payload: dict[str, Any], schema_filename: str) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {"ok": False, "errors": [f"Expected JSON object for {schema_filename}"]}
    try:
        validator = _get_validator(schema_filename)
    except Exception as exc:
        return {"ok": False, "errors": [f"Failed to load schema {schema_filename}: {exc}"]}
    errors: list[str] = []
    for err in sorted(validator.iter_errors(payload), key=lambda e: list(e.absolute_path)):
        loc = "/".join(str(p) for p in err.absolute_path) or "$"
        errors.append(f"{loc}: {err.message}")
    return {"ok": len(errors) == 0, "errors": errors}


def validate_task_schema(task: dict[str, Any]) -> dict[str, Any]:
    return _validate_with_schema(task, "task.schema.json")


def validate_prediction_schema(pred_meta: dict[str, Any]) -> dict[str, Any]:
    return _validate_with_schema(pred_meta, "prediction.schema.json")


def _normalize_manifest_relpath(raw_rel: str) -> str | None:
    if not isinstance(raw_rel, str):
        return None
    cleaned = raw_rel.strip().replace("\\", "/")
    if not cleaned:
        return None
    # Reject Windows drive letters (e.g. C:/...) and POSIX absolute paths
    if cleaned.startswith("/") or (len(cleaned) >= 2 and cleaned[1] == ":"):
        return None
    if "\x00" in cleaned:
        return None
    parts = [p for p in cleaned.split("/") if p not in ("", ".")]
    if not parts or any(p == ".." for p in parts):
        return None
    return PurePosixPath(*parts).as_posix()


def _is_within(base_resolved: Path, candidate_resolved: Path) -> bool:
    try:
        candidate_resolved.relative_to(base_resolved)
        return True
    except ValueError:
        return False


def verify_prediction_manifest(
    prediction_dir: Path,
    pred_meta: dict[str, Any],
    *,
    require_manifest: bool = True,
    scored_relpaths: set[str] | None = None,
) -> dict[str, Any]:
    pred_dir_resolved = prediction_dir.resolve()
    norm_scored: set[str] = set()
    if scored_relpaths:
        for rp in scored_relpaths:
            nrp = _normalize_manifest_relpath(rp)
            if nrp is not None:
                norm_scored.add(nrp)

    entries = pred_meta.get("files") if isinstance(pred_meta, dict) else None
    present = isinstance(entries, list)
    mismatches: list[dict[str, str]] = []
    errors: list[str] = []
    unlisted_scored_files: list[str] = []

    other_files_exist = False
    if prediction_dir.is_dir():
        for p in prediction_dir.rglob("*"):
            if p.is_file() and p.resolve() != (pred_dir_resolved / "prediction.json").resolve():
                other_files_exist = True
                break

    if not present:
        if require_manifest:
            errors.append("manifest_missing_or_invalid: prediction.json must contain a 'files' list")
        return {
            "present": False,
            "required": bool(require_manifest),
            "checked_count": 0,
            "expected_count": 0,
            "ok": not require_manifest,
            "mismatches": mismatches,
            "unlisted_scored_files": sorted(norm_scored),
            "errors": errors,
        }

    if require_manifest and len(entries) == 0 and (norm_scored or other_files_exist):
        errors.append("manifest_empty: 'files' list is empty while prediction files exist")

    checked = 0
    listed_paths: set[str] = set()
    seen_hashes: dict[str, str] = {}

    for item in entries:
        if not isinstance(item, dict) or "path" not in item or "sha256" not in item:
            mismatches.append({"path": str(item), "reason": "malformed_entry"})
            continue

        raw_rel = str(item["path"])
        exp = str(item["sha256"]).strip().lower()
        norm_rel = _normalize_manifest_relpath(raw_rel)
        if norm_rel is None:
            mismatches.append({"path": raw_rel, "reason": "invalid_or_traversal_path"})
            continue

        if not _HEX64_RE.match(exp):
            mismatches.append({"path": norm_rel, "reason": "invalid_sha256_format"})
            continue

        if norm_rel in seen_hashes:
            if seen_hashes[norm_rel] != exp:
                mismatches.append({"path": norm_rel, "reason": "duplicate_path_conflicting_hash"})
            else:
                errors.append(f"duplicate_manifest_entry: {norm_rel}")
            continue
        seen_hashes[norm_rel] = exp
        listed_paths.add(norm_rel)

        target = prediction_dir / Path(*norm_rel.split("/"))
        try:
            target_resolved = target.resolve()
        except Exception:
            mismatches.append({"path": norm_rel, "reason": "path_resolution_failed"})
            continue

        if not _is_within(pred_dir_resolved, target_resolved):
            mismatches.append({"path": raw_rel, "reason": "path_escapes_prediction_dir"})
            continue

        if not target_resolved.is_file():
            mismatches.append({"path": norm_rel, "reason": "missing_file"})
            continue

        checked += 1
        actual = sha256_file(target_resolved).lower()
        if actual != exp:
            mismatches.append(
                {
                    "path": norm_rel,
                    "reason": "sha256_mismatch",
                    "expected": exp,
                    "actual": actual,
                }
            )

    if norm_scored:
        unlisted_scored_files = sorted(norm_scored - listed_paths)
        if unlisted_scored_files:
            errors.append(
                f"unlisted_scored_files: {len(unlisted_scored_files)} scored file(s) missing from manifest"
            )

    ok = (len(mismatches) == 0) and (len(unlisted_scored_files) == 0) and (len(errors) == 0)
    return {
        "present": True,
        "required": bool(require_manifest),
        "checked_count": checked,
        "expected_count": len(entries),
        "ok": ok,
        "mismatches": mismatches,
        "unlisted_scored_files": unlisted_scored_files,
        "errors": errors,
    }


def _resolve_dir(base_dir: Path, raw_path: str | None) -> Path | None:
    if not raw_path:
        return None
    p = Path(raw_path)
    return p if p.is_absolute() else (base_dir / p)


def _list_files_rel(root: Path) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    if not root.is_dir():
        return out
    root_resolved = root.resolve()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            try:
                rel = p.resolve().relative_to(root_resolved).as_posix()
            except ValueError:
                rel = p.relative_to(root).as_posix()
            out.append((rel, p))
    return out


def check_split_leakage(task_dir: Path, task: dict[str, Any]) -> dict[str, Any]:
    vis_dir = _resolve_dir(task_dir, task.get("visible_dir"))
    hid_dir = _resolve_dir(task_dir, task.get("hidden_dir"))

    vis_exists = vis_dir is not None and vis_dir.is_dir()
    hid_exists = hid_dir is not None and hid_dir.is_dir()

    vis_files = _list_files_rel(vis_dir) if vis_exists and vis_dir is not None else []
    hid_files = _list_files_rel(hid_dir) if hid_exists and hid_dir is not None else []

    if not (vis_exists and hid_exists) or vis_dir is None or hid_dir is None:
        return {
            "checked": False,
            "ok": True,
            "visible_count": len(vis_files),
            "hidden_count": len(hid_files),
            "duplicate_hashes": [],
            "duplicate_relpaths": [],
            "errors": [],
        }

    if vis_dir.resolve() == hid_dir.resolve() and (vis_files or hid_files):
        return {
            "checked": True,
            "ok": False,
            "visible_count": len(vis_files),
            "hidden_count": len(hid_files),
            "duplicate_hashes": [],
            "duplicate_relpaths": [],
            "errors": ["visible_and_hidden_same_dir"],
        }

    vis_by_hash: dict[str, list[str]] = {}
    vis_relpaths: set[str] = set()
    for rel, path in vis_files:
        vis_relpaths.add(rel)
        h = sha256_file(path)
        vis_by_hash.setdefault(h, []).append(rel)

    duplicate_hashes: list[dict[str, str]] = []
    duplicate_relpaths: list[str] = []
    for rel, path in hid_files:
        if rel in vis_relpaths:
            duplicate_relpaths.append(rel)
        h = sha256_file(path)
        if h in vis_by_hash:
            for vrel in vis_by_hash[h]:
                duplicate_hashes.append({"sha256": h, "visible": vrel, "hidden": rel})

    errors: list[str] = []
    if duplicate_hashes:
        errors.append(f"duplicate_content_across_splits: {len(duplicate_hashes)} match(es)")
    if duplicate_relpaths:
        errors.append(f"duplicate_relpaths_across_splits: {len(duplicate_relpaths)} collision(s)")

    return {
        "checked": True,
        "ok": len(duplicate_hashes) == 0 and len(duplicate_relpaths) == 0,
        "visible_count": len(vis_files),
        "hidden_count": len(hid_files),
        "duplicate_hashes": duplicate_hashes,
        "duplicate_relpaths": sorted(duplicate_relpaths),
        "errors": errors,
    }


def validate_bundle(
    task_path: str | Path,
    prediction_dir: str | Path | None = None,
) -> dict[str, Any]:
    task_p = Path(task_path)
    if not task_p.is_file():
        return {
            "ok": False,
            "schema_check": {"ok": False, "errors": [f"task file not found: {task_p}"]},
            "prediction_schema_check": None,
            "leakage_check": {
                "checked": False,
                "ok": False,
                "visible_count": 0,
                "hidden_count": 0,
                "duplicate_hashes": [],
                "duplicate_relpaths": [],
                "errors": ["task file missing"],
            },
            "manifest_check": None,
        }

    try:
        task = json.loads(task_p.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "ok": False,
            "schema_check": {"ok": False, "errors": [f"invalid task JSON: {exc}"]},
            "prediction_schema_check": None,
            "leakage_check": {
                "checked": False,
                "ok": False,
                "visible_count": 0,
                "hidden_count": 0,
                "duplicate_hashes": [],
                "duplicate_relpaths": [],
                "errors": ["invalid task JSON"],
            },
            "manifest_check": None,
        }

    schema_check = validate_task_schema(task)
    leakage_check = check_split_leakage(task_p.parent, task if isinstance(task, dict) else {})

    pred_schema_check: dict[str, Any] | None = None
    manifest_check: dict[str, Any] | None = None

    if prediction_dir is not None:
        pred_dir = Path(prediction_dir)
        pred_json = pred_dir / "prediction.json"
        if not pred_json.is_file():
            pred_schema_check = {"ok": False, "errors": [f"prediction.json not found in {pred_dir}"]}
            manifest_check = {
                "present": False,
                "required": bool(task.get("require_manifest", True)) if isinstance(task, dict) else True,
                "checked_count": 0,
                "expected_count": 0,
                "ok": False,
                "mismatches": [],
                "unlisted_scored_files": [],
                "errors": ["prediction.json missing"],
            }
        else:
            try:
                pred_meta = json.loads(pred_json.read_text(encoding="utf-8"))
            except Exception as exc:
                pred_schema_check = {"ok": False, "errors": [f"invalid prediction.json: {exc}"]}
                manifest_check = {
                    "present": False,
                    "required": bool(task.get("require_manifest", True)) if isinstance(task, dict) else True,
                    "checked_count": 0,
                    "expected_count": 0,
                    "ok": False,
                    "mismatches": [],
                    "unlisted_scored_files": [],
                    "errors": [f"invalid prediction.json: {exc}"],
                }
            else:
                pred_schema_check = validate_prediction_schema(pred_meta)
                if (
                    isinstance(task, dict)
                    and isinstance(pred_meta, dict)
                    and pred_meta.get("task_id") is not None
                    and task.get("task_id") is not None
                    and str(pred_meta.get("task_id")) != str(task.get("task_id"))
                ):
                    pred_schema_check["ok"] = False
                    pred_schema_check["errors"].append(
                        f"task_id mismatch: prediction={pred_meta.get('task_id')!r} != task={task.get('task_id')!r}"
                    )
                req_manifest = bool(task.get("require_manifest", True)) if isinstance(task, dict) else True
                manifest_check = verify_prediction_manifest(
                    pred_dir,
                    pred_meta if isinstance(pred_meta, dict) else {},
                    require_manifest=req_manifest,
                )

    ok = bool(schema_check["ok"]) and bool(leakage_check["ok"])
    if pred_schema_check is not None:
        ok = ok and bool(pred_schema_check["ok"])
    if manifest_check is not None:
        ok = ok and bool(manifest_check["ok"])

    return {
        "ok": ok,
        "schema_check": schema_check,
        "prediction_schema_check": pred_schema_check,
        "leakage_check": leakage_check,
        "manifest_check": manifest_check,
    }
