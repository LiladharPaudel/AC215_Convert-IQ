"""Promote a candidate bundle that passed the quality gate.

Input: a bundle directory with final_cnn_k5_alpha040.keras, channel_scale.npy, temperature.json,
ood_threshold.json, gate-report.json (decision must be "pass") and optionally test_metrics.json /
baseline_results.json.

What it writes, so that backend/tests/unit/test_vertex_artifacts.py and the API agree on the new model:
  models/cnn/{final_cnn_k5_alpha040.keras,channel_scale.npy,temperature.json,ood_threshold.json}
  models/cnn/metadata.json            md5/sha256/size per file, version string, DVC pointer, provenance path
  docker-compose.yml                  MODEL_VERSION=<new version>
  ml/artifacts/<name>.dvc             DVC pointer for the bundle (dvc add + dvc push to the GCS remote)
  ml/results/ms5/<name>/              gate-report.json, temperature.json, test_metrics.json, promotion.json
  <bundle>/promotion_name.txt, model_version.txt, pr_body.md   for the workflow

Version string rule (shared with serving and the artifact test): cnn-k5-a040-T{temperature:.2f}-{md5(model)[:8]}.

    python ml/ms5/promote_candidate.py --bundle work/bundle --run-id <vertex run id> --source-commit <sha>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SERVING = REPO / "models" / "cnn"
FILES = ("final_cnn_k5_alpha040.keras", "channel_scale.npy", "temperature.json")


def digests(p: Path) -> dict:
    b = p.read_bytes()
    return {"md5": hashlib.md5(b).hexdigest(), "sha256": hashlib.sha256(b).hexdigest(), "size_bytes": len(b)}


def sh(*cmd: str) -> str:
    return subprocess.run(cmd, cwd=REPO, check=True, text=True, capture_output=True).stdout.strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--run-id", required=True, help="Vertex pipeline run id")
    ap.add_argument("--source-commit", required=True)
    ap.add_argument("--no-dvc", action="store_true", help="skip dvc add/push (local dry runs)")
    a = ap.parse_args()
    b = a.bundle.resolve()

    report = json.loads((b / "gate-report.json").read_text())
    if report.get("decision") != "pass":
        raise SystemExit(f"refusing to promote: gate decision is {report.get('decision')!r}")
    for f in FILES + ("ood_threshold.json",):
        if not (b / f).is_file():
            raise SystemExit(f"bundle is missing {f}")

    temperature = json.loads((b / "temperature.json").read_text())["temperature"]
    model_md5 = digests(b / FILES[0])["md5"]
    version = f"cnn-k5-a040-T{temperature:.2f}-{model_md5[:8]}"
    name = f"vertex-{date.today():%Y%m%d}-{model_md5[:8]}"
    ood = json.loads((b / "ood_threshold.json").read_text())
    if ood.get("model_md5") != model_md5:
        raise SystemExit("ood_threshold.json was not fitted for this model (model_md5 mismatch)")
    print(f"promoting {version} as {name}")

    # 1. DVC pointer for the exact bundle (the three serving files), pushed to the remote.
    art_dir = REPO / "ml" / "artifacts" / name
    art_dir.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        shutil.copy2(b / f, art_dir / f)
    pointer = REPO / "ml" / "artifacts" / f"{name}.dvc"
    dir_md5 = "not-tracked"
    if not a.no_dvc:
        sh("dvc", "add", str(art_dir.relative_to(REPO)))
        sh("dvc", "push", str(pointer.relative_to(REPO)))
        m = re.search(r"md5:\s*(\S+)", pointer.read_text())
        dir_md5 = m.group(1) if m else dir_md5
        ignore = REPO / "ml" / "artifacts" / ".gitignore"   # dvc add appends the dir to this .gitignore; keep it
        print("dvc:", pointer.name, dir_md5, "gitignore has", name in ignore.read_text() if ignore.exists() else False)

    # 2. Serving files.
    for f in FILES + ("ood_threshold.json",):
        shutil.copy2(b / f, SERVING / f)

    # 3. metadata.json in the same shape as the MS4 one.
    meta = {
        "model_version": version,
        "training_platform": "Vertex AI Pipelines" if not a.run_id.startswith("live-") else "dry run: current live model re-gated",
        "vertex_pipeline_run": a.run_id,
        "vertex_job_id": a.run_id,
        "source_git_commit": a.source_commit,
        "promoted_by": "ml-retrain workflow (quality gate passed)",
        "promoted_on": date.today().isoformat(),
        "wandb_run": None,
        "dvc_pointer": pointer.relative_to(REPO).as_posix(),
        "dvc_directory_md5": dir_md5,
        "dvc_remote_verified": not a.no_dvc,
        "temperature": temperature,
        "files": {f: digests(SERVING / f) for f in FILES},
        "gate": {"policy_sha256": report.get("policy_sha256"), "min_macro_f1": report["thresholds"]["min_macro_f1"],
                 "max_ece15": report["thresholds"]["max_ece15"], "candidate_macro_f1": report["candidate"]["macro_f1"],
                 "candidate_ece15": report["candidate"]["ece15"], "live_macro_f1": report["live"]["macro_f1"],
                 "live_ece15": report["live"]["ece15"]},
        "provenance": f"ml/results/ms5/{name}/promotion.json",
    }
    (SERVING / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

    # 4. docker-compose pins the version string the API must report.
    compose = REPO / "docker-compose.yml"
    txt = compose.read_text()
    new_txt, n = re.subn(r"MODEL_VERSION=cnn-k5-a040-T[0-9.]+-[0-9a-f]{8}", f"MODEL_VERSION={version}", txt)
    if n == 0:
        raise SystemExit("could not find MODEL_VERSION=cnn-... in docker-compose.yml")
    compose.write_text(new_txt)

    # 5. Results folder for the evidence trail.
    res = REPO / "ml" / "results" / "ms5" / name
    res.mkdir(parents=True, exist_ok=True)
    for f in ("gate-report.json", "temperature.json", "test_metrics.json", "baseline_results.json", "ood_threshold.json"):
        if (b / f).is_file():
            shutil.copy2(b / f, res / f)
    (res / "promotion.json").write_text(json.dumps(meta, indent=2) + "\n")

    # 6. Hand-offs for the workflow.
    (b / "promotion_name.txt").write_text(name)
    (b / "model_version.txt").write_text(version)
    c, live, t = report["candidate"], report["live"], report["thresholds"]
    dry = a.run_id.startswith("live-")
    origin = ("**Dry run**: the candidate *is the current live model* (`models/cnn/`), re-exported, re-calibrated and re-gated to exercise the promotion path end to end. "
              "Close this PR without merging." if dry else
              f"from Vertex pipeline run `{a.run_id}` (source commit `{a.source_commit[:12]}`), temperature fitted on the validation split only.")
    body = f"""Automated model promotion from the `ml-retrain` workflow.

**Candidate** `{version}` {origin}

**Quality gate: pass** (`ml/ms5/model_quality_gate/quality_gate.py`, policy `{(report.get('policy_sha256') or '')[:12]}`)

| metric | candidate | live | threshold |
|---|---|---|---|
| macro-F1 (48 classes) | {c['macro_f1']:.4f} | {live["macro_f1"]:.4f} | >= {t['min_macro_f1']:.4f} |
| ECE-15 | {c['ece15']:.4f} | {live["ece15"]:.4f} | <= {t['max_ece15']:.4f} |
| per-class recall | all 48 above floor | | floor = max(r-0.03, 0.9r) |

**What this PR changes**
- `models/cnn/`: model, channel scale, temperature, refitted OOD threshold (`model_md5` matches)
- `models/cnn/metadata.json`: checksums, version `{version}`, DVC pointer `ml/artifacts/{name}.dvc`
- `docker-compose.yml`: `MODEL_VERSION={version}`
- `ml/results/ms5/{name}/`: gate report, temperature, test metrics, promotion record

**Before merging**: CI must be green (the artifact-integrity tests check every file above). Merging into the integration branch, then into `main`, is what deploys it through deploy-on-merge. Reject by closing this PR; the live model is untouched until merge.
"""
    (b / "pr_body.md").write_text(body)
    print(json.dumps(meta["files"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
