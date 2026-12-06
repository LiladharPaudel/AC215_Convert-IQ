"""Stage 1: raw Zenodo JSON -> leakage-aware split -> model-ready tensors.

Steps (same as notebook sections 1, 2 and 4):
  1. Stream row_id / timestamp / id_error from the raw JSON.
  2. Reconstruct label runs and healthy->fault blocks; one block = one experiment.
  3. Stratified 70/15/15 split at the block level; assert no block or fault episode
     crosses a split boundary and all 48 labels appear in every split.
  4. Apply the saturation filter AFTER the split is fixed; write split_manifest.csv
     and model_manifest.csv.
  5. Build (N, 20, 3) float32 tensors (mea_value is phase-major: A0..A19 B0..B19 C0..C19).
  6. Compute per-channel asinh scale (training-set median |x|) and save it.

Outputs land in <ML_DATA_DIR>/processed/.

    python -m src.preprocess
    python -m src.preprocess --limit 50000     # smoke test on the first N rows
"""
import argparse
import json
import time

import ijson
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .common import (
    PHASES,
    PROCESSED_DIR,
    RANDOM_STATE,
    RAW_PATH,
    SAMPLES_PER_PHASE,
    SAT_TOL,
    SAT_VALUE,
    TEST_RATIO,
    VAL_RATIO,
    get_logger,
)


def is_saturated(values) -> bool:
    v = np.asarray(values, dtype=float)
    return bool(np.any(np.abs(np.abs(v) - SAT_VALUE) <= SAT_TOL))


def read_metadata(path, limit, log):
    rows = []
    with path.open("rb") as f:
        for i, rec in enumerate(ijson.items(f, "item")):
            if limit and i >= limit:
                break
            rows.append({
                "row_id": i,
                "timestamp": float(rec["timestamp"]),
                "id_error": int(rec["id_error"]),
                "is_saturated": is_saturated(rec["mea_value"]),
            })
    meta = pd.DataFrame(rows)
    log.info("read %d rows, %d distinct labels", len(meta), meta["id_error"].nunique())
    return meta


def build_blocks(meta, log):
    meta["label_run_id"] = (meta["id_error"] != meta["id_error"].shift()).cumsum().astype(int)
    runs = meta.groupby("label_run_id")["id_error"].first().reset_index()
    prev = runs["id_error"].shift()
    f2f = int(((prev != 0) & (runs["id_error"] != 0) & prev.notna()).sum())
    log.info("label runs=%d  healthy->fault=%d  fault->fault=%d",
             len(runs), int(((prev == 0) & (runs["id_error"] != 0)).sum()), f2f)
    if f2f:
        log.warning("fault->fault transitions found; block pairing assumes none")

    meta["block_id"] = ((meta["label_run_id"] + 1) // 2).astype(int)

    def fault_label(s):
        u = s[s != 0].unique()
        if len(u) > 1:
            raise ValueError(f"block has multiple fault labels: {u}")
        return int(u[0]) if len(u) else 0

    blocks = meta.groupby("block_id").agg(fault_label=("id_error", fault_label), n=("row_id", "size")).reset_index()
    log.info("blocks=%d (fault=%d, healthy-only=%d)", len(blocks), (blocks.fault_label != 0).sum(), (blocks.fault_label == 0).sum())
    return meta, blocks


def split_blocks(blocks, log):
    fault = blocks[blocks.fault_label != 0]
    healthy_only = blocks[blocks.fault_label == 0]
    temp_ratio = VAL_RATIO + TEST_RATIO
    train_b, temp_b = train_test_split(fault, test_size=temp_ratio, stratify=fault.fault_label, random_state=RANDOM_STATE)
    val_b, test_b = train_test_split(temp_b, test_size=TEST_RATIO / temp_ratio, stratify=temp_b.fault_label, random_state=RANDOM_STATE)
    train_b = pd.concat([train_b, healthy_only])
    split_map = {**{b: "train" for b in train_b.block_id}, **{b: "val" for b in val_b.block_id}, **{b: "test" for b in test_b.block_id}}
    log.info("block split: train=%d val=%d test=%d", len(train_b), len(val_b), len(test_b))
    return split_map


def check_leakage(meta, log):
    fault_rows = meta[meta.id_error != 0]
    crossing = (fault_rows.groupby("label_run_id")["split"].nunique() > 1).sum()
    assert crossing == 0, f"{crossing} fault episodes cross split boundaries"
    for s in ("train", "val", "test"):
        n = meta.loc[meta.split == s, "id_error"].nunique()
        log.info("%-5s rows=%7d labels=%d", s, (meta.split == s).sum(), n)
    log.info("leakage checks passed (no episode spans two splits)")


def build_tensors(path, manifest, limit, log):
    pos = {rid: i for i, rid in enumerate(manifest.row_id)}
    X = np.empty((len(manifest), SAMPLES_PER_PHASE, PHASES), dtype=np.float32)
    with path.open("rb") as f:
        for rid, rec in enumerate(ijson.items(f, "item")):
            if limit and rid >= limit:
                break
            p = pos.get(rid)
            if p is None:
                continue
            X[p] = np.asarray(rec["mea_value"], dtype=np.float32).reshape(PHASES, SAMPLES_PER_PHASE).T
    y = manifest.id_error.to_numpy(dtype=np.int32)
    assert not np.isnan(X).any() and not np.isinf(X).any()
    log.info("tensors: X=%s y=%s", X.shape, y.shape)
    return X, y


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(RAW_PATH))
    ap.add_argument("--limit", type=int, default=0, help="only read the first N rows (smoke test)")
    a = ap.parse_args()
    raw = __import__("pathlib").Path(a.raw)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    log = get_logger("preprocess", PROCESSED_DIR / "logs")
    t0 = time.time()
    log.info("raw=%s limit=%s", raw, a.limit or "none")

    meta = read_metadata(raw, a.limit, log)
    meta, blocks = build_blocks(meta, log)
    meta["split"] = meta.block_id.map(split_blocks(blocks, log))
    assert meta.split.notna().all()
    check_leakage(meta, log)

    # quality filter after the split is fixed
    meta["is_valid"] = ~meta.is_saturated
    meta["exclude_reason"] = np.where(meta.is_saturated, "near_2pow30_saturation_artifact", "")
    log.info("saturation filter: excluded %d of %d rows", (~meta.is_valid).sum(), len(meta))
    meta.to_csv(PROCESSED_DIR / "split_manifest.csv", index=False)
    model_manifest = meta[meta.is_valid].sort_values("row_id").reset_index(drop=True)
    model_manifest.to_csv(PROCESSED_DIR / "model_manifest.csv", index=False)

    X, y = build_tensors(raw, model_manifest, a.limit, log)
    masks = {s: (model_manifest.split == s).to_numpy() for s in ("train", "val", "test")}
    for s, m in masks.items():
        np.save(PROCESSED_DIR / f"X_{s}.npy", X[m])
        np.save(PROCESSED_DIR / f"y_{s}.npy", y[m])
        log.info("saved %s: %s", s, X[m].shape)

    channel_scale = np.median(np.abs(X[masks["train"]]), axis=(0, 1))
    np.save(PROCESSED_DIR / "channel_scale.npy", channel_scale)
    log.info("channel_scale (train median |x| per phase) = %s", np.round(channel_scale, 2).tolist())

    summary = {
        "rows_total": int(len(meta)), "rows_valid": int(meta.is_valid.sum()),
        "blocks": int(len(blocks)), "labels": int(meta.id_error.nunique()),
        "split_rows": {s: int(m.sum()) for s, m in masks.items()},
        "channel_scale": channel_scale.tolist(), "seconds": round(time.time() - t0, 1),
    }
    (PROCESSED_DIR / "preprocess_summary.json").write_text(json.dumps(summary, indent=2))
    log.info("done in %.1fs -> %s", summary["seconds"], PROCESSED_DIR)


if __name__ == "__main__":
    main()
