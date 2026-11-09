# W&B NEW FILE: Shared optional tracking configuration for all three stages.
"""Optional W&B run initialization shared by training and evaluation stages.

Vertex AI provides WANDB_API_KEY from Secret Manager. Local/DVC runs without
credentials preserve the previous behavior and do not attempt network logging.
Set WANDB_MODE=offline to test locally without uploading; WANDB_ENABLED=0 to opt out.
"""
from __future__ import annotations

import os


def start_run(*, job_type: str, config: dict):
    enabled = os.getenv("WANDB_ENABLED", "auto").strip().lower()
    mode = os.getenv("WANDB_MODE", "").strip().lower()
    if enabled in ("0", "false", "no", "off") or mode == "disabled":
        return None
    if enabled == "auto" and not (os.getenv("WANDB_API_KEY") or mode == "offline"):
        return None

    import wandb  # optional unless online tracking or offline mode is requested

    kwargs = dict(
        project=os.getenv("WANDB_PROJECT", "converter-iq"),
        entity=os.getenv("WANDB_ENTITY", "chingc28-harvard-university"),
        group=os.getenv("WANDB_RUN_GROUP") or None,
        job_type=job_type,
        config=config,
    )
    if mode:
        kwargs["mode"] = mode
    return wandb.init(**kwargs)
