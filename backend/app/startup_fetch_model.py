from __future__ import annotations

import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

METADATA_TOKEN_URL = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
METADATA_HEADERS = {"Metadata-Flavor": "Google"}


def _log(message: str) -> None:
    print(f"[startup-fetch] {message}", flush=True)


def _parse_gs_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got: {uri}")
    trimmed = uri[5:]
    bucket, sep, obj = trimmed.partition("/")
    if not sep or not bucket or not obj:
        raise ValueError(f"Invalid gs:// URI: {uri}")
    return bucket, obj


def _get_access_token() -> str:
    request = urllib.request.Request(METADATA_TOKEN_URL, headers=METADATA_HEADERS)
    with urllib.request.urlopen(request, timeout=5) as response:
        payload = response.read().decode("utf-8")
    import json

    token = json.loads(payload).get("access_token")
    if not token:
        raise RuntimeError("Metadata server did not return access_token")
    return token


def _download_gcs_object(gs_uri: str, destination_path: str) -> None:
    bucket, obj = _parse_gs_uri(gs_uri)
    encoded_obj = urllib.parse.quote(obj, safe="")
    url = f"https://storage.googleapis.com/storage/v1/b/{bucket}/o/{encoded_obj}?alt=media"

    token = _get_access_token()
    request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})

    destination = Path(destination_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with urllib.request.urlopen(request, timeout=30) as response:
        data = response.read()

    destination.write_bytes(data)


def _maybe_fetch(uri_env: str, path_env: str, label: str) -> bool:
    uri = os.getenv(uri_env, "").strip()
    target = os.getenv(path_env, "").strip()

    if not uri:
        _log(f"{uri_env} not set; keeping existing {label} path behavior.")
        return False
    if not target:
        _log(f"{path_env} is empty; cannot place {label}. Skipping download.")
        return False

    try:
        _log(f"Downloading {label} from {uri} -> {target}")
        _download_gcs_object(uri, target)
        _log(f"Downloaded {label} successfully.")
        return True
    except Exception as exc:
        _log(f"Could not download {label}: {type(exc).__name__}: {exc}")
        _log("Continuing startup with fallback behavior.")
        return False


def main() -> int:
    model_downloaded = _maybe_fetch("MODEL_GCS_URI", "MODEL_DEPLOY_PATH", "model")
    scale_downloaded = _maybe_fetch("MODEL_SCALE_GCS_URI", "MODEL_SCALE_PATH", "scale")

    if model_downloaded and not scale_downloaded:
        _log("Model was downloaded but scale was not; inference may use unscaled inputs.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
