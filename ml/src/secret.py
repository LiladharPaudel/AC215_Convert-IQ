"""Fetch a Secret Manager secret and print it, for use as an env var inside Vertex AI jobs.

    export WANDB_API_KEY=$(python -m src.secret projects/<project>/secrets/wandb-api-key/versions/latest)

Vertex AI Custom Jobs cannot inject secrets as env vars directly, so the job's command runs this
first; the job's service account needs roles/secretmanager.secretAccessor on the secret.
"""
import sys


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else None
    if not name:
        sys.exit("usage: python -m src.secret projects/<p>/secrets/<name>/versions/latest")
    from google.cloud import secretmanager
    client = secretmanager.SecretManagerServiceClient()
    print(client.access_secret_version(name=name).payload.data.decode("utf-8").strip(), end="")


if __name__ == "__main__":
    main()
