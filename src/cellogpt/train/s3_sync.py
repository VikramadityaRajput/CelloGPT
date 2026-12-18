"""S3 sync helper for dataset shards, checkpoints, and training logs."""

from __future__ import annotations

import logging
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

log = logging.getLogger(__name__)


class S3Sync:
    """Uploads and downloads CelloGPT artifacts under `s3://<bucket>/<prefix>/`."""

    def __init__(self, bucket: str, prefix: str = "cello-gpt", client=None) -> None:
        if not bucket:
            raise ValueError("S3 bucket name is required")
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.client = client if client is not None else boto3.client("s3")

    def key(self, *parts: str) -> str:
        clean = [p.strip("/") for p in parts if p and p.strip("/")]
        return "/".join([self.prefix, *clean]) if self.prefix else "/".join(clean)

    def upload_file(self, local_path: str | Path, remote_rel: str) -> str:
        path = Path(local_path)
        s3_key = self.key(remote_rel)
        self.client.upload_file(str(path), self.bucket, s3_key)
        uri = f"s3://{self.bucket}/{s3_key}"
        log.info("Uploaded %s -> %s", path, uri)
        return uri

    def download_file(self, remote_rel: str, local_path: str | Path, missing_ok: bool = False) -> bool:
        path = Path(local_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        s3_key = self.key(remote_rel)
        try:
            self.client.download_file(self.bucket, s3_key, str(path))
            log.info("Downloaded s3://%s/%s -> %s", self.bucket, s3_key, path)
            return True
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if missing_ok and code in ("404", "NoSuchKey", "NotFound"):
                log.info("Remote object not found (skipping): s3://%s/%s", self.bucket, s3_key)
                return False
            raise

    def upload_shards(self, shards_dir: str | Path) -> list[str]:
        sdir = Path(shards_dir)
        uris = []
        for fname in ("train.pt", "val.pt", "vocab.json"):
            p = sdir / fname
            if p.exists():
                uris.append(self.upload_file(p, f"shards/{fname}"))
        return uris

    def download_shards(self, shards_dir: str | Path) -> None:
        sdir = Path(shards_dir)
        for fname in ("train.pt", "val.pt", "vocab.json"):
            self.download_file(f"shards/{fname}", sdir / fname, missing_ok=False)

    def sync_checkpoint_and_logs(self, ckpt_dir: str | Path, metrics_path: str | Path) -> None:
        cdir = Path(ckpt_dir)
        for fname in ("latest.pt", "best_val.pt"):
            p = cdir / fname
            if p.exists():
                self.upload_file(p, f"checkpoints/{fname}")
        mpath = Path(metrics_path)
        if mpath.exists():
            self.upload_file(mpath, "logs/train_metrics.jsonl")
