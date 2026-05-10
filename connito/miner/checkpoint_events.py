"""Filesystem signal between model_io (download) and train.py (reload).

model_io atomically writes JSON with a monotonic ``seq`` after a successful
validator checkpoint landing; train observes seq changes without scanning
checkpoint dirs every inner step.
"""

from __future__ import annotations

import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from connito.shared.app_logging import structlog
from connito.shared.checkpoints import ModelCheckpoint

logger = structlog.get_logger(__name__)


def model_update_event_path(config) -> Path:
    name = getattr(config.ckpt, "model_update_event_filename", "model_update_event.json")
    base = Path(config.ckpt.validator_checkpoint_path)
    return base / name


def emit_validator_checkpoint_update_event(
    config,
    meta: ModelCheckpoint | None,
    *,
    force: bool = False,
) -> None:
    """Write event file when validator checkpoint identity changes.

    Avoids reload storms when distribute runs but weights are unchanged.
    """
    path = model_update_event_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)

    prev_hash: str | None = None
    prev_ver: Any = None
    seq = 0
    if path.exists():
        try:
            old = json.loads(path.read_text(encoding="utf-8"))
            seq = int(old.get("seq", 0))
            prev_hash = old.get("model_hash")
            prev_ver = old.get("global_ver")
        except Exception:
            seq = int(time.time_ns() % (10**9))

    new_hash = getattr(meta, "model_hash", None) if meta is not None else None
    new_ver = getattr(meta, "global_ver", None) if meta is not None else None

    if (
        not force
        and prev_hash == new_hash
        and prev_ver == new_ver
        and new_hash is not None
    ):
        logger.debug(
            "checkpoint_events: skip emit — validator checkpoint unchanged",
            model_hash=new_hash,
            global_ver=new_ver,
        )
        return

    seq += 1
    payload = {
        "seq": seq,
        "global_ver": new_ver,
        "model_hash": new_hash,
        "ts": time.time(),
    }
    fd, tmp = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=".model_update_event_",
        suffix=".tmp",
        text=True,
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    logger.info(
        "checkpoint_events: emitted model update event",
        path=str(path),
        seq=seq,
        global_ver=new_ver,
        model_hash_hint=str(new_hash)[:16] if new_hash else None,
    )


class ModelUpdateEventWatcher:
    """Consume monotonic ``seq`` from the model_io event file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._last_seq: int = -1

    def new_update_pending(self) -> bool:
        if not self.path.exists():
            return False
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            seq = int(data.get("seq", -1))
        except Exception:
            return False
        if seq > self._last_seq:
            self._last_seq = seq
            logger.info(
                "checkpoint_events: observed new model_io event",
                seq=seq,
                path=str(self.path),
            )
            return True
        return False
