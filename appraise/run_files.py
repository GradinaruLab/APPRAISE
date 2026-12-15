"""Atomic files and digests shared by run checkpoints."""

import hashlib
import json
import os
import tempfile
from pathlib import Path


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def write(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, data):
    write(path, (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def matches(path, digest):
    return bool(digest) and path.is_file() and sha256(path.read_bytes()) == digest
