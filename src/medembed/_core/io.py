"""Internal core helpers. Public compatibility imports remain in :mod:`medembed.core`."""

import hashlib
import json
import platform
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np


def atomic_write(path, writer, mode):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            writer(handle)
            handle.flush()
            handle.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, lambda handle: json.dump(value, handle, indent=2, allow_nan=False), "w")


def write_arrays(path, **arrays):
    atomic_write(path, lambda handle: np.savez(handle, **arrays), "wb")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def package_versions(*packages):
    return {"python": platform.python_version(), **{name: version(name) for name in packages}}
