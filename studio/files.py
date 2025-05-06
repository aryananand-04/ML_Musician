"""Atomic output for generated manifests and local stem caches."""

from pathlib import Path
from tempfile import NamedTemporaryFile


def write_file(path, content):
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        pending = Path(temporary.name)
        try:
            temporary.write(content)
            temporary.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
