"""Atomic publication of one exported file."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


def check_output_path(path: Path, protected: set[Path]) -> None:
    if path.is_symlink():
        raise ValueError(f"report destination is a symbolic link: {path}")
    if path.resolve() in protected:
        raise ValueError(f"report would replace an input or configuration file: {path}")
    if path.is_dir():
        raise ValueError(f"report destination is a directory: {path}")


@contextmanager
def atomic_output_path(path: Path) -> Iterator[Path]:
    """Finish an export file before publishing it at its destination."""
    check_output_path(path, set())
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
