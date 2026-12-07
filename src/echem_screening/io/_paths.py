"""Path checks and publication for exported artifacts."""

import logging
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


_LOGGER = logging.getLogger(__name__)


class PublicationRecoveryError(RuntimeError):
    """Recovery needs manual intervention and the backup must be retained."""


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


def publish_output_group(
    stage: Path, directory: Path, artifacts: tuple[Path, ...], protected: set[Path],
) -> tuple[Path, ...]:
    """Publish a staged set of files, restoring earlier destinations if a replacement fails."""
    destinations = tuple(directory / path.relative_to(stage) for path in artifacts)
    if len({path.resolve() for path in destinations}) != len(destinations):
        raise ValueError("multiple report artifacts resolve to the same destination")
    for destination in destinations:
        check_output_path(destination, protected)
    if not directory.exists() and not directory.is_symlink():
        stage.rename(directory.resolve())
        return destinations

    # Reserve a directory for the backups and exclude other publishers.
    backup_root = directory / ".aesw-publication"
    try:
        backup_root.mkdir()
    except FileExistsError as error:
        raise RuntimeError(f"report publication or recovery already uses {backup_root}") from error

    backups: dict[Path, Path] = {}
    published: list[Path] = []
    created_directories: list[Path] = []
    recovery_errors: list[str] = []
    try:
        for destination in destinations:
            check_output_path(destination, protected)
            if destination.exists():
                backup = backup_root / destination.relative_to(directory)
                backup.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(destination, backup)
                backups[destination] = backup
        for artifact, destination in zip(artifacts, destinations, strict=True):
            check_output_path(destination, protected)
            if not destination.parent.exists():
                destination.parent.mkdir(parents=True)
                created_directories.append(destination.parent)
            os.replace(artifact, destination)
            published.append(destination)
    except BaseException as error:
        for destination in reversed(published):
            try:
                if destination in backups:
                    os.replace(backups[destination], destination)
                else:
                    destination.unlink(missing_ok=True)
            except OSError as recovery_error:
                recovery_errors.append(f"{destination}: {recovery_error}")
        for parent in reversed(created_directories):
            try:
                parent.rmdir()
            except OSError as recovery_error:
                recovery_errors.append(f"{parent}: {recovery_error}")
        if recovery_errors:
            details = "\n".join(recovery_errors)
            message = f"report publication failed ({error}). Recovery files are in {backup_root}.\n{details}"
            raise PublicationRecoveryError(message) from error
        raise
    finally:
        if not recovery_errors:
            try:
                shutil.rmtree(backup_root)
            except OSError as cleanup_error:
                _LOGGER.warning("Could not clean publication backups %s: %s", backup_root, cleanup_error)
    return destinations
