"""Scoped Matplotlib style shared by scientific plots."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager


@contextmanager
def publication_style(overrides: Mapping[str, object] | None = None) -> Iterator[None]:
    """Use a grayscale style without changing the caller's global settings."""
    from matplotlib import cycler, rc_context

    settings = {
        "axes.prop_cycle": cycler(color=["0.0", "0.35", "0.15", "0.55"])
        + cycler(linestyle=["-", "--", "-.", ":"]),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 9,
        "legend.frameon": False,
        "savefig.dpi": 300,
    }
    with rc_context(rc=settings | dict(overrides or {})):
        yield
