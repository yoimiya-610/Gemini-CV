"""Scoped Matplotlib style shared by scientific plots."""

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from functools import lru_cache


@lru_cache(maxsize=1)
def _label_fonts() -> tuple[tuple[str, ...], frozenset[int]]:
    from matplotlib.font_manager import findfont, fontManager, get_font

    names = {item.name for item in fontManager.ttflist}
    fallback = ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans CJK JP", "SimHei", "SimSun", "PingFang SC", "WenQuanYi Zen Hei")
    families = ("DejaVu Sans", *(name for name in fallback if name in names))
    glyphs = frozenset(code for family in families for code in get_font(findfont(family)).get_charmap())
    return families, glyphs


def figure_label(value: str) -> tuple[str, dict]:
    """Prepare a label with Unicode font fallbacks and literal text rendering."""
    families, glyphs = _label_fonts()
    value = "".join(char if char == "\n" or ord(char) in glyphs else f"[U+{ord(char):04X}]" for char in value)
    return value, {"fontfamily": families, "parse_math": False, "usetex": False}


@contextmanager
def publication_style(overrides: Mapping[str, object] | None = None) -> Iterator[None]:
    """Use a grayscale style without changing the caller's global settings."""
    from matplotlib import cycler, rc_context

    settings = {
        "axes.prop_cycle": cycler(color=["0.0", "0.35", "0.15", "0.55"])
        + cycler(linestyle=["-", "--", "-.", ":"]),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.75,
        "font.size": 9,
        "font.family": "DejaVu Sans",
        "lines.linewidth": 1.25,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "text.parse_math": False,
        "text.usetex": False,
    }
    with rc_context(rc=settings | dict(overrides or {})):
        yield
