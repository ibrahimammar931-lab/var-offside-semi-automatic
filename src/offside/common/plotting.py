"""Figure display. The notebooks call plt.show() to display figures inline. From the command line nothing is displayed (the
figures the notebooks save to files are still saved); `set_show(True)` (thin notebooks, or `--show`) restores plt.show()."""
from __future__ import annotations

_SHOW = False


def set_show(flag: bool) -> None:
    global _SHOW
    _SHOW = bool(flag)


def showing() -> bool:
    return _SHOW


def use_headless_backend() -> None:
    """Command-line runs: a non-interactive matplotlib backend (no window opens, nothing blocks)."""
    import matplotlib
    matplotlib.use("Agg")


def show() -> None:
    """Stands in for plt.show()."""
    import matplotlib.pyplot as plt
    if _SHOW:
        plt.show()
    else:
        plt.close("all")


def show_video(path, **kw) -> None:
    """Stands in for IPython's display(Video(path, ...)): only inside a notebook with figures shown, else nothing."""
    if _SHOW:
        from IPython.display import Video, display
        display(Video(path, **kw))


def show_html(html: str) -> None:
    """Stands in for IPython's display(HTML(html))."""
    if _SHOW:
        from IPython.display import HTML, display
        display(HTML(html))
