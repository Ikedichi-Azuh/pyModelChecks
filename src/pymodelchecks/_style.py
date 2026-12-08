"""Shared colours and axis styling."""

INK = "#191919"
INK_2 = "#666666"
POINT = "#257de0"
CURVE_OK = "#1757ac"
ALERT = "#dc3c3d"


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    ax.title.set_color(INK)

