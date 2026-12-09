"""Shared colours and axis styling."""

INK = "#191919"
INK_2 = "#666666"
POINT = "#257de0"
CURVE_OK = "#1757ac"
ALERT = "#dc3c3d"
OUTLIER = "#ee8a1c"   # outlier that is not influential


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK_2)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_color(INK_2)
    ax.title.set_color(INK)



def _align_rows(fit, obj, name):
    """Match an extra array (time, order_by, coords, X) to the rows used in the fit.

    Formula fits drop rows with missing values. An array given for the full
    data frame then has more rows than the model; those rows are dropped here
    (by index for pandas objects, by position otherwise). Any other length
    mismatch is an error.
    """
    import numpy as np

    if obj is None:
        return None
    n = fit.model.exog.shape[0]
    length = len(obj)
    if length == n:
        return obj
    data = getattr(fit.model, "data", None)
    frame = getattr(data, "frame", None)
    miss = getattr(data, "missing_row_idx", None)
    if frame is not None and miss is not None and length == len(frame):
        labels = getattr(data, "row_labels", None)
        if hasattr(obj, "loc") and labels is not None and obj.index.equals(frame.index):
            return obj.loc[labels]
        keep = np.setdiff1d(np.arange(length), np.asarray(miss, int))
        return obj.iloc[keep] if hasattr(obj, "iloc") else np.asarray(obj)[keep]
    raise ValueError(
        f"{name} has {length} rows but the model was fitted to {n} observations; "
        "pass it for the rows used in the fit")
