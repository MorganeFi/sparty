import geopandas as gpd
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.tri import Triangulation
from shapely import LineString, MultiPolygon, Point, Polygon
import math
from typing import Mapping
from shapely.ops import unary_union

from .._transformations import transform as _transform


def shape_map(
    data=None,
    color: str | None = None,
    *,
    centerlines=None,
    centers=None,
    shapes=None,
    cells_key: str = "cell_boundaries",
    shape_key: str | None = None,
    transform: bool = False,
    render: str = "points",
    markersize: float = 1.0,
    alpha: float = 0.8,
    max_cells: int | None = None,
    cmap: str = "viridis",
    palette=None,
    groups: list | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    na_color: str = "lightgrey",
    show_orientation: bool = True,
    show_isolines: bool = False,
    isoline_column: str | None = None,
    isoline_step: float = 0.1,
    isoline_labels: bool = False,
    ncols: int = 4,
    figsize_per_ax: tuple = (5, 5),
    margin: float = 0.05,
    title: str | None = None,
    show: bool = True,
    save: str | None = None,
    return_fig: bool = False,
):
    """Plot a shape (region) with its cells, oriented centerline or centre, and iso-lines.

    Parameters
    ----------
    data
        SpatialData, GeoDataFrame or DataFrame with x/y, or a dict {sample: ...}.
        None: only centerlines / centres / shapes are drawn.
    color
        Cell column. Numeric -> colorbar, categorical -> legend.
    centerlines, centers, shapes
        LineString / Point / Polygon, or dict {sample: ...}. A centerline is drawn with
        its orientation; a centre (radial distance) with a cross.
    cells_key, shape_key
        SpatialData only: element with the cells, and element with the shape
        (e.g. "cortex", used when `shapes` is not given).
    transform
        SpatialData only: apply each element's transformation (Scale ignored).
        Centerlines and centres are then assumed to be in `shape_key`'s frame.
    render
        "points" (centroids) or "polygons" (cell shapes).
    max_cells
        Random subsample of the plotted cells per sample.
    palette
        Categorical colours: colormap name, list, or dict {category: colour}.
    groups
        Categories to highlight; the others are drawn in `na_color`.
    show_isolines
        Iso-lines of `isoline_column` (default: `color`) every `isoline_step`.
    margin
        Padding around the tissue, as a fraction of its largest extent.

    Returns
    -------
    The Figure if `return_fig=True`.

    Examples
    --------
    >>> shape_map(centerlines=aligned, shapes=polygons)          # orientation check
    >>> shape_map(pts, "dst_across_norm", centerlines=aligned, shapes=polygons,
    ...           show_isolines=True, ncols=3)
    >>> shape_map(sdatas, "cell_type", cells_key="nucleus_boundaries", shape_key="cortex",
    ...           centerlines=aligned, show_isolines=True, isoline_column="dst_across_norm")
    >>> shape_map(df, "distance_centroid", centers=center, shapes=poly, show_isolines=True)
    """
    data, centerlines, centers, shapes = _route_geometries(data, centerlines, centers, shapes)
    if data is None:
        keys = next((list(d) for d in (centerlines, centers, shapes) if isinstance(d, Mapping)), ["_"])
        data = dict.fromkeys(keys)
    elif not isinstance(data, Mapping):
        data = {"_": data}

    samples = {
        name: _load(name, obj, _get(centerlines, name), _get(centers, name), _get(shapes, name),
                    cells_key, shape_key, transform)
        for name, obj in data.items()
    }

    # ---- colour scale, shared by all samples ----
    cells_list = [s[0] for s in samples.values() if s[0] is not None]
    to_rgba = legend = None
    if color is not None and cells_list:
        values = pd.concat([c[color] for c in cells_list])
        is_cat = not pd.api.types.is_numeric_dtype(values) or values.dtype == bool
        if is_cat:
            cats = (list(values.cat.categories) if isinstance(values.dtype, pd.CategoricalDtype)
                    else sorted(values.dropna().unique(), key=str))
            lut = _palette(cats, palette)
            to_rgba = lambda v: _rgba_categorical(v, lut, na_color, groups)
            legend = [mpatches.Patch(color=lut[c], label=str(c))
                      for c in cats if groups is None or c in groups]
        else:
            num = pd.to_numeric(values, errors="coerce")
            norm = mcolors.Normalize(num.min() if vmin is None else vmin,
                                     num.max() if vmax is None else vmax)
            to_rgba = lambda v: _rgba_numeric(v, cmap, norm, na_color)
            legend = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
        if show_isolines and isoline_column is None:
            if is_cat:
                raise ValueError("categorical `color`: give `isoline_column` for the iso-lines")
            isoline_column = color

    # ---- figure ----
    n = len(samples)
    nc = min(ncols, n)
    nr = math.ceil(n / nc)
    fig, axes = plt.subplots(nr, nc, figsize=(figsize_per_ax[0] * nc, figsize_per_ax[1] * nr),
                             squeeze=False, layout="constrained")
    axes = axes.ravel()

    for ax, (name, (cells, shape, line, center)) in zip(axes, samples.items()):
        if shape is not None:
            _draw_shape(ax, shape)
        if cells is not None and len(cells):
            _draw_cells(ax, cells, color, to_rgba, render, markersize, alpha, max_cells, na_color)
            if show_isolines and isoline_column is not None:
                xy = cells.geometry.centroid
                _add_isolines(ax, xy.x, xy.y, pd.to_numeric(cells[isoline_column], errors="coerce"),
                              step=isoline_step, labels=isoline_labels)
        if line is not None:
            _draw_centerline(ax, line, show_orientation)
        if center is not None:
            ax.scatter(center.x, center.y, marker="X", s=120, color="black", edgecolor="white",
                       zorder=6, clip_on=False)
        _frame(ax, [g for g in (shape, line, center) if g is not None], cells, margin)
        ax.set_title("" if name == "_" else str(name), fontsize=10)
    for ax in axes[n:]:
        ax.axis("off")

    # ---- legends ----
    if isinstance(legend, list):
        fig.legend(handles=legend, title=color, loc="outside right center", frameon=False, fontsize=8)
    elif legend is not None:
        fig.colorbar(legend, ax=axes[:n].tolist(), shrink=0.6, label=color)
    if show_orientation and any(s[2] is not None for s in samples.values()):
        dots = [mlines.Line2D([], [], marker="o", ls="", markerfacecolor=c, markeredgecolor="k",
                              label=lab) for c, lab in (("green", "start"), ("red", "end"))]
        fig.legend(handles=dots, loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    if title:
        fig.suptitle(title)

    if save:
        fig.savefig(save, bbox_inches="tight", dpi=300)
    if show:
        plt.show()
    return fig if return_fig else None


# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------

def _get(value, name):
    """Per-sample argument: dict -> value[name], otherwise the same value for every sample."""
    return value.get(name) if isinstance(value, Mapping) else value


def _route_geometries(data, centerlines, centers, shapes):
    """data=centerlines / centres / shapes is accepted: move them to the right argument."""
    vals = list(data.values()) if isinstance(data, Mapping) else [data]
    if data is not None and all(isinstance(v, LineString) for v in vals):
        return None, centerlines if centerlines is not None else data, centers, shapes
    if data is not None and all(isinstance(v, Point) for v in vals):
        return None, centerlines, centers if centers is not None else data, shapes
    if data is not None and all(isinstance(v, (Polygon, MultiPolygon)) for v in vals):
        return None, centerlines, centers, shapes if shapes is not None else data
    return data, centerlines, centers, shapes


def _load(name, obj, line, center, shape, cells_key, shape_key, transform):
    """Return (cells GeoDataFrame | None, shape | None, centerline | None, centre | None)."""
    import spatialdata as sd

    if isinstance(obj, sd.SpatialData):
        cells = obj.shapes[cells_key].copy() if cells_key else None
        if transform and cells is not None:
            tf = sd.transformations.get_transformation(obj.shapes[cells_key])
            cells["geometry"] = _transform(cells.geometry, tf)
        if shape_key is not None:
            el = obj.shapes[shape_key]
            tf = sd.transformations.get_transformation(el) if transform else None
            if shape is None:
                shape = unary_union(el.geometry.values)
                shape = _transform(shape, tf) if tf is not None else shape
            if tf is not None:
                line = _transform(line, tf) if line is not None else None
                center = _transform(center, tf) if center is not None else None
        return cells, shape, line, center

    if obj is None or isinstance(obj, gpd.GeoDataFrame):
        return obj, shape, line, center
    if isinstance(obj, pd.DataFrame) and {"x", "y"} <= set(obj.columns):
        cells = gpd.GeoDataFrame(obj, geometry=gpd.points_from_xy(obj["x"], obj["y"]))
        return cells, shape, line, center
    raise TypeError(f"[{name}] expected SpatialData, GeoDataFrame or DataFrame with x/y, "
                    f"got {type(obj).__name__}")


# ----------------------------------------------------------------------------
# Colours
# ----------------------------------------------------------------------------

def _palette(cats, palette):
    if isinstance(palette, Mapping):
        return {c: mcolors.to_rgba(palette.get(c, "grey")) for c in cats}
    if isinstance(palette, (list, tuple)):
        return {c: mcolors.to_rgba(palette[i % len(palette)]) for i, c in enumerate(cats)}
    cm = plt.get_cmap(palette or ("tab10" if len(cats) <= 10 else "tab20"))
    if cm.N < 256:  # qualitative colormap
        return {c: cm(i % cm.N) for i, c in enumerate(cats)}
    return {c: cm(x) for c, x in zip(cats, np.linspace(0, 1, len(cats)))}


def _rgba_categorical(values, lut, na_color, groups):
    v = pd.Series(values).astype(object)
    na = mcolors.to_rgba(na_color)
    keep = v.isin(groups) if groups is not None else v.notna()
    return np.array([lut.get(x, na) if k else na for x, k in zip(v, keep)]), keep.to_numpy()


def _rgba_numeric(values, cmap, norm, na_color):
    v = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(float)
    rgba = plt.get_cmap(cmap)(norm(v))
    keep = np.isfinite(v)
    rgba[~keep] = mcolors.to_rgba(na_color)
    return rgba, keep


# ----------------------------------------------------------------------------
# Layers
# ----------------------------------------------------------------------------

def _draw_shape(ax, shape):
    polys = shape.geoms if hasattr(shape, "geoms") else [shape]
    for p in polys:
        ax.fill(*p.exterior.xy, color="0.93", lw=0, zorder=0)
        ax.plot(*p.exterior.xy, color="0.4", lw=0.8, zorder=1)
        for hole in p.interiors:
            ax.fill(*hole.xy, color="white", lw=0, zorder=0)
            ax.plot(*hole.xy, color="0.4", lw=0.8, zorder=1)


def _draw_cells(ax, cells, color, to_rgba, render, markersize, alpha, max_cells, na_color):
    if max_cells is not None and len(cells) > max_cells:
        cells = cells.sample(max_cells, random_state=0)
    if to_rgba is None:
        rgba, keep = np.tile(mcolors.to_rgba(na_color), (len(cells), 1)), np.ones(len(cells), bool)
    else:
        rgba, keep = to_rgba(cells[color].values)
    order = np.argsort(keep, kind="stable")  # grey cells first, coloured ones on top
    if render == "polygons":
        cells.iloc[order].plot(ax=ax, color=rgba[order], alpha=alpha, edgecolor="none", zorder=2)
    else:
        xy = cells.geometry.centroid
        ax.scatter(xy.x.values[order], xy.y.values[order], c=rgba[order], s=markersize,
                   alpha=alpha, linewidths=0, rasterized=True, zorder=2)


def _draw_centerline(ax, line, show_orientation):
    c = np.asarray(line.coords)
    ax.plot(c[:, 0], c[:, 1], color="black", lw=2, zorder=4)
    if not show_orientation:
        return
    for f in (0.25, 0.5, 0.75):
        p0, p1 = line.interpolate(f, normalized=True), line.interpolate(f + 0.03, normalized=True)
        ax.annotate("", xy=(p1.x, p1.y), xytext=(p0.x, p0.y), zorder=5,
                    arrowprops=dict(arrowstyle="-|>", color="black", lw=1.5, mutation_scale=16))
    ax.scatter(*c[0], s=70, color="green", edgecolor="k", zorder=6, clip_on=False)
    ax.scatter(*c[-1], s=70, color="red", edgecolor="k", zorder=6, clip_on=False)


def _add_isolines(ax, x, y, vals, step=0.1, labels=False):
    """Dashed iso-value lines every `step`, from scattered points."""
    x, y, v = (np.asarray(a, dtype=float) for a in (x, y, vals))
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(v)
    x, y, v = x[ok], y[ok], v[ok]
    if len(v) < 3:
        return
    tri = Triangulation(x, y)
    # mask long triangles so lines don't bridge holes / concave parts
    ex, ey = x[tri.triangles], y[tri.triangles]
    edges = np.hypot(ex - np.roll(ex, -1, axis=1), ey - np.roll(ey, -1, axis=1)).max(axis=1)
    tri.set_mask(edges > 5 * np.median(edges))
    levels = np.round(np.arange(np.ceil(v.min() / step) * step, v.max(), step), 10)
    levels = levels[(levels > v.min()) & (levels < v.max())]
    if len(levels):
        cs = ax.tricontour(tri, v, levels=levels, colors="k", linestyles="--", linewidths=1, alpha=0.7)
        if labels:
            ax.clabel(cs, fmt="%.2g", fontsize=6)


def _frame(ax, geoms, cells, margin):
    """Equal aspect, image orientation, explicit limits (tricontour removes the auto-margin)."""
    bounds = [g.bounds for g in geoms]
    if cells is not None and len(cells):
        bounds.append(tuple(cells.geometry.total_bounds))
    if bounds:
        b = np.array(bounds, dtype=float)
        x0, y0 = np.nanmin(b[:, :2], axis=0)
        x1, y1 = np.nanmax(b[:, 2:], axis=0)
        pad = margin * max(x1 - x0, y1 - y0)
        ax.set_xlim(x0 - pad, x1 + pad)
        ax.set_ylim(y1 + pad, y0 - pad)  # inverted y: origin top-left
    ax.set_aspect("equal")
    ax.axis("off")
