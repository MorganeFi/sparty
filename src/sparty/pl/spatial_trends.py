import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import seaborn as sns
from scipy.ndimage import gaussian_filter1d

# plt.rcParams.update({'font.size': fontsize})


def kde_curve(
    values, 
    grid: np.ndarray | None = None, 
    bw: float | None = None, 
    min_bw: float = 0.02, 
    n_fine: int = 1000
):
    """Gaussian KDE on [0, 1] with reflection at both boundaries.

    Normalised distances are bounded in [0, 1]: a plain gaussian_kde
    (seaborn cut=0) under-estimates the density near 0 and 1. Here the data
    are binned on a fine grid (fast for millions of transcripts), reflected at
    0 and 1, convolved with a Gaussian kernel, then interpolated on `grid`.
    Bandwidth: Scott's rule on the original data (std * n^-1/5), floored at
    `min_bw` so very abundant genes are not under-smoothed into noise.
    grid: points where the density is returned (default: 201 points on [0, 1]).
    """
    if grid is None:
        grid = np.linspace(0, 1, 201)
    grid = np.asarray(grid, dtype=float)
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]

    if len(v) < 5 or np.std(v) == 0:
        return np.full(len(grid), np.nan)
    
    h = bw if bw is not None else max(np.std(v) * len(v) ** (-1 / 5), min_bw) 
    # h = std(v) * scotts_factor = 
    # n**(-1/(d+4)) = scotts factor ==> d=1 for 1D data 

    edges = np.linspace(0, 1, n_fine + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    dx = edges[1] - edges[0]
    counts, _ = np.histogram(np.clip(v, 0, 1), bins=edges)
    
    # Gaussian smoothing of the fine histogram, sigma in bins (h / dx);
    # mode="reflect" mirrors the data at 0 and 1 (boundary correction),
    # kernel truncated at 4 sigma (scipy default).
    smooth = gaussian_filter1d(counts.astype(float), sigma=h / dx, mode="reflect")
    dens = smooth / (len(v) * dx)  # density: area under the curve = 1
    return np.interp(grid, centers, dens)


def binned_density(values, bins):
    h, _ = np.histogram(values, bins=bins)
    w = np.diff(bins)
    return h / max(h.sum(), 1) / w


def _resolve_colors(groups, group_cond, palette):
    """Colour of each group (curve).

    - palette dict keyed by group (e.g. sample)     -> one colour per group
    - palette dict keyed by condition (e.g. genotype) -> groups coloured by condition
    - palette str / list / None: one colour per condition if a condition is
      given, else one colour per group (None -> tab10, or husl if > 10).
    Returns ({group: colour}, {legend label: colour}, by_condition)."""
    conds = list(dict.fromkeys(group_cond[g] for g in groups)) if group_cond else None
    if isinstance(palette, dict):
        if all(g in palette for g in groups):
            return {g: palette[g] for g in groups}, {g: palette[g] for g in groups}, False
        if conds and all(c in palette for c in conds):
            return {g: palette[group_cond[g]] for g in groups}, {c: palette[c] for c in conds}, True
        raise ValueError("palette keys must cover all groups or all conditions")
    keys = conds if conds else groups
    pal = palette or ("tab10" if len(keys) <= 10 else "husl")
    cmap = dict(zip(keys, sns.color_palette(pal, len(keys))))
    if conds:
        return {g: cmap[group_cond[g]] for g in groups}, cmap, True
    return cmap, cmap, False


def _group_conditions(data, group_by, condition):
    """{group: condition}, checking one condition per group."""
    gc = data.groupby(group_by, observed=True)[condition].agg(lambda s: s.unique().tolist())
    bad = gc[gc.map(len) > 1]
    if len(bad):
        raise ValueError(f"several `{condition}` values for {group_by}: {list(bad.index)}")
    return {g: v[0] for g, v in gc.items()}


def _order_by_palette(groups, group_cond, palette):
    """If palette is a dict keyed by condition, order groups as its keys."""
    if group_cond and isinstance(palette, dict):
        rank = {c: i for i, c in enumerate(palette)}
        return sorted(groups, key=lambda g: rank.get(group_cond[g], len(rank)))
    return groups


def _place_annot(ax, txt, loc="title"):
    """Write a short stats line: "title" (grey line under the title),
    "below" (under the x axis) or "inside" (top-left corner)."""
    if loc == "inside":
        ax.text(0.02, 0.97, txt, transform=ax.transAxes, va="top", fontsize=7)
    elif loc == "title":
        nl = txt.count("\n") + 1
        ax.set_title(ax.get_title(), fontsize=10, pad=4 + 10 * nl)
        ax.text(0.5, 1.015, txt, transform=ax.transAxes, ha="center", va="bottom", fontsize=7.5, color="0.35")
    elif loc == "below":
        ax.text(0.5, -0.22, txt, transform=ax.transAxes, ha="center", va="top", fontsize=7.5, color="0.35")
    else:
        raise ValueError('annot_loc must be "title", "below" or "inside"')


def kde_by_groups(
    data: pd.DataFrame,
    x_key: str,
    split_by: str,
    group_by: str = "sample",
    condition: str | None = None,
    mode: str = "groups",
    splits: list | None = None,
    groups: list | None = None,
    palette: str | list | dict | None = None,
    background: pd.DataFrame | None = None,
    annot: dict | None = None,
    annot_loc: str = "title",
    show_n: bool = False,
    bw: float | None = None,
    ncols: int | None = None,
    figsize_per_ax=(4, 3.2),
    title: str | None = None,
):
    """Boundary-corrected KDE (kde_curve) of `x_key`, one panel per value of
    `split_by` (gene, cell type...), one curve per value of `group_by`
    (replicate unit, default "sample").

    mode="groups"  : one panel per split, one curve per value of `group_by`.
    mode="sem"     : one panel per split, mean +/- SEM across the groups of
                     each condition. Requires `condition`.
    mode="both"    : one split per row, two panels -> left: one curve per
                     group (coloured by condition), right: mean +/- SEM
                     (shared y axis). Requires `condition`; ncols ignored.

    condition  : column of `data` giving the condition of each group
                 (e.g. "genotype"); one value per group.
    splits     : values of `split_by` to plot, in this order (None = all).
    groups     : values of `group_by` to keep (None = all).
    palette    : dict {group: colour} or {condition: colour}, or a seaborn
                 palette name / list. None = default colours, one per group
                 (or one per condition if `condition` is given).
    background : optional grey reference (e.g. all transcripts / all cells):
                 mean of the per-group curves if it has a `group_by` column,
                 else pooled.
    annot      : optional {split: text}, e.g. one line of stats. Put on the
                 SEM panel in mode "sem" / "both". Keep it short: the full
                 stats belong in a table.
    annot_loc  : where to write `annot`: "title" (small grey line between
                 the title and the plot, default), "below" (under the x
                 axis) or "inside" (top-left corner, may hide the curves).
    show_n     : add the number of points (transcripts / cells) to each
                 panel title. Off by default: the statistical unit is the
                 group (sample), whose n is in the legend.
    bw         : bandwidth passed to kde_curve (None = Scott, floored).
    ncols      : panels per row (modes "groups" / "sem"), default 4.
    """
    grid = np.linspace(0, 1, 201)
    if annot_loc not in ("title", "below", "inside"):
        raise ValueError('annot_loc must be "title", "below" or "inside"')
    if mode not in ("groups", "sem", "both"):
        raise ValueError('mode must be "groups", "sem" or "both"')
    if mode != "groups" and condition is None:
        raise ValueError(f'mode="{mode}" needs `condition` (column giving the condition of each group)')
    if splits is None:
        splits = list(pd.unique(data[split_by]))
    if groups is None:
        groups = list(pd.unique(data[group_by]))
    data = data[data[split_by].isin(splits) & data[group_by].isin(groups)]
    groups = [g for g in groups if g in set(data[group_by])]

    group_cond = None
    if condition is not None:
        group_cond = _group_conditions(data, group_by, condition)
        groups = _order_by_palette(groups, group_cond, palette)
    colors, legend_colors, by_cond = _resolve_colors(groups, group_cond, palette)

    bg = None
    if background is not None:
        if group_by in background.columns:
            bg = np.nanmean([kde_curve(g[x_key].values, grid, bw=bw)
                             for _, g in background.groupby(group_by, observed=True)], axis=0)
        else:
            bg = kde_curve(background[x_key].values, grid, bw=bw)

    def _style(ax, ttl):
        if bg is not None:
            ax.fill_between(grid, bg, color="0.88", zorder=0)
        ax.set_xlim(0, 1)
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel(x_key)
        ax.set_ylabel("density")

    kinds = {"groups": ["groups"], "sem": ["sem"], "both": ["groups", "sem"]}[mode]
    per_split = len(kinds)
    ncols = 1 if mode == "both" else min(ncols or 4, len(splits))
    nrows = int(np.ceil(len(splits) / ncols))
    fig, axes = plt.subplots(nrows, ncols * per_split, squeeze=False,
                             figsize=(figsize_per_ax[0] * ncols * per_split, figsize_per_ax[1] * nrows))
    flat = axes.flat
    n_per_cond = {}
    for sp in splits:
        sub = data[data[split_by] == sp]
        n_txt = f" (n={len(sub):,})" if show_n else ""
        curves = {g: kde_curve(s[x_key].values, grid, bw=bw) for g, s in sub.groupby(group_by, observed=True)
                  if g in colors}
        ax_l = None
        if "groups" in kinds:
            ax = ax_l = next(flat)
            for g in groups:
                if g in curves:
                    ax.plot(grid, curves[g], color=colors[g], lw=1.4)
            _style(ax, f"{sp}{n_txt}" + (f" - per {group_by}" if mode == "both" else ""))
        if "sem" in kinds:
            ax = next(flat)
            if ax_l is not None:
                ax.sharey(ax_l)
            for c, col in legend_colors.items():
                cc = np.array([curves[g] for g in groups if group_cond[g] == c and g in curves])
                cc = cc[~np.isnan(cc).all(1)] if len(cc) else cc
                if len(cc) == 0:
                    continue
                n_per_cond[c] = len(cc)
                m = np.nanmean(cc, 0)
                se = np.nanstd(cc, 0, ddof=1) / np.sqrt(len(cc)) if len(cc) > 1 else np.zeros_like(m)
                ax.plot(grid, m, color=col, lw=2.2)
                ax.fill_between(grid, m - se, m + se, color=col, alpha=0.25)
            _style(ax, f"{sp} - mean ± SEM" if mode == "both" else f"{sp}{n_txt}")
        if annot and sp in annot:
            _place_annot(ax, annot[sp], annot_loc)
    for ax in flat:
        ax.axis("off")

    labels = {k: (f"{k} (n={n_per_cond[k]})" if k in n_per_cond else str(k)) for k in legend_colors}
    leg_title = condition if by_cond else group_by

    if mode == "sem":
        leg_title += "\n(mean ± SEM)"
    handles = [mlines.Line2D([], [], color=col, lw=2, label=labels[k]) for k, col in legend_colors.items()]

    if bg is not None:
        handles.append(plt.Rectangle((0, 0), 1, 1, color="0.88", label="background"))
    right = 1 - 1.8 / fig.get_figwidth()   # keep ~1.8 inch on the right for the legend
    fig.tight_layout(rect=(0, 0, right, 0.96 if title else 1))
    fig.legend(handles=handles, title=leg_title, loc="center left",
               bbox_to_anchor=(right, 0.5), frameon=False, fontsize=8)
    
    if title:
        fig.suptitle(title)
    return fig


def boxplot_by_groups(
    data: pd.DataFrame,
    x_key: str,
    split_by: str,
    group_by: str = "sample",
    condition: str | None = None,
    splits: list | None = None,
    groups: list | None = None,
    palette: str | list | dict | None = None,
    stat: str = "median",
    hue: str | dict | None = None,
    hue_label: str | None = None,
    hue_cmap: str = "viridis",
    hline: float | dict | None = None,
    annot: dict | None = None,
    annot_loc: str = "title",
    ylim: tuple | None = (0, 1),
    xtick_rotation: float | None = None,
    ncols: int | None = None,
    figsize_per_ax: tuple = (2.6, 3.2),
    title: str | None = None,
):
    """Box + points of a per-group summary of `x_key` (median by default),
    one panel per value of `split_by`. Companion of kde_by_groups (same
    arguments): the group (replicate, default "sample") is the statistical
    unit, not the transcript / cell.

    condition : column of `data` giving the condition of each group -> one
                box per condition, one point per group. None = one box with
                all groups.
    palette   : same rules as kde_by_groups. Colours by condition -> boxes
                coloured, points dark; colours by group -> grey box(es),
                points coloured by group.
    stat      : any pandas aggregation ("median", "mean", "std", ...).
    hue       : optional numeric value per group to colour the points
                (e.g. age): a column of `data` (one value per group) or a
                dict {group: value}; colour bar with `hue_cmap`, labelled
                `hue_label` (default: the column name).
    hline     : reference line, a value or {split: value} (e.g. background median).
    annot / annot_loc : as in kde_by_groups.
    ylim      : y limits (shared by all panels); None = automatic.
    xtick_rotation : angle of the condition labels; None = automatic
                (45° if more than 3 conditions or long labels, else 0).
    """
    if splits is None:
        splits = list(pd.unique(data[split_by]))
    if groups is None:
        groups = list(pd.unique(data[group_by]))
        
    data = data[data[split_by].isin(splits) & data[group_by].isin(groups)]
    groups = [g for g in groups if g in set(data[group_by])]
    group_cond = _group_conditions(data, group_by, condition) if condition else None
    groups = _order_by_palette(groups, group_cond, palette)
    colors, legend_colors, by_cond = _resolve_colors(groups, group_cond, palette)

    summ = (data.groupby([split_by, group_by], observed=True)[x_key].agg(stat)
            .rename("value").reset_index())
    summ["_x"] = summ[group_by].map(group_cond) if group_cond else "all"
    order = list(dict.fromkeys(group_cond[g] for g in groups)) if group_cond else ["all"]
    if isinstance(hue, str):
        hue_label = hue_label or hue
        hue = data.groupby(group_by, observed=True)[hue].first().to_dict()
    if hue is not None:
        norm = plt.Normalize(min(hue.values()), max(hue.values()))
        cmap = plt.get_cmap(hue_cmap)
        pt_color = {g: cmap(norm(hue[g])) for g in groups}
    else:
        pt_color = {g: ("0.15" if by_cond else colors[g]) for g in groups}
    box_color = {c: (legend_colors[c] if by_cond else "0.8") for c in order}

    ncols = min(ncols or 4, len(splits))
    nrows = int(np.ceil(len(splits) / ncols))
    fig, axes = plt.subplots(
        nrows, ncols, 
        figsize=(figsize_per_ax[0] * ncols, figsize_per_ax[1] * nrows),
        squeeze=False, sharey=True)
    
    rot = xtick_rotation
    if rot is None:
        rot = 45 if (len(order) > 3 or max(len(str(c)) for c in order) > 8) else 0
    rng = np.random.default_rng(0)
    for ax, sp in zip(axes.flat, splits):
        s = summ[summ[split_by] == sp]
        vals = [s.loc[s["_x"] == c, "value"].to_numpy() for c in order]
        bp = ax.boxplot(vals, positions=range(len(order)), widths=0.6, showfliers=False, patch_artist=True)
        for patch, c in zip(bp["boxes"], order):
            patch.set(facecolor=box_color[c], alpha=0.5)
        for med in bp["medians"]:
            med.set(color="k")
        for _, r in s.iterrows():
            xi = order.index(r["_x"]) + rng.uniform(-0.12, 0.12)
            ax.scatter(xi, r["value"], s=45, color=pt_color[r[group_by]], edgecolor="k", lw=0.5, zorder=3)
        if hline is not None:
            h = hline.get(sp, np.nan) if isinstance(hline, dict) else hline
            ax.axhline(h, color="0.5", ls=":", lw=1)
        ax.set_xticks(range(len(order)), [str(c) for c in order] if group_cond else [""])
        if rot:
            ax.tick_params(axis="x", labelrotation=rot)
            for lab in ax.get_xticklabels():
                lab.set_horizontalalignment("right")
                lab.set_rotation_mode("anchor")
        ax.set_title(str(sp), fontsize=10)
        if ylim is not None:
            ax.set_ylim(*ylim)
        if annot and sp in annot:
            _place_annot(ax, annot[sp], annot_loc)
    for ax in axes[:, 0]:
        ax.set_ylabel(f"{stat} {x_key} (per {group_by})")
    for ax in axes.flat[len(splits):]:
        ax.axis("off")

    right = 1 - 1.8 / fig.get_figwidth()
    fig.tight_layout(rect=(0, 0, right, 0.96 if title else 1))
    if hue is not None:
        cax = fig.add_axes([right + 0.02, 0.15, 0.012, 0.3])
        fig.colorbar(plt.cm.ScalarMappable(cmap=cmap, norm=norm), cax=cax, label=hue_label or "")
    if not by_cond:
        handles = [mlines.Line2D([], [], ls="", marker="o", markeredgecolor="k", color=pt_color[g], label=str(g))
                   for g in groups]
        fig.legend(handles=handles, title=group_by, loc="upper left", bbox_to_anchor=(right, 0.95),
                   frameon=False, fontsize=8)
    if title:
        fig.suptitle(title)
    return fig


def plot_param_by_sample(
    df_dict, 
    column, 
    ncols=4, 
    cmap='viridis',
    shared_scale=True, 
    figsize_per_ax=(4, 4),
    markersize=1, 
    **plot_kwargs
):
    """
    Affiche un subplot par sample pour visualiser une colonne donnée
    présente dans chaque GeoDataFrame du dico.

    Parameters
    ----------
    df_dict : dict[str, GeoDataFrame]
    column : str
        Colonne à visualiser (ex: 'dst_along_norm')
    ncols : int
        Nombre de colonnes dans la grille de subplots
    shared_scale : bool
        Si True, utilise un vmin/vmax commun à tous les samples
    """
    samples = list(df_dict.keys())
    n = len(samples)
    nrows = int(np.ceil(n / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(figsize_per_ax[0]*ncols,
                                                      figsize_per_ax[1]*nrows))
    axes = np.atleast_1d(axes).ravel()

    if shared_scale:
        vmin = min(df[column].min() for df in df_dict.values())
        vmax = max(df[column].max() for df in df_dict.values())
    else:
        vmin = vmax = None

    for ax, samp in zip(axes, samples):
        df_dict[samp].plot(
            column=column, ax=ax, cmap=cmap,
            vmin=vmin, vmax=vmax,
            markersize=markersize,
            legend=False,
            **plot_kwargs
        )
        ax.set_title(samp, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])

    # cacher les axes vides
    for ax in axes[n:]:
        ax.axis('off')

    # une seule colorbar partagée
    if shared_scale:
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=vmin, vmax=vmax))
        sm._A = []
        fig.colorbar(sm, ax=axes[:n].tolist(), shrink=0.6, label=column)

    return fig, axes