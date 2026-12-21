import anndata as ad
import matplotlib.pyplot as plt
import seaborn as sns
from statannotations.Annotator import Annotator
from itertools import combinations
# import re

import numpy as np
import pandas as pd
from scipy import stats as ss

STATS_COLUMNS = ["group", "group1", "group2", "pvalue", "label"]

DEFAULT_PVALUE_THRESHOLDS = [
    [1e-4, "****"],
    [1e-3, "***"],
    [1e-2, "**"],
    [0.05, "*"],
]

# def compute_proportions(
#     adata: ad.AnnData,
#     sample_col: str = "sample",
#     condition_col: str = "condition",
#     group_col: str = "cell_type",
# ) -> pd.DataFrame:
#     """Compute per-sample group proportions in long format.

#     Groups absent from a sample get a proportion of 0 (not NaN).

#     Parameters
#     ----------
#     adata
#         AnnData object.
#     sample_col
#         Sample (replicate) key in ``adata.obs``.
#     condition_col
#         Condition key in ``adata.obs``.
#     group_col
#         Group key in ``adata.obs`` (cell type, cluster...).

#     Returns
#     -------
#     Long DataFrame with columns ``sample_col``, ``condition_col``, ``group_col``
#     and ``value`` (proportion).
#     """
#     df = adata.obs[[sample_col, condition_col, group_col]]
#     counts = (
#         df.groupby([sample_col, condition_col, group_col], observed=True)
#         .size()
#         .unstack(fill_value=0)
#     )
#     props = counts.div(counts.sum(axis=1), axis=0).reset_index()
#     props = props.melt(id_vars=[sample_col, condition_col], var_name=group_col, value_name="value")
#     return props

# def _select_groups(
#     adata: ad.AnnData,
#     group_col: str,
#     group_only: str | list | None,
#     group_top: int | None,
# ) -> list:
#     """Return the ordered list of groups to plot."""
#     if isinstance(group_only, str):
#         return [group_only]
#     if group_only:
#         return list(group_only)
#     counts = adata.obs[group_col].value_counts()
#     return list(counts.head(group_top).index) if group_top else list(adata.obs[group_col].unique())


# def _resolve_condition_order(adata: ad.AnnData, condition_col: str, condition_order: list | None) -> list:
#     """Return the condition order, defaulting to the order found in ``adata.obs``."""
#     return list(condition_order) if condition_order else list(adata.obs[condition_col].unique())

# def _empty_stats() -> pd.DataFrame:
#     return pd.DataFrame(columns=STATS_COLUMNS)


# def _finalize_stats(df: pd.DataFrame) -> pd.DataFrame:
#     """Add missing schema columns and return them in the standard order."""
#     df = df.copy()
#     for col in STATS_COLUMNS:
#         if col not in df.columns:
#             df[col] = np.nan
#     df["group"] = df["group"].astype(str)
#     return df[STATS_COLUMNS].reset_index(drop=True)



def scis_prop(
    adata: ad.AnnData,
    sample_col: str = "sample",
    condition_col: str = 'condition',
    group_col: str = "cell_type",
    group_only: str | list = None,
    group_top: int = None,
    strip_hue_col: str = None,
    palette_box: dict = None,
    palette_strip: dict = None,
    condition_order: list = None, # ["CTRL", "PAH"],  # might be possible to provide more conditions
    stat_test: str = "t-test_ind", #t-test_ind, t-test_welch, t-test_paired, Mann-Whitney, Mann-Whitney-gt, Mann-Whitney-ls, Levene, Wilcoxon, Kruskal, Brunner-Munzel
    ncols: int = 4,
    sub_figsize: tuple = (5,5),
    hspace: float = 0.5, 
    wspace: float = 0.5,
    save: str | None = None,
    rotate:int = 0,
    bbox_to_anchor=(0.98, 0.5),
):
    """Compute per zone celltype proportion between 2 conditions using replicate for statistical testing

    Parameters
    ----------
    adata
        AnnData object.
    group_by
        group
    group_only
        just plot this group
    split_by
        x value split_by
    split_only
        focus on this split_by
    split_by_top
        top split_by to consider
    replicate
        replicate key in adata.obs
    condition
        condition key in adata.obs
    condition_order
        tuple of the x conditions to test
    
    figsize
        figure size
    Returns
    -------

    """
    def make_pairs(data, condition_col, condition_order=None):
        levels = data[condition_col].dropna().unique().tolist()
        if condition_order is not None:
            levels = [x for x in condition_order if x in levels]
        if len(levels) < 2:
            return []
        return list(combinations(levels, 2))

    df = adata.obs[[sample_col, condition_col, group_col]]
    nb_cells = df.groupby([sample_col, condition_col, group_col]).size().unstack()
    nb_cells = nb_cells.div(nb_cells.sum(axis=1), axis=0).reset_index()
    nb_cells = nb_cells.melt(id_vars=[sample_col, condition_col])
    nb_cells = nb_cells.dropna()

    if isinstance(group_only, str):
        group_only = [group_only]

    if group_only:
        nb_cells = nb_cells[nb_cells[group_col].isin(group_only)]
    elif group_top:
        group_only = list(df[group_col].value_counts().head(group_top).index)
        nb_cells = nb_cells[nb_cells[group_col].isin(group_only)]
    else:
        group_only = list(df[group_col].unique())

    if not condition_order:
        condition_order = list(adata.obs[condition_col].unique())

    nrows = (len(group_only) + ncols - 1) // ncols

    fig = plt.figure(figsize=(sub_figsize[0]*ncols, sub_figsize[1]*nrows))
    plt.subplots_adjust(hspace=hspace, wspace=wspace)

    legend_handles = None
    legend_labels = None

    for i, group in enumerate(group_only, 1):
        ax = fig.add_subplot(nrows, ncols, i)
        data_sub = nb_cells[nb_cells[group_col] == group]

        sns.boxplot(
            data=data_sub,
            x=condition_col,
            y="value",
            order=condition_order,
            width=0.7,
            # gap=0.1,
            showfliers=False,
            linewidth=0.2,
            ax=ax,
            palette=palette_box
        )

        if strip_hue_col:
            strip_df = adata.obs[[sample_col, strip_hue_col]].drop_duplicates()
            st_dict = dict(zip(strip_df[sample_col], strip_df[strip_hue_col].astype(str)))
            data_sub = data_sub.copy()
            data_sub[strip_hue_col] = data_sub[sample_col].map(st_dict)
            sns.stripplot(
                data=data_sub,
                x=condition_col,
                y="value",
                hue=strip_hue_col,
                palette=palette_strip,
                dodge=False,
                jitter=0.12,
                size=6,
                linewidth=0.2,
                edgecolor="black",
                ax=ax,
                legend=(legend_handles is None)
            )
        else:
            sns.stripplot(
                data=data_sub,
                x=condition_col,
                y="value",
                palette=palette_box,
                dodge=False,
                jitter=0.12,
                size=6,
                linewidth=0.2,
                edgecolor="black",
                ax=ax,
                legend=(legend_handles is None)
            )
        if strip_hue_col and i==1:
            legend_handles, legend_labels = ax.get_legend_handles_labels()
            ax.legend_.remove()
        pairs = make_pairs(data_sub, condition_col, condition_order)
        
        if pairs:
            annotator = Annotator(
                ax, pairs, data=data_sub,
                x=condition_col, y="value",
                order=condition_order
            )
            annotator.configure(
                test=stat_test,
                text_format="star",
                hide_non_significant=True,
                line_width=0.2,
                text_offset=0.15,
                pvalue_thresholds=DEFAULT_PVALUE_THRESHOLDS
            )
            annotator.apply_and_annotate()

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.set_title(group)
        ax.set_xlabel("")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=rotate) #, size=6)

        if i%ncols == 1:
            ax.set_ylabel("Proportion")
        else:
            ax.set_ylabel("")
    
    if strip_hue_col and legend_handles:
        fig.legend(
            legend_handles,
            legend_labels,
            title=strip_hue_col,
            loc="center right",
            frameon=True,
            bbox_to_anchor=bbox_to_anchor,
            fontsize=12,    
            title_fontsize=14  
        )
    if isinstance(save, str):
        plt.savefig(save, bbox_inches="tight")
    plt.show()



def scis_prop_OLD(
    adata: ad.AnnData,
    sample_col: str = "sample",
    condition_col: str = 'condition',
    group_col: str = "cell_type",
    group_only: str | list = None,
    group_top: int = None,
    strip_hue_col: str = None,
    palette_box: dict = None,
    palette_strip: dict = None,
    condition_order: list = None, # ["CTRL", "PAH"],  # might be possible to provide more conditions
    stat_test: str = "t-test_ind", #t-test_ind, t-test_welch, t-test_paired, Mann-Whitney, Mann-Whitney-gt, Mann-Whitney-ls, Levene, Wilcoxon, Kruskal, Brunner-Munzel
    figsize: tuple = (6, 3),
    title: str = None,
    save: str | None = None,
):
    """Compute per zone celltype proportion between 2 conditions using replicate for statistical testing

    Parameters
    ----------
    adata
        AnnData object.
    group_by
        group
    group_only
        just plot this group
    split_by
        x value split_by
    split_only
        focus on this split_by
    split_by_top
        top split_by to consider
    replicate
        replicate key in adata.obs
    condition
        condition key in adata.obs
    condition_order
        tuple of the x conditions to test
    
    figsize
        figure size
    Returns
    -------

    """
    # sns.set_theme(style="whitegrid", palette="pastel")
    df = adata.obs[[sample_col, condition_col, group_col]]

    nb_cells = df.groupby([sample_col, condition_col, group_col]).size().unstack()
    nb_cells = nb_cells.div(nb_cells.sum(axis=1), axis=0).reset_index()
    nb_cells = nb_cells.melt(id_vars=[sample_col, condition_col])
    nb_cells = nb_cells.dropna()

    if isinstance(group_only, str):
        group_only = [group_only]

    if group_only:
        nb_cells = nb_cells[nb_cells[group_col].isin(group_only)]
    elif group_top:
        group_only = list(df[group_col].value_counts().head(group_top).index)
        nb_cells = nb_cells[nb_cells[group_col].isin(group_only)]
    else:
        group_only = list(df[group_col].unique())

    if not condition_order:
        condition_order = list(adata.obs[condition_col].unique())

    pairs_comb = list(combinations(condition_order,2))
    pairs = []

    for grp in group_only:
        for prs in pairs_comb:
            conds = nb_cells[nb_cells[group_col] == grp][condition_col].unique()
            if (prs[0] in conds) and (prs[1] in conds):
                pairs.append(((grp, prs[0]), (grp, prs[1])))
            else:
                print(f'paire {prs} in {grp} not exists')

    hue_plot_params = {
        "data": nb_cells,
        "x": group_col,
        "y": "value",
        "order": group_only,
        "hue": condition_col,
        "hue_order": condition_order,
        "palette": palette_box,
    }

    if len(pairs) > 0:
        _, ax = plt.subplots(1, 1, figsize=figsize)
        sns.boxplot(ax=ax, **hue_plot_params, boxprops={"alpha": 0.8}, showfliers=False, linecolor= 'black', linewidth=0.2, gap=0.3, width=.5)
        if strip_hue_col:
            strip_df = adata.obs[[sample_col, strip_hue_col]].drop_duplicates()
            st_dict = dict(zip(strip_df[sample_col], strip_df[strip_hue_col].astype(str)))
            nb_cells[strip_hue_col] = nb_cells[sample_col].map(st_dict)
            hue_striplot_params = {
                "data": nb_cells,
                "x": group_col,
                "y": "value",
                "order": group_only,
                "hue": strip_hue_col,
                # "hue_order": strip_order,
                "palette": palette_strip,
            }
            sns.stripplot(ax=ax, **hue_striplot_params, dodge=True, edgecolor="black", linewidth=0.2, size=5)
        else: 
            sns.stripplot(ax=ax, **hue_plot_params, dodge=True, edgecolor="black", linewidth=0.2, size=5)

        annotator = Annotator(ax, pairs, **hue_plot_params)
        annotator.configure(
            test=stat_test, 
            text_format="star",
            hide_non_significant=True,
            text_offset=0.2,
            line_width = 0.2,
            pvalue_thresholds=DEFAULT_PVALUE_THRESHOLDS,  # removing ns as won't be shown
        )
        annotator.apply_and_annotate()
        
        if strip_hue_col:
            plt.legend(bbox_to_anchor=(1.03, 1), loc=2, borderaxespad=0.0)
        else:
            handles, labels = ax.get_legend_handles_labels()
            plt.legend(
                handles[0:len(condition_order)], labels[0:len(condition_order)], 
                bbox_to_anchor=(1.03, 1), loc=2, borderaxespad=0.0)

        ax.set_xticklabels(ax.get_xticklabels(), rotation=90, size=6)
        # ax.set_yticklabels(ax.get_yticklabels(), size=6)
        # ax.xaxis.grid(True)
        ax.yaxis.grid(True)
        ax.set(ylabel="")
        ax.set_title(title)
        plt.tight_layout()

        if isinstance(save, str):
            plt.savefig(save, bbox_inches="tight")
        plt.show()



# def scis_prop(
#     adata: ad.AnnData,
#     group_by: str = "scmusk_T4",
#     group_only: str = "",
#     split_by: str = "anatomy",
#     split_only: str = "",
#     split_by_top: int = 5,
#     test="Mann-Whitney",
#     replicate: str = "sample",
#     condition: str = "group",
#     condition_order: tuple = ["CTRL", "PAH"],  # might be possible to provide more conditions
#     figsize: tuple = (6, 3),
#     rotation = 0,
#     size = 16,
#     xlegend = 'Cell types',
#     **kwargs,
# ):
#     """Compute per zone celltype proportion between 2 conditions using replicate for statistical testing

#     Parameters
#     ----------
#     adata
#         AnnData object.
#     group_by
#         group
#     group_only
#         just plot this group
#     split_by
#         x value split_by
#     split_only
#         focus on this split_by
#     split_by_top
#         top split_by to consider
#     replicate
#         replicate key in adata.obs
#     condition
#         condition key in adata.obs
#     condition_order
#         tuple of the x conditions to test
    
#     figsize
#         figure size
#     Returns
#     -------

#     """
#     sns.set_theme(style="whitegrid", palette="pastel")
#     l = list(adata.obs[group_by].unique())
#     if group_only:
#         l = [group_only]

#     for n in l:
#         print(n)
#         df = adata[adata.obs[group_by] == n].obs[[replicate, condition, split_by]]
#         df2 = df.groupby([replicate, condition, split_by])[split_by].count().unstack()
#         df2 = df2.div(df2.sum(axis=1), axis=0).reset_index()
#         df2 = df2.melt(id_vars=[replicate, condition])
#         df2 = df2.dropna()
#         df2 = df2[df2.value > 0]
        
#         hits = list(df[split_by].value_counts().head(split_by_top).keys())
#         df2 = df2[df2[split_by].isin(hits)]

#         if split_only:
#             df2 = df2[df2[split_by].isin(split_only)]
#             hits = split_only

#         split_order = hits

#         pairs = []
#         for s in split_order:
#             if len(df2[df2[split_by] == s][condition].unique()) > 1:
#                 pairs.append([(s, condition_order[0]), (s, condition_order[1])])
#                 if(len(condition_order) > 2):
#                     pairs.append([(s, condition_order[0]), (s, condition_order[2])])
#                     pairs.append([(s, condition_order[1]), (s, condition_order[2])])

#         hue_plot_params = {
#             "data": df2,
#             "x": split_by,
#             "y": "value",
#             "order": split_order,
#             "hue": condition,
#             "hue_order": condition_order,
#             # "palette": pal_group,
#         }

#         if len(pairs) > 0:
#             fig, ax = plt.subplots(1, 1, figsize=figsize)
#             sns.boxplot(ax=ax, **hue_plot_params, showfliers=False, linewidth=0.5, **kwargs)
#             # sns.boxplot(ax=ax, **hue_plot_params, boxprops={"alpha": 0.8}, showfliers=False, linewidth=0.5)
#             sns.stripplot(ax=ax, **hue_plot_params, dodge=True, edgecolor="black", linewidth=0.5, size=3, **kwargs)

#             annotator = Annotator(ax, pairs, **hue_plot_params)
#             annotator.configure(test= test, text_format="star")
#             annotator.apply_and_annotate()

#             handles, labels = ax.get_legend_handles_labels()
#             l = plt.legend(handles[0:len(condition_order)], 
#                            labels[0:len(condition_order)], 
#                            bbox_to_anchor=(1.05, 1), loc=2, borderaxespad=0.0)

#             ax.set_xticklabels(ax.get_xticklabels(), 
#                                rotation=rotation, 
#                                size=size)
#             ax.set_yticklabels(ax.get_yticklabels(), size=size)
#             ax.xaxis.grid(True)
#             ax.yaxis.grid(True)
#             ax.set(ylabel="")
#             ax.set_title(str(n))
#             plt.xlabel(xlegend, fontsize=size)
#             plt.ylabel('Proportions', fontsize=size)
#             plt.tight_layout()
