import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import pdist
import ternary
# from compartmentalization import compute_gene_compartment_percentages

def prepare_subcellular_data(
    df,
    cytoplasm_col="cytoplasm",
    nuclear_col="nuclear",
    outside_col="outside",
    min_total_counts=0
):
    cols = [cytoplasm_col, nuclear_col, outside_col]

    df_counts = df[cols].dropna().copy()
    df_counts["total"] = df_counts[cols].sum(axis=1)

    df_counts = df_counts[df_counts["total"] >= min_total_counts]

    df_percent = (
        df_counts[cols]
        .div(df_counts["total"], axis=0)
        * 100
    )

    colors = {
        cytoplasm_col: "#4daf4a",
        nuclear_col: "#377eb8",
        outside_col: "#984ea3"
    }

    return df_counts, df_percent, cols, colors

def plot_clustered_heatmap(df_percent, ax=None, cmap="viridis"):
    if ax is None:
        fig, ax = plt.subplots(figsize=(4, 8))

    row_linkage = linkage(pdist(df_percent.values), method="average")

    cg = sns.clustermap(
        df_percent,
        row_linkage=row_linkage,
        col_cluster=False,
        cmap=cmap,
        figsize=(4, 6)
    )

    gene_order = cg.dendrogram_row.reordered_ind
    plt.close(cg.fig)

    df_ordered = df_percent.iloc[gene_order]

    sns.heatmap(
        df_ordered,
        ax=ax,
        cmap=cmap,
        cbar=True,
        yticklabels=False,
        vmin=0,
        vmax=100
    )

    ax.set_title("Heatmap — gènes x compartiments")
    ax.set_xlabel("Compartiment")
    ax.set_ylabel("Gènes")

    return ax


def plot_ternary_dominance(
    df_percent,
    cytoplasm_col="cytoplasm",
    nuclear_col="nuclear",
    outside_col="outside",
    colors=None,
    ax=None,
    point_size=8,
    alpha=0.35
):
    cols = [cytoplasm_col, nuclear_col, outside_col]

    if colors is None:
        colors = {
            cytoplasm_col: "#4daf4a",
            nuclear_col: "#377eb8",
            outside_col: "#984ea3"
        }

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))

    scale = 100
    figure, tax = ternary.figure(ax=ax, scale=scale)

    tax.boundary(linewidth=1.5)
    tax.gridlines(color="gray", multiple=25, linewidth=0.5, alpha=0.4)

    dominant = df_percent[cols].idxmax(axis=1)

    for comp in cols:
        sub = df_percent.loc[dominant == comp]

        points = list(
            zip(
                sub[cytoplasm_col],
                sub[nuclear_col],
                sub[outside_col]
            )
        )

        tax.scatter(
            points,
            marker="o",
            s=point_size,
            alpha=alpha,
            color=colors[comp],
            label=comp
        )

    tax.left_axis_label(f"{nuclear_col} (%)", fontsize=10)
    tax.right_axis_label(f"{outside_col} (%)", fontsize=10)
    tax.bottom_axis_label(f"{cytoplasm_col} (%)", fontsize=10)

    tax.ticks(
        axis="lbr",
        multiple=25,
        linewidth=0.8,
        fontsize=8,
        tick_formats="%d%%"
    )

    tax.clear_matplotlib_ticks()

    tax.get_axes().legend(
        title="Dominant",
        loc="upper right",
        bbox_to_anchor=(1.35, 1.0),
        frameon=False
    )

    tax.set_title("Ternary plot — couleur selon le compartiment dominant")

    return tax



def plot_pca_subcellular(
    df_percent,
    cols,
    colors,
    ax=None,
    point_size=6,
    alpha=0.35
):
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 5))

    pca = PCA(n_components=2)
    coords = pca.fit_transform(df_percent[cols].values)

    dominant = df_percent[cols].idxmax(axis=1)

    for comp in cols:
        mask = dominant == comp

        ax.scatter(
            coords[mask, 0],
            coords[mask, 1],
            s=point_size,
            alpha=alpha,
            label=comp,
            color=colors[comp]
        )

    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.5)

    ax.set_title("PCA — profils subcellulaires")
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0] * 100:.1f}% variance)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1] * 100:.1f}% variance)")
    ax.legend(frameon=False)

    return ax, pca



def plot_distributions(df_percent, cols, colors, axes=None):
    if axes is None:
        fig, axes = plt.subplots(1, len(cols), figsize=(15, 4))

    for ax, col in zip(axes, cols):
        sns.kdeplot(
            df_percent[col],
            ax=ax,
            fill=True,
            alpha=0.35,
            color=colors[col]
        )

        median = df_percent[col].median()

        ax.axvline(
            median,
            linestyle="--",
            color="black",
            linewidth=1
        )

        ax.set_title(f"Distribution — {col}\nMédiane = {median:.1f}%")
        ax.set_xlabel("Pourcentage de transcripts")
        ax.set_ylabel("Densité")
        ax.set_xlim(0, 100)

    return axes


def plot_top_enriched_genes(
    df_percent,
    df_counts,
    cols,
    colors,
    top_n=10,
    axes=None,
    figsize=(15, 5)
):
    if axes is None:
        fig, axes = plt.subplots(1, len(cols), figsize=figsize)

    for ax, col in zip(axes, cols):

        top_genes = (
            df_percent
            .sort_values(col, ascending=False)
            .head(top_n)
        )

        totals = df_counts.loc[top_genes.index, "total"]

        bars = ax.barh(
            top_genes.index[::-1],
            top_genes[col][::-1],
            color=colors[col]
        )

        for bar, gene in zip(bars, top_genes.index[::-1]):
            pct = top_genes.loc[gene, col]
            total = totals.loc[gene]

            ax.text(
                pct + 1,
                bar.get_y() + bar.get_height() / 2,
                f"{pct:.1f}%   (n={int(total):,})",
                va="center",
                fontsize=9
            )

        ax.set_xlim(0, 120)
        ax.set_xlabel(f"{col} (%)")
        ax.set_title(f"Top {top_n} enrichis {col}")

    sns.despine()
    return axes

def plot_subcellular_transcript_views(
    df,
    cytoplasm_col="cytoplasm",
    nuclear_col="nuclear",
    outside_col="outside",
    top_n=10,
    min_total_counts=0,
    figsize=(18, 14),
    save_path=None
):
    df_counts, df_percent, cols, colors = prepare_subcellular_data(
        df,
        cytoplasm_col=cytoplasm_col,
        nuclear_col=nuclear_col,
        outside_col=outside_col,
        min_total_counts=min_total_counts
    )

    fig = plt.figure(figsize=figsize)

    ax1 = plt.subplot2grid((3, 3), (0, 0), rowspan=2)
    plot_clustered_heatmap(df_percent, ax=ax1)

    ax2 = plt.subplot2grid((3, 3), (0, 1))
    plot_ternary_dominance(
        df_percent,
        cytoplasm_col=cytoplasm_col,
        nuclear_col=nuclear_col,
        outside_col=outside_col,
        colors=colors,
        ax=ax2
    )

    ax3 = plt.subplot2grid((3, 3), (0, 2))
    plot_pca_subcellular(df_percent, cols, colors, ax=ax3)

    axes_dist = [
        plt.subplot2grid((3, 3), (2, 0)),
        plt.subplot2grid((3, 3), (2, 1)),
        plt.subplot2grid((3, 3), (2, 2))
    ]

    plot_distributions(df_percent, cols, colors, axes=axes_dist)

    plt.tight_layout()

    if save_path is not None:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")

    plt.show()

    fig2, axes = plt.subplots(1, 3, figsize=(15, 5))

    plot_top_enriched_genes(
        df_percent,
        df_counts,
        cols,
        colors,
        top_n=top_n,
        axes=axes
    )

    plt.tight_layout()

    if save_path is not None:
        fig2.savefig(
            save_path.replace(".png", "_top_genes.png"),
            dpi=300,
            bbox_inches="tight"
        )

    plt.show()

    return df_counts, df_percent
