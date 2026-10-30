import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def kde_by_group(
    gdf,
    split_by='celltype_plot',
    group_by='timepoint',
    x_key='dst_centroid_norm',
    palette=None,
    ncols=4,
    figsize_per_ax=(5, 5),
    cut=0,
    # fontsize=14,
    hspace=0.9,
    wspace=0.5,
):
    # plt.rcParams.update({'font.size': fontsize})

    categories = gdf[split_by].unique().tolist()
    n = len(categories)
    nrows = int(np.ceil(n / ncols))

    plt.figure(figsize=(figsize_per_ax[0] * ncols, figsize_per_ax[1] * nrows))
    plt.subplots_adjust(hspace=hspace, wspace=wspace)

    for i, cat in enumerate(categories):
        sub_df = gdf[gdf[split_by] == cat].copy()
        sub_df = sub_df.sort_values(by=x_key).reset_index()

        ax = plt.subplot(nrows, ncols, i + 1)
        sns.kdeplot(
            sub_df,
            x=x_key,
            hue=group_by,
            palette=palette,
            cut=cut,
            ax=ax,
        )
        ax.set_title(cat)
        ax.set_xlabel('Distance')

    plt.show()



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