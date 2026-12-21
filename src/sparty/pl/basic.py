import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns
import spatialdata as sd
import anndata as ad
import matplotlib.pyplot as plt
import spatialdata_plot
from ..colors import get_palette

from ..tl.basic import sdata_rotate, add_to_points


def plot_mecr(
        adata: ad.AnnData,
        g1: str, 
        g2: str,
        groupby: str = None,
        layer: str = 'counts',
        color: 'str' = 'black',
        figsize: tuple = (5,5),
):
    c1 = adata[:,g1].layers[layer].toarray()
    c2 = adata[:,g2].layers[layer].toarray()

    mecr = ((c1 > 0) & (c2 > 0)).sum() / ((c1 > 0) | (c2 > 0)).sum()

    if groupby:
        df = adata.obs[groupby].copy()

    plt.figure(figsize=figsize)
    plt.scatter(
        x=c1,
        y=c2, 
        s=2,
        c=color,
    )
    plt.xlabel(g1)
    plt.ylabel(g2)
    plt.title(f'MECR score between {g1} - {g2} : {round(mecr, 3)}')
    plt.show()



def plot_shape_along_axis(
    sdata: sd.SpatialData,
    group_lst: tuple = [],  # the cell types to consider
    gene_lst: tuple = [],  # the genes to consider
    color_key: str = "scmusk",
    sdata_group_key: str = "scmusk",
    target_coordinates: str = "global",
    palette: tuple = [],
    scale_expr: bool = False,
    bin_size: int = 50,
    rotation_angle: int = 0,
    heatmap: bool = False,
    save: bool = False,
    figsize: tuple = (10, 6),
):
    """Analyse cell types occurence and gene expression along x axis of a sdata polygon shape after an evenual rotation

    Parameters
    ----------
    sdata
        SpatialData object obtained by tl.get_sdata_polygon()
    group_lst
        group list to consider (related to label_obs_key)
    gene_lst
        gene list to consider
    color_key
        label_key in sdata['table'].obs to consider
    sdata_group_key
        SpatialData element where to find the group label
    target_coordinates
        target_coordinates system of sdata object
    scale_expr
        wether or not to scale the gene expression plot
    bin_size
        size of bins for plotting (µm)
    rotation_angle
        horary rotation angle of the shape before computing along x axis
    save
        wether or not to save the figure
    """
    if group_lst is None:
        group_lst = sdata['table'].obs[color_key].unique().tolist()

    sdata_rotate(sdata, target_coordinates=target_coordinates, rotation_angle=rotation_angle)
    sdata2 = sdata.transform_to_coordinate_system(target_coordinates)
    
    dataset_id = sdata2['table'].obs.dataset_id.unique()[0]
    feature_key = sdata2['table'].uns["spatialdata_attrs"]["feature_key"]
    polygon_key = sdata2['table'].uns["spatialdata_attrs"]["region"][0]
    transcript_key = list(sdata.points.keys())[0]  # need to be in spatialdata_attrs

    # compute dataframes
    df_transcripts = sdata2[transcript_key].compute()
    df_celltypes = sdata2[sdata_group_key].compute()

    # parametrage
    x_min = df_transcripts.x.min()
    total_x = df_transcripts.x.max() - df_transcripts.x.min()
    step_number = int(total_x / bin_size)

    # init color palette
    #cats = sdata['table'].obs[color_key].cat.categories.tolist()
    #colors = list(sdata['table'].uns[color_key + "_colors"])
    #mypal = dict(zip(cats, colors))
    if palette is not None:
        mypal = palette
        mypal = {x: mypal[x] for x in group_lst}

    # compute values dataframes
    vals = pd.DataFrame({target_coordinates: [], "count": [], feature_key: []})
    for g in range(0, len(gene_lst)):
        df2 = df_transcripts[df_transcripts[feature_key] == gene_lst[g]]
        df2.shape[0] / step_number
        for i in range(0, step_number):
            new_row = {
                target_coordinates: (x_min + (i + 0.5) * bin_size),
                "count": df2[(df2.x > (x_min + i * bin_size)) & (df2.x < (x_min + (i + 1) * bin_size))].shape[0],
                feature_key: gene_lst[g],
            }
            vals = pd.concat([vals, pd.DataFrame([new_row])], ignore_index=True)

    valct = pd.DataFrame({target_coordinates: [], "count": [], "celltype": []})
    for ct in range(0, len(group_lst)):
        df2 = df_celltypes[df_celltypes["ct"] == group_lst[ct]]
        for i in range(0, step_number):
            new_row = {
                target_coordinates: (x_min + (i + 0.5) * bin_size),
                "count": df2[(df2.x > (x_min + i * bin_size)) & (df2.x < (x_min + (i + 1) * bin_size))].shape[0],
                "celltype": group_lst[ct],
            }
            valct = pd.concat([valct, pd.DataFrame([new_row])], ignore_index=True)

    # draw figure
    fig, (ax1, ax2, ax3) = plt.subplots(nrows=3, figsize=figsize, sharex=True)

    sdata.pl.render_shapes(
        elements=polygon_key, color=color_key, palette=list(mypal.values()), groups=group_lst,
        fill_alpha=1, outline_width=0.5, outline_color='#000000', outline_alpha=1,
    ).pl.show(ax=ax1)
    #ax1.legend(bbox_to_anchor=(1.0, 1.0))
    ax1.get_legend().remove()

    sns.lineplot(data=valct, x=target_coordinates, y="count", hue="celltype", linewidth=0.9, palette=mypal, ax=ax2)
    ax2.legend(bbox_to_anchor=(1.0, 1.0), fontsize='x-small')

    if scale_expr is True:
        means_stds = vals.groupby([feature_key])["count"].agg(["mean", "std", "max"]).reset_index()
        vals = vals.merge(means_stds, on=[feature_key])
        vals["norm_count"] = vals["count"] / vals["max"]

        if heatmap is True:
            #sns.set(font_scale=0.5)
            sns.heatmap(vals.pivot(index="gene", columns=target_coordinates, values="norm_count"), cmap="viridis", ax=ax3)
        else:
            sns.lineplot(
                data=vals,
                x=target_coordinates,
                y="norm_count",
                hue=feature_key,
                linewidth=0.9,
                palette=sns.color_palette("Paired"),
                ax=ax3,
            )
            ax3.legend(bbox_to_anchor=(1.0, 1.0), fontsize='x-small')

    else:
        if heatmap is True:
            sns.heatmap(vals.pivot(index="gene", columns=target_coordinates, values="count"), cmap="viridis", ax=ax3)
        else:
            sns.lineplot(
                data=vals,
                x=target_coordinates,
                y="count",
                hue=feature_key,
                linewidth=0.9,
                palette=sns.color_palette("Paired"),
                ax=ax3,
            )
            ax3.legend(bbox_to_anchor=(1.0, 1.0), fontsize='x-small')

    ax1.set_title(dataset_id)
    ax2.set_title("Number of cells per cell types (" + str(int(bin_size)) + " µm bins)")
    ax3.set_title("Gene expression (" + str(int(bin_size)) + " µm bins)")
    #plt.legend(fontsize='small', title_fontsize='6')
    plt.tight_layout()

    # save figure
    if save is True:
        print("saving " + dataset_id + ".pdf")
        plt.savefig(dataset_id + ".pdf", format="pdf", bbox_inches="tight")


def plot_sdata(
    sdata: sd.SpatialData,
    color_key: str = "celltype",
    feature_key: str = "gene",  # or feature_name for xenium
    point_size: int = 1,
    figsize: tuple = (12, 6),
    outline: bool = False,
    outline_width: float = 1.0,
    outline_color: str = "red",
    shape_keys: str = None,
    shape_palette: tuple = None,
    shape_groups: tuple = None,  # need shape_palette to be defined
    cmap: tuple = None,
    point_groups: tuple = None,  # 10 maximum
    grid: bool = False,
    save: bool = False,
    target_coordinates: str = "microns",
    save_format: str = "pdf",
):
    """Plot sdata object (i.e. embedding and polygons). This should always works if well synchronized sdata object

    Parameters
    ----------
    sdata
        SpatialData object.
    color_key
        color key from ['table'].obs
    """
    if shape_keys is None:
        shape_keys = sdata['table'].uns['spatialdata_attrs']['region']
        #shape_keys = list(sdata.shapes.keys())  # better would be to get the list of spatialdata_attrs 'cell_regions'
    if feature_key is None:
        feature_key = sdata.tables[list(sdata.tables.keys())[0]].uns["spatialdata_attrs"]["feature_key"]

    args_shapes = {"element": shape_keys, "method": "matplotlib", "color": color_key}
    args_points = {"size": point_size, "color": feature_key}

    # size=0.01, linewidth=None, marker=".", edgecolor = 'none', markeredgewidth=0.0

    fig, ax = plt.subplots(figsize=figsize)
    if shape_palette is not None:
        args_shapes["palette"] = list(shape_palette.values())
        args_shapes["groups"] = list(shape_palette.keys())
        if shape_groups is not None:
            mypal = {x: shape_palette[x] for x in shape_groups}
            args_shapes["palette"] = list(mypal.values())
            args_shapes["groups"] = list(mypal.keys())
    if outline is True:
        args_shapes["outline"] = True
        args_shapes["outline_width"] = outline_width
        args_shapes["outline_color"] = outline_color
    if cmap is not None:  # case on continuous value like gene expression or .obs metadata
        args_shapes["cmap"] = cmap

    args_shapes["coordinate_system"] = target_coordinates
    sdata.pl.render_shapes(**args_shapes).pl.show(ax=ax)

    if point_groups is not None:
        point_dict = get_palette("fluo")
        if len(point_groups) > 10:
            point_groups = point_groups[0:10]
        point_pal = list(point_dict.values())[0 : len(point_groups)]
        sdata.pl.render_points(**args_points, groups=point_groups, palette=point_pal).pl.show(ax=ax)

    if grid is True:
        ax.grid(which="both", linestyle="dashed")
        ax.minorticks_on()
        ax.tick_params(which="minor", bottom=False, left=False)

    legend_without_duplicate_labels(ax)
    plt.tight_layout()

    # save figure
    if save is True:
        if save_format == "pdf":
            print("saving plot_sdata.pdf")
            plt.savefig("plot_sdata.pdf", bbox_inches="tight")
        elif save_format == "png":
            print("saving plot_sdata.png")
            plt.savefig("plot_sdata.png", dpi=300, bbox_inches="tight")


def plot_multi_sdata(
    sdata: sd.SpatialData,
    color_key: str = "celltype",
    save: bool = False,
):
    """Plot sdata object (i.e. embedding and polygons). This should always works if well synchronized sdata object

    Parameters
    ----------
    sdata
        SpatialData object.
    color_key
        color key from ['table'].obs
    """
    sdata['table'].obs[color_key] = sdata['table'].obs[color_key].cat.remove_unused_categories()
    sdata['table'].uns.pop(color_key + "_colors", None)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(20, 6))

    sns.scatterplot(x="center_x", y="center_y", data=sdata['table'].obs, s=1, hue=color_key, ax=ax1)
    ax1.axis("equal")
    ax1.get_legend().remove()
    ax1.set_title("anndata.obs coordinates")
    ax1.invert_yaxis()

    sdata.pl.render_shapes(element=sdata['table'].uns["spatialdata_attrs"]["region"][0], color=color_key).pl.show(ax=ax2)
    ax2.get_legend().remove()
    ax2.set_title("spatialdata polygons")

    sc.pl.embedding(sdata['table'], "spatial", color=color_key, size=1, ax=ax3)
    #sq.pl.spatial_scatter(sdata['table'], basis='spatial', color=color_key, shape=None, size=1, ax=ax3)
    #ax2.get_legend().remove()
    #ax3.set_title("squidpy spatial")

    plt.tight_layout()

    # save figure
    if save is True:
        print("saving plot_multi_sdata.pdf")
        plt.savefig("plot_multi_sdata.pdf", format="pdf", bbox_inches="tight")


def plot_per_groups(adata, clust_key, size=60, is_spatial=False, frameon=False, legend_loc=None, **kwargs):
    """Plot UMAP splitted by clust_key

    Parameters
    ----------
    adata
        Anndata object.
    clust_key
        key to plot
    is_spatial
        UMAP plot if False,

    """
    tmp = adata.copy()

    for i, clust in enumerate(adata.obs[clust_key].cat.categories):
        tmp.obs[clust] = adata.obs[clust_key].isin([clust]).astype("category")
        tmp.uns[clust + "_colors"] = ["#d3d3d3", adata.uns[clust_key + "_colors"][i]]

    if is_spatial is False:
        sc.pl.umap(
            tmp,
            groups=tmp.obs[clust].cat.categories[1:].values,
            color=adata.obs[clust_key].cat.categories.tolist(),
            size=size,
            frameon=frameon,
            legend_loc=legend_loc,
            **kwargs,
        )
    else:
        # not working !....
        tmp.uns["spatial"] = tmp.obsm["spatial"]
        
        #sc.pl.embedding(sdata['table'], "spatial", color=key, size=1, ax=axs[1])
        
        #sq.pl.spatial_scatter(
        #    tmp,
        #    groups=tmp.obs[clust].cat.categories[1:].values,
        #    color=adata.obs[clust_key].cat.categories.tolist(),
        #    size=size,
        #    frameon=frameon,
        #    legend_loc=legend_loc,
        #    **kwargs,
        #)
  
  



def legend_without_duplicate_labels(figure):
    """Remove duplicated labels in figure legend

    Parameters
    ----------
    figure
        matplotlib figure.
    """
    # code from here
    # https://stackoverflow.com/questions/19385639/duplicate-items-in-legend-in-matplotlib

    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    figure.legend(by_label.values(), by_label.keys(), loc="center left", bbox_to_anchor=(1.05, 0.5), fontsize=6, ncol=1)
