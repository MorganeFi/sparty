import math
import anndata as ad
import dask.dataframe as dd
import decoupler as dc
import geopandas as gpd
import h5py
import numpy as np
import pandas as pd
import scanpy as sc
import spatialdata as sd
from matplotlib import pyplot as plt
from pydeseq2.dds import DeseqDataSet
from pydeseq2.ds import DeseqStats
from shapely import LineString, Point, get_coordinates, affinity, Polygon
from spatialdata import SpatialData
from spatialdata.models import PointsModel, ShapesModel
from spatialdata.transformations import Affine, Identity, Translation, set_transformation, get_transformation, Sequence
from statannotations.Annotator import Annotator
import itertools
from tqdm import tqdm

def add_shapes_from_hdf5(
    sdata: sd.SpatialData = None,
    path: str = None,
    target_coordinates: str = "microns",
    table_key: str = 'table',
):
    """Add shapes from cell boundaries hdf5 files to spatialdata object.

    Parameters
    ----------
    sdata
        SpatialData object.
    path
        path to vizgen results files containing a cell_boundaries folder.
    target_coordinates
        target coordinates system.

    """
    sdata[table_key].obs["geometry"] = np.array(sdata[table_key].obs.shape[0], dtype=object)
    z_indexes = ["0", "1", "2", "3", "4", "5", "6"]

    for fov in pd.unique(sdata[table_key].obs["fov"]):
        # try:
        with h5py.File(f"{path}/cell_boundaries/feature_data_{fov}.hdf5", "r") as f:
            print(fov)
            for cell_id in sdata[table_key].obs.index[sdata[table_key].obs["fov"] == fov]:
                # print(cell_id)
                for z in z_indexes:
                    node = f"featuredata/{cell_id}/zIndex_{z}/p_0/coordinates"

                    if node in f.keys():
                        temp = f[node][0]
                        polygon = Polygon(temp)
                        sdata[table_key].obs["geometry"][cell_id] = polygon

    geo_df = gpd.GeoDataFrame(sdata[table_key].obs.geometry)
    sdata[table_key].obs = sdata[table_key].obs.drop("geometry", axis=1)
    key = sdata[table_key].uns["spatialdata_attrs"]["region"]
    sdata.add_shapes(key, ShapesModel.parse(geo_df, transformations={target_coordinates: Identity()}))


def add_to_shapes(
    sdata: sd.SpatialData,
    shape_file: str,
    shape_key: str = "myshapes",
    scale_factor: float = 0.50825,  # if shapes comes from xenium explorer
    target_coordinates: str = "microns",
):
    """Add shape element to SpatialData.

    Parameters
    ----------
    sdata
        SpatialData object.
    shape_file
        coordinates.csv file from xenium explorer (region = "normal_1")
        # vi coordinates.csv -> remove 2 first # lines
        # dos2unix coordinates.csv
    shape_key
        key of element shape
    scale_factor
        scale factor conversion applied to x and y coordinates for real micron coordinates
    target_coordinates
        target_coordinates system

    """
    names = []
    polygons = []
    df = pd.read_csv(shape_file)
    for name, group in df.groupby("Selection"):
        if len(group) >= 3:
            poly = Polygon(zip(group.X, group.Y))
            polygons.append(poly)
            names.append(name)

    d = {"name": names, "geometry": polygons}
    gdf = gpd.GeoDataFrame(d)
    # gdf[["mytype", "myreplicate"]] = gdf["name"].str.split("_", expand=True)
    # gdf = gdf.rename(columns={"name": "myname"})

    # scale because it comes from the xenium explorer !!!
    gdf.geometry = gdf.geometry.scale(xfact=scale_factor, yfact=scale_factor, origin=(0, 0))

    # substract the initial image offset (x,y)
    image_object_key = list(sdata.images.keys())[0]
    matrix = sd.transformations.get_transformation(sdata[image_object_key], target_coordinates).to_affine_matrix(
        input_axes=["x", "y"], output_axes=["x", "y"]
    )
    x_translation = matrix[0][2]
    y_translation = matrix[1][2]
    gdf.geometry = gdf.geometry.apply(affinity.translate, xoff=x_translation, yoff=y_translation)

    # gdf[["mytype", "myreplicate"]] = gdf["name"].str.split("_", expand=True)
    # gdf = gdf.rename(columns={"name": "myname"})
    # gdf.regionType = gdf.regionType.astype("category")

    sdata.shapes[shape_key] = ShapesModel.parse(gdf, transformations={target_coordinates: Identity()})


def add_to_points(
    sdata: sd.SpatialData,
    shape_key: str="cell_boundaries",
    point_key: str = "celltype",
    label_key: str = "scmusk",
    x_key: str = "x",
    y_key: str = "y",
    target_coordinates: str = "global",
):
    """Add anatomical shapes to sdata.

    Parameters
    ----------
    sdata
        SpatialData object.
    shape_key
        shape_key in sdata from which get the centroid
    label_key
        label_key in sdata[table_key].obs to add as shape element
    x_key
        x coordinate in sdata[table_key].obs to add as shape element x coordinate
    y_key
        y coordinate in sdata[table_key].obs to add as shape element y coordinate
    target_coordinates
        target_coordinates system of sdata object
    
    Returns
    -------
        to be completed
    """
    # can't do that
    # sdata['PGW9-2-2A_region_0_polygons']['cell_type'] = sdata[table_key].obs.cell_type

    # could also be done using centroid on polygons but ['x','y'] columns is great for counting along x axis in scis.pl.plot_shape_along_axis()
    # gdf = sdata['PGW9-2-2A_region_0_polygons'].centroid
    
    gdf = sdata[shape_key].centroid
    df = pd.DataFrame(get_coordinates(gdf))
    df['ct'] = list(sdata['table'].obs[label_key])
    df = df.rename(columns={0: x_key, 1: y_key})
    ddf = dd.from_pandas(df, npartitions=1)
    sdata.points[point_key] = PointsModel.parse(
            ddf, coordinates={"x": x_key, "y": y_key}, transformations={target_coordinates: Identity()}
    )
    
    #df = pd.DataFrame(sdata[table_key].obs[[label_key, x_key, y_key]])
    #df = df.rename(columns={label_key: "ct"})
    #ddf = dd.from_pandas(df, npartitions=1)
    #sdata.points[point_key] = PointsModel.parse(
    #    ddf, coordinates={"x": x_key, "y": y_key}, transformations={target_coordinates: Identity()}
    #)


def get_sdata_polygon(
    sdata: sd.SpatialData,
    shape_key: str = 'myshapes',
    polygon_name_key: str = 'name',
    polygon_name: str = None,
    color_key: str = 'celltype',
    table_key: str = 'table',
    target_coordinates: str = 'microns',
    figsize: tuple = (8, 2),
) -> sd.SpatialData:
    """SpatialData polygon object using sd.polygon_query()

    Parameters
    ----------
    sdata
        SpatialData object.
    shape_key
        sdata shape element key where to locate the polygon object
    polygon_name_key
        polygon name key in the sdata shape element
    polygon_name
        polygon name
    color_key
        color key for UMAP plot, needed to sync sdata[table_key].uns[color_key + "_colors"]
    target_coordinates
        target_coordinates system of sdata object
    figsize
        figure size

    Returns
    -------
        sdata polygon object.
    """
    poly = sdata[shape_key][sdata[shape_key][polygon_name_key] == polygon_name].geometry.item()
    sdata_poly = sd.polygon_query(
        sdata,
        poly,
        target_coordinate_system=target_coordinates,
        filter_table=True,
        points=True,
        shapes=True,
        images=True,
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
    sdata.pl.render_images().pl.show(ax=ax1)
    sdata_poly.pl.render_shapes(elements=shape_key, outline=True, fill_alpha=0.25, outline_color="red").pl.show(ax=ax1)
    sc.pl.embedding(sdata_poly[table_key], "umap", color=color_key, ax=ax2)
    plt.tight_layout()

    return sdata_poly


## WILL BE MOVED AND UPDATED IN _pseudobulk.py
def pseudobulk_legacy(
    adata: ad.AnnData,
    replicate: str,
    condition: str, # obs. need to be unique per replicate
    groups_key: str,
    conds: list | None = None,
    pairwise: list | None = None,
    groups: list | None = None,
    paired: bool = False,
    layer: str = "counts",
    min_cells: int = 5,
    min_counts: int = 100,
    min_count_gene: int = 10, 
    min_total_count_gene: int = 15,
    design: str = None,
    digits: int = 3,
    shrink_LFC: bool = False,
    join_by: str = '..',
    key_added: str = "pseudobulk",
    # key_added: str = 'results',
    quiet: bool = True,
) -> pd.DataFrame:
    """Decoupler pydeseq2 pseudobulk handler.

    Parameters
    ----------
    adata
        AnnData object.
    replicate
        replicate key
    condition
        condition key
    conds
        list of the 2 conditions to compare. First is the test and second is the ref
    groups_key
        adata.obs key, i.e. cell types
    groups
        specify the cell types to work with
    key_added
        The key added to `adata.uns['sparty']` result is saved to.
    layer
        adata count values layer
    min_cells
        minimum cell number to keep replicate
    min_counts
        minimum total count to keep replicate
    design
        Model design, default will be '~condition' parameters
    sign_thr
        significant value threshold
    lFCs_thr
        log-foldchange value threshold
    save
        wether or not to save plots and tables
    save_prefix
        prefix for saved plot and tables
    figsize
        figure size

    Returns
    -------
    Return a global pd.DataFrame containing the pseudobulk analysis for plotting.
    """
    # https://decoupler-py.readthedocs.io/en/latest/notebooks/pseudobulk.html
    adata.uns.setdefault("sparty", {})
    adata.uns["sparty"][key_added] = {}    
    
    if groups is None:
        groups = adata.obs[groups_key].cat.categories.tolist()

    if (conds is None) & (pairwise is None):
        conds = list(adata.obs[condition].cat.categories)
        pairwise = list(itertools.combinations(conds, 2))
    elif (conds != None) & (pairwise is None):
        pairwise = list(itertools.combinations(conds, 2))
    elif (conds is None) & (pairwise != None):
        conds = list(set(itertools.chain(*pairwise)))

    adata.uns['sparty'][key_added]['params'] = {
        'replicate': replicate,
        'groups_col': [groups_key, condition],
    }
    adconds = adata[(adata.obs[condition].isin(conds)) & (adata.obs[groups_key].isin(groups))].copy()
    
    print("Build pseudobulk...")
    pdata = dc.pp.pseudobulk(
        adata=adconds,
        sample_col=replicate,  
        groups_col=[groups_key, condition],  # groups_col=groups_key,  
        layer=layer,
        mode="sum",
    )
    dc.pp.filter_samples(
        pdata, 
        min_cells=min_cells,
        min_counts=min_counts,
    )
    pdata.obs_names = pdata.obs[
        [replicate, groups_key, condition]
        ].astype(str).agg(join_by.join, axis=1).values
    
    pdata.obs[f'{groups_key}_{condition}'] = pdata.obs[
        [groups_key, condition]
        ].astype(str).agg(join_by.join, axis=1).values

    adata.uns["sparty"][key_added]["matrix"] = pd.DataFrame(pdata.X.T, index=pdata.var_names, columns=pdata.obs_names) 
    # dc.plot_psbulk_samples(pdata, groupby=[replicate, groups_key], figsize=figsize)
  
    if not design:
        if paired:
            design = f"~{replicate} + {condition}"
        else:
            design = f"~{condition}"

    df_total = pd.DataFrame()
    
    for test, ref in pairwise:
        print(f'Start pseudobulk by comparing {test} versus {ref} in the condition {condition}, with the design {design}.')
        for ct in tqdm(groups, total=len(groups), desc=groups_key):
            sub = pdata[
                (pdata.obs[groups_key] == ct) & 
                (pdata.obs[condition].isin([ref, test]))
            ].copy()
            sub.obs[condition] = sub.obs[condition].cat.remove_unused_categories()
            # sub.obs[condition] = (
            #     sub.obs[condition]
            #     .astype("category")
            #     .cat.remove_unused_categories()
            # )            
            if paired:   
                nb_paired = (
                    sub.obs
                    .groupby(replicate)[condition]
                    .nunique()
                )
                paired_donors = nb_paired[nb_paired == 2].index
                sub = sub[sub.obs[replicate].isin(paired_donors)].copy()

            conds = sub.obs[condition].unique()
            rep_counts = sub.obs.groupby(condition)[replicate].nunique()

            # if sub.n_obs > 4 & (len(sub.obs[condition].unique()) > 1): 
            if (len(conds) == 2) and (rep_counts.min() >= 2):
                dc.pp.filter_by_expr(
                    sub, 
                    group=condition, 
                    min_count=min_count_gene, 
                    min_total_count=min_total_count_gene
                )
                
                # if (sub.n_vars > 0) & (len(sub.obs[condition].unique()) > 1):
                if sub.n_vars > 0 and sub.obs[replicate].nunique() >= 3: # at least 3 replicate and 1 gene
                    dds = DeseqDataSet(
                        adata=sub,
                        design=design,
                        refit_cooks=True,
                        quiet=quiet,
                    )
                    # if len(sub.obs[replicate].unique()) > 2:
                    dds.deseq2()
                    stat_res = DeseqStats(
                        dds, 
                        contrast=[condition, test, ref], 
                        quiet=quiet)
                    stat_res.summary()
                    # print(stat_res.contrast_vector.index[1])
                    if shrink_LFC:
                        stat_res.lfc_shrink(stat_res.contrast_vector.index[1])
                        # stat_res.lfc_shrink(coeff=condition+"[T."+conds[1]+"]")
                    results_df = stat_res.results_df

                    # results_df["pvals"] = -np.log10(results_df["padj"])
                    nb_cells_1 = int(sub.obs.loc[sub.obs[condition] == test, 'psbulk_cells'].sum())
                    nb_cells_2 = int(sub.obs.loc[sub.obs[condition] == ref, 'psbulk_cells'].sum())

                    results_df["cell_type"] = ct
                    results_df["condition"] = test + join_by + ref
                    results_df["cond_1"] = test
                    results_df["cond_2"] = ref
                    results_df['nbCellsTotal_1'] = nb_cells_1   
                    results_df['nbCellsTotal_2'] = nb_cells_2 
                    results_df['sum_1'] = sub[sub.obs[condition] == test].X.sum(axis=0)
                    results_df['sum_2'] = sub[sub.obs[condition] == ref].X.sum(axis=0)
                
                    mask_1 = (adconds.obs[groups_key] == ct) & (adconds.obs[condition] == test) & (adconds.obs[replicate].isin(sub.obs[replicate].unique()))
                    mask_2 = (adconds.obs[groups_key] == ct) & (adconds.obs[condition] == ref) & (adconds.obs[replicate].isin(sub.obs[replicate].unique()))

                    results_df['pct_1'] = np.round((adconds[mask_1, results_df.index].layers[layer] > 0).sum(axis=0) / nb_cells_1, decimals=digits).T
                    results_df['pct_2'] = np.round((adconds[mask_2, results_df.index].layers[layer] > 0).sum(axis=0) / nb_cells_2, decimals=digits).T

                    df_total = pd.concat([df_total, results_df.reset_index(names="gene")])
          
    adata.uns["sparty"][key_added]["result"] = df_total.reset_index(drop=True)
    # return 
    return adata.uns["sparty"][key_added]["result"]


def sdata_rotate(
    sdata: sd.SpatialData,
    rotation_angle: int = 0, # float = 0.0,
    obs_x: str = "center_x",
    obs_y: str = "center_y",
    obsm_key: str = "spatial",
    table_key: str = 'table',
    target_coordinates: str = "microns",
) -> None:
    """
    Apply a rotation to:
      - all SpatialData elements (images, points, shapes)
      - sdata[table_key].obs[[obs_x, obs_y]]
      - sdata[table_key].obsm[obsm_key]

    Rotation is performed around the origin (0,0).

    Parameters
    ----------
    sdata
        SpatialData object.
    rotation_angle
        Rotation angle in degrees (counter-clockwise).
    obs_x, obs_y
        Column names in sdata[table_key].obs storing coordinates.
    obsm_key
        Key in sdata[table_key].obsm storing spatial coordinates.
    table_key
        Key in sdata.tables storing anndata object.
    target_coordinates
        Coordinate system in which the transformation is applied.
    """
    if rotation_angle == 0:
        return

    if obs_x not in sdata[table_key].obs or obs_y not in sdata[table_key].obs:
        raise KeyError(f"{obs_x} and/or {obs_y} not found in sdata[table_key].obs")

    if obsm_key not in sdata[table_key].obsm:
        raise KeyError(f"{obsm_key} not found in sdata[table_key].obsm")

    theta = np.deg2rad(rotation_angle)

    rotation = Affine(
        [
            [math.cos(theta), -math.sin(theta), 0],
            [math.sin(theta), math.cos(theta), 0],
            [0, 0, 1],
        ],
        input_axes=("x", "y"),
        output_axes=("x", "y"),
    )

    # center = np.array([sdata[table_key].obs[obs_x].mean(),sdata[table_key].obs[obs_y].mean(),])
    # T_neg = Translation(-center, axes=("x", "y"))
    # T_pos = Translation(center, axes=("x", "y"))
    # sequence = Sequence([current, T_neg, rotation, T_pos])

    # for element in sdata._gen_elements_values():
    #    set_transformation(element, rotation, set_all=True)

    elements = list(sdata.images.keys()) + list(sdata.points.keys()) + list(sdata.shapes.keys())

    for i in range(0, len(elements)):
        current = get_transformation(sdata[elements[i]])
        sequence = Sequence([current, rotation])
        set_transformation(sdata[elements[i]], sequence, to_coordinate_system=target_coordinates)

    # synchronization for obs and squidpy coordinates
    coords = np.vstack((
        sdata[table_key].obs[obs_x], 
        sdata[table_key].obs[obs_y]))

    rotation_matrix = np.array([
        [np.cos(theta), -np.sin(theta)], 
        [np.sin(theta), np.cos(theta)]])

    out = rotation_matrix @ coords 

    # Translation vector is the mean of all xs and ys.
    # center = coords.mean(axis=1, keepdims=True)
    # out = rotation_matrix @ (coords - center) + center 

    sdata[table_key].obs[obs_x] = out[0]
    sdata[table_key].obs[obs_y] = out[1]
    spatial = sdata[table_key].obs[[obs_x, obs_y]].to_numpy()
    sdata[table_key].obsm[obsm_key] = spatial


def sdata_querybox(
    sdata: sd.SpatialData,
    xmin: int = 0,
    xmax: int = 0,
    ymin: int = 0,
    ymax: int = 0,
    set_origin: bool = True,
    x_origin: int = 0,
    y_origin: int = 0,
    obs_x: str = "center_x",
    obs_y: str = "center_y",
    table_key: str = "table",
    target_coordinates: str = "microns",
) -> sd.SpatialData:
    """Subset an sdata object to the coordinates box received, then set origin to (x_origin,y_origin)

    Parameters
    ----------
    sdata
        SpatialData object.
    xmin
        xmin
    xmax
        xmax
    ymin
        ymin
    ymax
        ymax
    set_origin
        wether or not translate coordinate to origin (x_origin,y_origin)
    x_origin
        define new x origin
    y_origin
        define new y origin
    obs_x
        x coordinate in sdata[table_key].obs
    obs_y
        y coordinate in sdata[table_key].obs
    target_coordinates
        target_coordinates

    Returns
    -------
    SpatialData object
    """
    # convert to real coordinates
    sdata2 = sdata.transform_to_coordinate_system(target_coordinates)

    sdata_crop = sdata2.query.bounding_box(
        axes=["x", "y"],
        min_coordinate=[xmin, ymin],
        max_coordinate=[xmax, ymax],
        target_coordinate_system=target_coordinates,
        filter_table=True,
    )

    if set_origin is True:
        # sdata_crop[table_key].obs[obs_x] = sdata_crop[sdata_crop[table_key].uns["spatialdata_attrs"]["region"][0]].centroid.x
        # sdata_crop[table_key].obs[obs_y] = sdata_crop[sdata_crop[table_key].uns["spatialdata_attrs"]["region"][0]].centroid.y
        sdata_crop[table_key].obs[obs_x] = sdata_crop[sdata_crop[table_key].uns["spatialdata_attrs"]["region"]].centroid.x
        sdata_crop[table_key].obs[obs_y] = sdata_crop[sdata_crop[table_key].uns["spatialdata_attrs"]["region"]].centroid.y
        sdata_crop[table_key].obsm["spatial"] = sdata_crop[table_key].obs[[obs_x, obs_y]].to_numpy()

        translation = Translation(
            [-sdata_crop[table_key].obs[obs_x].min() + x_origin, -sdata_crop[table_key].obs[obs_y].min() + y_origin],
            axes=("x", "y"),
        )
        elements = list(sdata_crop.images.keys()) + list(sdata_crop.points.keys()) + list(sdata_crop.shapes.keys())
        for i in range(0, len(elements)):
            set_transformation(sdata_crop[elements[i]], translation, to_coordinate_system=target_coordinates)

        # convert to final coordinates
        sdata_out = sdata_crop.transform_to_coordinate_system(target_coordinates)

        # sdata_out[table_key].obs[obs_x] = sdata_out[sdata_out[table_key].uns["spatialdata_attrs"]["region"][0]].centroid.x
        # sdata_out[table_key].obs[obs_y] = sdata_out[sdata_out[table_key].uns["spatialdata_attrs"]["region"][0]].centroid.y
        sdata_out[table_key].obs[obs_x] = sdata_out[sdata_out[table_key].uns["spatialdata_attrs"]["region"]].centroid.x
        sdata_out[table_key].obs[obs_y] = sdata_out[sdata_out[table_key].uns["spatialdata_attrs"]["region"]].centroid.y
        sdata_out[table_key].obsm["spatial"] = sdata_out[table_key].obs[[obs_x, obs_y]].to_numpy()

        return sdata_out

    else:
        return sdata_crop




# def prep_pseudobulk(
#     sdata: sd.SpatialData,
#     shape_key: str = "myshapes",
#     myname_key: str = "pseudoname",
#     mytype_key: str = "pseudotype",
#     target_coordinates: str = "microns",
# ) -> sd.SpatialData:
#     """Prepare sdata['table'].obs for tl.run_pseudobulk()

#     Parameters
#     ----------
#     sdata
#         SpatialData object.
#     shape_key
#         sdata shape element key where to find the polygon defining the zones with "name" = "type_replicate"
#     myname_key
#         key of group
#     mytype_key
#         key of type
#     myreplicate_key
#         key of replicate
#     target_coordinates
#         target_coordinates system
#     Returns
#     -------
#     sdata polygon object.
#     """
#     sdata[shape_key][["type", "replicate"]] = sdata[shape_key]["name"].str.split("_", expand=True)

#     sdata["table"].obs[myname_key] = "#NA"
#     sdata["table"].obs[mytype_key] = "#NA"
#     # sdata["table"].obs[myreplicate_key] = "#NA"

#     region_key = sdata["table"].uns["spatialdata_attrs"]["region"]
#     my_shapes = {region_key: sdata[region_key], shape_key: sdata[shape_key]}
#     my_tables = {"table": sdata["table"]}
#     sdata2 = SpatialData(shapes=my_shapes, tables=my_tables)

#     for i in range(0, len(sdata2[shape_key])):
#         print(sdata2[shape_key].name[i])

#         poly = sdata2[shape_key].geometry[i]
#         myname = sdata2[shape_key]["name"][i]
#         mytype = sdata2[shape_key]["type"][i]
#         # myreplicate = sdata[shape_key]["replicate"][i]

#         sdata3 = sd.polygon_query(
#             sdata2,
#             poly,
#             target_coordinate_system=target_coordinates,
#             filter_table=True,
#         )
#         sdata2["table"].obs.loc[sdata3["table"].obs.index.to_list(), myname_key] = myname
#         sdata2["table"].obs.loc[sdata3["table"].obs.index.to_list(), mytype_key] = mytype
#         # sdata["table"].obs.loc[sdata2["table"].obs.index.to_list(), myreplicate_key] = myreplicate

#     return sdata2
