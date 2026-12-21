import spatialdata as sd
import pandas as pd
import geopandas as gpd
from spatialdata.models import ShapesModel
import shapely
import scipy.sparse as sp

# from shapely import Polygon, count_coordinates, get_coordinates
from spatialdata.transformations import Identity, get_transformation
# import shapely
import numpy as np
import anndata as ad
from pathlib import Path

from ..tl.alpha_shape import alpha_shape_optimal
from .._constants import GENE_EXCLUDE_PATTERN, Compartment #, XeniumKeys, MerscopeKeys, 
from ..pp.transcripts import subset_transcripts
from ..io._shapes import shapes_from_xe

# from spatialdata.models import PointsModel
# from shapely import affinity
# from scipy.sparse import csr_matrix


_POINT_PREDICATES = {
    "intersects": shapely.intersects_xy,  # inclut les points sur le bord (comme sjoin "intersects")
    "within": shapely.contains_xy,        # point strictement dans le polygone
}


def _to_shapes_gdf(
    shapes:  gpd.GeoDataFrame | dict[str, shapely.Polygon] | str | Path, 
    pixel_size: float | None, 
    verbose: bool
) -> gpd.GeoDataFrame:
    """Normalize the accepted inputs into a GeoDataFrame (name, geometry, ...)."""
    if isinstance(shapes, (str, Path)):
        return shapes_from_xe(shapes, pixel_size=pixel_size, verbose=verbose)
 
    if isinstance(shapes, dict):
        return gpd.GeoDataFrame(
            {"name": list(shapes.keys()), "geometry": list(shapes.values())},
            geometry="geometry",
        )
 
    if isinstance(shapes, gpd.GeoDataFrame):
        gdf = shapes.copy()
        if "name" not in gdf.columns:
            gdf["name"] = gdf.index.astype(str)
        return gdf.reset_index(drop=True)
 
    raise TypeError(
        f"shapes must be a GeoDataFrame, a dict of polygons or a CSV path, got {type(shapes).__name__}."
    )

# def _translation(sdata: sd.SpatialData, key: str, target_coordinates: str) -> tuple[float, float]:
#     """(x, y) translation of ``key`` toward ``target_coordinates``."""
#     matrix = sd.transformations.get_transformation(
#         sdata[key], target_coordinates
#     ).to_affine_matrix(input_axes=["x", "y"], output_axes=["x", "y"])
#     return float(matrix[0][2]), float(matrix[1][2])
 
 
# def _transform_geometries(
#     gdf: gpd.GeoDataFrame, scale_factor: float, offset: tuple[float, float]
# ) -> gpd.GeoDataFrame:
#     """Scale then translate every geometry column."""
#     for col in _geometry_columns(gdf):
#         geoms = gpd.GeoSeries(gdf[col].values, index=gdf.index)
#         if scale_factor != 1.0:
#             geoms = geoms.scale(xfact=scale_factor, yfact=scale_factor, origin=(0, 0))
#         if offset != (0.0, 0.0):
#             geoms = geoms.translate(xoff=offset[0], yoff=offset[1])
#         gdf[col] = geoms.values
#     return gdf.set_geometry("geometry")
 
def add_to_shapes(
    sdata: sd.SpatialData,
    shapes: gpd.GeoDataFrame | dict[str, shapely.Polygon] | str | Path,
    shape_key: str = "myshapes",
    scale_factor: float = 1.0, # 0.50825,  # if shapes comes from xenium explorer
    # translate_from: str | None = None,
    transfo_object_key: str | None = None,
    target_coordinates: str = "global", # or "microns" if merscope
    pixel_size: float | None = 0.2125,
    overwrite: bool = False,
    verbose: bool = False,
) -> None:
    """Add polygons as a shape element of a SpatialData object.
 
    Geometries are scaled by ``scale_factor`` (origin ``(0, 0)``), then translated
    by the offset of ``translate_from`` if given. Every geometry column (e.g. a
    ``centerline`` column) receives the same transformation.
 
    Parameters
    ----------
    sdata
        SpatialData object.
    shapes
        - GeoDataFrame, one row per polygon, with ``geometry`` and ``name``
          (index used if ``name`` is missing); extra columns are kept.
        - ``{name: polygon}`` dict.
        - Path to a Xenium Explorer CSV, read with :func:`shapes_from_xe`.
    shape_key
        Key of the new shape element.
    scale_factor
        Scaling applied to x and y coordinates.
    translate_from
        Element whose translation to ``target_coordinates`` is added to the
        geometries (legacy Xenium Explorer offset correction).
    transfo_object_key
        Element whose transformation to ``target_coordinates`` is copied to the
        new shapes. Otherwise ``Identity``.
    target_coordinates
        Target coordinate system.
    pixel_size
        Passed to :func:`shapes_from_xe` when ``shapes`` is a CSV path.
    overwrite
        Replace ``shape_key`` if it already exists.
    verbose
        Print progress.
    """
    if shape_key in sdata.shapes and not overwrite:
        if verbose:
            print(f"Shape '{shape_key}' already present, skipped.")
        return
 
    gdf = _to_shapes_gdf(shapes, pixel_size=pixel_size, verbose=verbose)
    # offset = _translation(sdata, translate_from, target_coordinates) if translate_from else (0.0, 0.0)
    # gdf = _transform_geometries(gdf, scale_factor, offset)
    gdf.geometry = gdf.geometry.scale(
        xfact=scale_factor, yfact=scale_factor, origin=(0, 0)
    )
    
    sdata.shapes[shape_key] = ShapesModel.parse(
        gdf, transformations={target_coordinates: Identity()}
    )
 
    if transfo_object_key:
        transfo = sd.transformations.get_transformation(
            sdata[transfo_object_key], 
            target_coordinates
        )
        sd.transformations.set_transformation(
            sdata.shapes[shape_key], 
            transfo, 
            to_coordinate_system=target_coordinates
        )
 
    if verbose:
        print(f"New shape added: '{shape_key}' ({len(gdf)} polygons)")


def shape_to_anndata(
    sdata,
    shape_key: str,
    transcript_key: str = "transcripts",
    feature_key: str = "feature_name",
    keep_cols: bool | list = True,
    qv: int = 20,
    technology: str = "Xenium",
    transform: bool = False,
    compartment: Compartment = "all",
    # only_in_cell=False,
    scale: bool = False,
    predicate: str = "intersects",
    gene_exclude_pattern: str = GENE_EXCLUDE_PATTERN,
) -> ad.AnnData:
    if predicate not in _POINT_PREDICATES:
        raise ValueError(f"predicate must be one of {list(_POINT_PREDICATES)}")
    test = _POINT_PREDICATES[predicate]

    shapes = sdata[shape_key]
    geoms = shapes.geometry.to_numpy()

    df = subset_transcripts(
        sdata=sdata,
        qv=qv,
        transcript_key=transcript_key,
        technology=technology,
        # only_in_cell=only_in_cell,
        compartment=compartment,
        gene_exclude_pattern=gene_exclude_pattern,
        transform=transform,
        scale=scale,
        # copy=True,
        return_gpd=False,
        bounds=tuple(shapes.total_bounds),
        columns=["x", "y", feature_key],
    )

    x = df["x"].to_numpy()
    y = df["y"].to_numpy()
    gene_names = df[feature_key].cat.categories
    gene_codes = df[feature_key].cat.codes.to_numpy()
    n_shapes, n_genes = len(geoms), len(gene_names)

    rows, cols, vals = [], [], []
    for i, geom in enumerate(geoms):
        if geom is None or geom.is_empty:
            continue
        gx0, gy0, gx1, gy1 = geom.bounds
        idx = np.flatnonzero((x >= gx0) & (x <= gx1) & (y >= gy0) & (y <= gy1))
        if idx.size == 0:
            continue
        shapely.prepare(geom)
        idx = idx[test(geom, x[idx], y[idx])]
        counts = np.bincount(gene_codes[idx], minlength=n_genes)
        nz = np.flatnonzero(counts)
        rows.append(np.full(nz.size, i))
        cols.append(nz)
        vals.append(counts[nz])

    if rows:
        X = sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(n_shapes, n_genes),
            dtype=np.int32,
        )
    else:
        X = sp.csr_matrix((n_shapes, n_genes), dtype=np.int32)

    obs_index = shapes.index.astype(str)
    centroids = shapes.centroid
    obs = pd.DataFrame(
        {
            "cell_id": obs_index,
            "region": shape_key,
            "n_counts": np.asarray(X.sum(axis=1)).ravel(),
            "n_genes": X.getnnz(axis=1),
            "area": shapes.area.to_numpy(),
            "center_x": centroids.x.to_numpy(),
            "center_y": centroids.y.to_numpy(),
        },
        index=obs_index,
    )
    if keep_cols:
        df = shapes.select_dtypes(exclude="geometry")
        df.index = df.index.astype(str)
        obs = obs.merge(df, left_index=True, right_index=True)

    return ad.AnnData(
        X=X, 
        obs=obs, 
        var=pd.DataFrame(index=gene_names.astype(str))
    )

# def add_to_shapes(
#     sdata: sd.SpatialData,
#     poly: list, 
#     name: list,
#     centerline: list = None,
#     shape_key: str = "myshapes",
#     scale_factor: float = 0.50825,  # if shapes comes from xenium explorer
#     target_coordinates: str = "microns",
#     transfo_object_key: str | None = None, # : str = 'images',
#     # **kwargs,
# ):
#     """Add shape element to SpatialData.

#     Parameters
#     ----------
#     sdata
#         SpatialData object.
#     shape_key
#         key of element shape
#     scale_factor
#         scale factor conversion applied to x and y coordinates for real micron coordinates
#     target_coordinates
#         target_coordinates system

#     Returns
#     -------
#         to be completed
#     """
#     if shape_key in sdata.shapes:
#         print(f'Shape "{shape_key}" is already present in the object.')
#         return

#     d = {"geometry": poly, "name": name}

#     if centerline is not None:
#         d["centerline"] = centerline

#     gdf = gpd.GeoDataFrame(d)
    
#     # scale because it comes from the xenium explorer !!!
#     gdf.geometry = gdf.geometry.scale(
#         xfact=scale_factor, yfact=scale_factor, origin=(0, 0)
#     )

#     # substract the initial image offset (x,y)
#     # matrix = sd.transformations.get_transformation(
#     #     sdata[transfo_object_key], target_coordinates
#     # ).to_affine_matrix(input_axes=["x", "y"], output_axes=["x", "y"])
#     # x_translation = matrix[0][2]
#     # y_translation = matrix[1][2]
#     # gdf.geometry = gdf.geometry.apply(
#     #     affinity.translate, xoff=x_translation, yoff=y_translation
#     # )

#     if centerline is not None:
#         gdf['centerline'] = gpd.GeoSeries(gdf['centerline'])
#         gdf.centerline = gdf.centerline.scale(
#             xfact=scale_factor, yfact=scale_factor, origin=(0, 0))
#         # gdf.centerline = gdf.centerline.apply(
#             # affinity.translate, xoff=x_translation, yoff=y_translation)

#     sdata.shapes[shape_key] = ShapesModel.parse(
#         gdf, transformations = {target_coordinates: Identity()}
#     )

#     if transfo_object_key:
#         transfo = sd.transformations.get_transformation(
#             sdata[transfo_object_key], target_coordinates
#         )
#         sd.transformations.set_transformation(
#             sdata.shapes[shape_key], 
#             transfo, 
#             to_coordinate_system=target_coordinates
#         )
#     # print(sd.transformations.get_transformation(
#     #     sdata[shape_key], target_coordinates
#     # ))

#     print(f"New shape added : '{shape_key}'")
#     return


# def add_to_shapes(
#     sdata: sd.SpatialData,
#     shape_file: str,
#     shape_key: str = "myshapes",
#     scale_factor: float = 0.50825,  # if shapes comes from xenium explorer
#     target_coordinates: str = "microns",
# ):
#     """Add shape element to SpatialData.

#     Parameters
#     ----------
#     sdata
#         SpatialData object.
#     shape_file
#         coordinates.csv file from xenium explorer (region = "normal_1")
#         # vi coordinates.csv -> remove 2 first # lines
#         # dos2unix coordinates.csv
#     shape_key
#         key of element shape
#     scale_factor
#         scale factor conversion applied to x and y coordinates for real micron coordinates
#     target_coordinates
#         target_coordinates system

#     """
#     names = []
#     polygons = []
#     df = pd.read_csv(shape_file)
#     for name, group in df.groupby("Selection"):
#         if len(group) >= 3:
#             poly = Polygon(zip(group.X, group.Y))
#             polygons.append(poly)
#             names.append(name)

#     d = {"name": names, "geometry": polygons}
#     gdf = gpd.GeoDataFrame(d)
#     # gdf[["mytype", "myreplicate"]] = gdf["name"].str.split("_", expand=True)
#     # gdf = gdf.rename(columns={"name": "myname"})

#     # scale because it comes from the xenium explorer !!!
#     gdf.geometry = gdf.geometry.scale(xfact=scale_factor, yfact=scale_factor, origin=(0, 0))

#     # substract the initial image offset (x,y)
#     image_object_key = list(sdata.images.keys())[0]
#     matrix = sd.transformations.get_transformation(sdata[image_object_key], target_coordinates).to_affine_matrix(
#         input_axes=["x", "y"], output_axes=["x", "y"]
#     )
#     x_translation = matrix[0][2]
#     y_translation = matrix[1][2]
#     gdf.geometry = gdf.geometry.apply(affinity.translate, xoff=x_translation, yoff=y_translation)

#     # gdf[["mytype", "myreplicate"]] = gdf["name"].str.split("_", expand=True)
#     # gdf = gdf.rename(columns={"name": "myname"})
#     # gdf.regionType = gdf.regionType.astype("category")

#     sdata.shapes[shape_key] = ShapesModel.parse(gdf, transformations={target_coordinates: Identity()})



def _count_in_shape(
    sdata: sd.SpatialData,
    shape_key: str,
    transcript_key: str = 'transcripts',
    feature_key: str = 'feature_name',
    qv: int = 20,
    how: str = "inner",
    predicate: str = "intersects",
    coordinates: list = ['x', 'y'],
    gene_exclude_pattern: str = GENE_EXCLUDE_PATTERN,
):
    df_transcripts = sdata[transcript_key].copy()
    df_transcripts = df_transcripts[(df_transcripts['qv'] >= qv) & (df_transcripts.is_gene)]
    df_transcripts = df_transcripts[~(df_transcripts[feature_key].str.contains(gene_exclude_pattern, regex=True))].compute()
    df_transcripts[feature_key] = df_transcripts[feature_key].cat.remove_unused_categories()

    df_transcripts = gpd.GeoDataFrame(
        df_transcripts, 
        geometry=gpd.points_from_xy(df_transcripts[coordinates[0]], 
                                    df_transcripts[coordinates[1]]))
    
    df_merge = gpd.sjoin(df_transcripts, sdata[shape_key], predicate=predicate, how=how)
    count = df_merge.groupby(feature_key).size().sort_index()
    print("nb_genes : ", len(count), np.any(count == 0))
    return count.to_numpy()


def shape_to_anndata_OLD(
    sdata: sd.SpatialData,
    shape_key: str,
    transcript_key: str = 'transcripts',
    feature_key: str = 'feature_name',
    qv: int = 20,
    compartment: Compartment = "cell",
    how: str = "inner",
    predicate: str = "intersects",
    # coordinates: list = ['x', 'y'],
    gene_exclude_pattern: str = GENE_EXCLUDE_PATTERN,
):  
    df_transcripts = subset_transcripts(
        sdata = sdata,
        qv = qv,
        transcript_key = transcript_key,
        technology = "Xenium", # 'Xenium' or 'Merscope'
        # only_in_cell = False,
        compartment=compartment,
        gene_exclude_pattern = gene_exclude_pattern,
        transform = True,
        scale = False,
        # copy = True,
        return_gpd = True,
    )

    df_merge = gpd.sjoin(df_transcripts, sdata[shape_key], predicate=predicate, how=how)

    counts = (
        df_merge.groupby(['index_right', feature_key])
        .size()
        .unstack(feature_key, fill_value=0)
    )

    shape_index = sdata[shape_key].index
    gene_names = df_transcripts[feature_key].cat.categories

    counts = counts.reindex(index=shape_index, columns=gene_names, fill_value=0)

    return ad.AnnData(
        X=counts.to_numpy(),
        obs=pd.DataFrame(index=shape_index.astype(str)),
        var=pd.DataFrame(index=gene_names.astype(str)),
    )


def shape_to_pseudobulk(
    sdata: sd.SpatialData,
    obs_val: int | str,
    obs_key: str,
    # library_key: str,
    table_key: str = 'table',
    cell_id: str = 'cell_id',
    samples: list | None = None,
    metadata: list | None = None,
    scale_factor: float = 1.0,
    convex_hull: bool = False,
    only_shape: bool = True,
    percentile: float = 99.0,
    region: str = 'region',
    option = 1,
    connectivity_key: str ='spatial_connectivities', 
    distances_key: str ='spatial_distances',
    neighs_key: str ='spatial_neighbors',    
    save: bool = True,
) -> ad.AnnData:
    """
    Create anndata by shape.

    Parameters
    ----------
        to be completed

    Returns
    -------
        to be completed
    """
    if not samples:
        samples = list(sdata.tables.keys())
    print(len(samples))
    shape_pseudo_counts = {}
    samples_meta_dict= {}

    for _, table_key in enumerate(samples):
        print(table_key)

        id_sample = table_key.split('-')[1]
        transcript_key = f"transcripts-{id_sample}"
        shape_key = f"shape-{id_sample}" 
        shape_cells_key = sdata[table_key].uns['spatialdata_attrs']['region']

        if type(shape_cells_key) == list:
            shape_cells_key = shape_cells_key[0]

        if type(obs_val) != list:
            obs_val = [obs_val]

        if metadata:
            metadata_dict = {col: sdata[table_key].obs[col].unique()[0] for col in metadata}
            samples_meta_dict[id_sample] = metadata_dict

        shape = alpha_shape_optimal(
                sdata=sdata,
                group_by = obs_key,
                groups = obs_val,
                table_key = table_key,
                cell_id = cell_id,
                convex_hull = convex_hull,
                only_shape = only_shape,
                percentile = percentile,
                region = region,
                connectivity_key = connectivity_key, 
                distances_key = distances_key,
                neighs_key = neighs_key,
                option = option, 
            )
        
        print('add shape')
        add_to_shapes(
            sdata = sdata,
            poly = [shape],
            name = [shape_key],
            target_coordinates ="global",
            transfo_object_key= transcript_key,
            shape_key= shape_key,
            scale_factor = scale_factor,
        )
        print('count')
        shape_pseudo_counts[id_sample] = _count_in_shape(
            sdata= sdata,
            shape_key = shape_key ,
            transcript_key = transcript_key,
        )
    pseudo_counts = pd.DataFrame(shape_pseudo_counts)
    pseudo_counts.index = sdata[table_key].var_names

    if metadata:
        pdata_shapes = ad.AnnData(
            X = pseudo_counts.T, 
            obs = pd.DataFrame(samples_meta_dict).T
        )
    else:
        pdata_shapes = ad.AnnData(
            X = pseudo_counts.T
        )

    if save:
        if type(obs_val) == list:
            file = f'shape_pseudocount_{obs_key}_{"_".join(map(str, obs_val))}_per_samples'
        else:
            file = f'shape_pseudocount_{obs_key}_{obs_val}_per_samples'
        pdata_shapes.write(file + '.h5ad')
    return pdata_shapes


def add_metadata_to_shape(
    sdata: sd.SpatialData,
    obs_key: list,
    shape_key: str = "myshapes",
    target_coordinates="microns",
    table_key:str = 'table',
    right_on: str = None,
):
    """Add metadata to a shape in the sdata.shape.keys()

    Parameters
    ----------
    sdata
        SpatialData object.
    obs_key
        list of column's name that we want to add in the element shape
    shape_key
        key of element shape

    Returns
    -------
    Add some metadata in element shape.
    """
    if isinstance(obs_key, str):
        obs_key = [obs_key]
        
    for key in obs_key:
        if key in sdata.shapes[shape_key].columns:
            print(f'This column "{key}" is already present in the shape.')
            obs_key.remove(key)
            # return

    if right_on:
        obs_key.append(right_on)
        gdf = sdata.shapes[shape_key].merge(
            sdata[table_key].obs[obs_key], 
            how="left", left_index=True, right_on = right_on
        )
    else:
        gdf = sdata.shapes[shape_key].merge(
            sdata[table_key].obs[obs_key], 
            how="left", left_index=True, right_index=True
        )

    transfo = get_transformation(sdata[shape_key])
    # print(transfo)
    sdata.shapes[shape_key] = ShapesModel.parse(
        gdf, transformations={target_coordinates: transfo}
    )
    # print(get_transformation(sdata[shape_key]))

    sdata.shapes[shape_key]["len_shape"] = sdata.shapes[shape_key]["geometry"].apply(
        lambda x: shapely.count_coordinates(x)
    )
    return

def shapes_of_cell_type(
    sdata: sd.SpatialData,
    celltype: str,
    obs_key: str = "celltype_spatial",
    shape_key: str = "myshapes",
) -> list:
    """Extract shapes from a celltype. First step for the mean shape.

    Parameters
    ----------
    sdata
        SpatialData object.
    celltype
        name of the cell type we want to extract
    obs_key
        name of column where cell type can be found in sdata['table'].obs
    shape_key
        key of element shape

    Returns
    -------
    List of boundary coordinates for each cell.
    """
    # Extract cell shapes of the defined cell type
    idx_cells = sdata['table'].obs[sdata['table'].obs[obs_key] == celltype].index
    gdf_shapes_cells = sdata[shape_key].loc[idx_cells]

    if len(gdf_shapes_cells["geometry"].geom_type.unique()) != 1:
        print("Geometry type is not unique !!!")

    # Extract the x and y coordinates of each shape
    shapes_coordinates = (
        gdf_shapes_cells["geometry"].apply(lambda x: shapely.get_coordinates(x)).to_list()
    )

    # OLD extract
    # shapes_coordinates = []
    # for shape in gdf_shapes_cells["geometry"]:
    #     if shape.geom_type == "Polygon":
    #         # coordinates = get_coordinates(shape).tolist()
    #         coordinates = list(shape.exterior.coords)
    #         shapes_coordinates.append(coordinates)
    #     elif shape.geom_type == "MultiPolygon":
    #         print("MultiPolygon")
    #         for polygon in shape:
    #             # coordinates = shapely.get_coordinates(polygon).tolist()
    #             coordinates = list(polygon.exterior.coords)
    #             shapes_coordinates.append(coordinates)

    return shapes_coordinates
