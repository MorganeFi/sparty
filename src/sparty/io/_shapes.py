from pathlib import Path
import pandas as pd
import geopandas as gpd
import shapely
# from ..pl._shapes import plot_shapes

def shapes_from_xe(
    file: str | Path,
    pixel_size: float = 0.2125,
    skiprows: int = 2,
    min_points: int = 3,
    plot_fig: bool = True,
    ncols: int = 4,
    return_gdf: bool = True, 
    verbose: bool = False,
) -> gpd.GeoDataFrame | dict[str, shapely.Polygon]:
    """
    Build polygons from a Xenium Explorer coordinates CSV.  # Create polygons from a CSV file containing X/Y coordinates.
 
    Parameters
    ----------
    file
        CSV exported from Xenium Explorer, with ``X``/``Y`` columns (microns) and
        an optional ``Selection`` column naming each polygon.
    pixel_size
        Microns per pixel, used to convert coordinates to pixels.
        ``None`` keeps coordinates in microns.
    skiprows
        Header lines to skip (Xenium Explorer writes 2 comment lines).
    min_points
        Selections with fewer points are skipped.
    plot_fig
        Plot the polygons.
    ncols
        Number of columns of the plot grid.
    return_gdf
        Return a GeoDataFrame (``name``, ``geometry``) instead of a dict.
    verbose
        Report skipped selections.
 
    Returns
    -------
    GeoDataFrame with one row per polygon, or ``{name: Polygon}``.
    """
    if pixel_size is not None and pixel_size <= 0:
        raise ValueError("pixel_size must be greater than 0.")
        
    df = pd.read_csv(file, skiprows=skiprows)

    if not {"X", "Y"}.issubset(df.columns):
        raise ValueError("CSV file must contain 'X' and 'Y' columns.")

    if "Selection" not in df.columns:
        df["Selection"] = "shape"

    shapes = {}

    for name, group in df.groupby("Selection", sort=False):
        if len(group) < min_points:
            if verbose:
                print(f"Selection '{name}' skipped: {len(group)} points < {min_points}.")
            continue
        coords = group[["X", "Y"]].to_numpy()
        shapes[name] = shapely.Polygon(coords / pixel_size if pixel_size else coords)
        # coords = group[["X", "Y"]] / pixel_size
        # shapes[name] = shapely.Polygon(coords.to_numpy())
    
    if plot_fig:
        from ..pl._shapes import plot_shapes
        plot_shapes(shapes, ncols=ncols)
       
    if not return_gdf:
        return shapes
    
    return gpd.GeoDataFrame({
        "name": list(shapes.keys()),
        "geometry": list(shapes.values())},
        geometry="geometry",
    )

