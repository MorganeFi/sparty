"""Get one transcripts table from a `SpatialData` (registered as `transcripts_fn`).

Signature of every `transcripts_fn`: ``(sdata, transcript_key) -> DataFrame``.

CosMx: `spatialdata_io.cosmx` writes one points element per FOV
(``"<fov>_points"``), each in local pixel coordinates with its own affine to
``"global"``; ``cell_ID`` is only unique within a FOV and is a categorical
whose categories differ between FOVs. The FOVs are moved to ``"global"`` and
concatenated.
"""
import re

import dask.dataframe as dd
import pandas as pd
from spatialdata import SpatialData
from spatialdata.models import PointsModel
from spatialdata.transformations import Identity, get_transformation

from ._constants import CosmxKeys
from ._transformations import apply_affine_dask
from ._validation import _assert_element_in_sdata


def get_transcripts(sdata: SpatialData, transcript_key: str = "transcripts"):
    """Default `transcripts_fn`: the `transcript_key` element of `sdata`."""
    _assert_element_in_sdata(sdata.points, transcript_key)
    return sdata[transcript_key]


def get_transcripts_cosmx(
    sdata: SpatialData, 
    transcript_key: str | list[str] | None = CosmxKeys.TRANSCRIPT_KEY
):
    """CosMx `transcripts_fn`.

    - `transcript_key` in `sdata` -> that element (already merged, or one FOV);
    - list of points keys -> those FOVs merged;
    - absent or None -> every ``"<fov>_points"`` merged.
    """
    if isinstance(transcript_key, str) and transcript_key in sdata:
        return sdata[transcript_key]
    if isinstance(transcript_key, (list, tuple)):
        for key in transcript_key:
            _assert_element_in_sdata(sdata.points, key)
        return merge_cosmx_points(sdata, points_keys=list(transcript_key), inplace=False, parse=False)
    if get_fov_points_keys(sdata):
        return merge_cosmx_points(sdata, inplace=False, parse=False)
    raise KeyError(
        f"'{transcript_key}' not found in sdata and no '<fov>_points' element to merge. "
        f"Points available: {list(sdata.points)}"
    )


def get_fov_points_keys(sdata: SpatialData, pattern: str = CosmxKeys.FOV_POINTS_PATTERN) -> list[str]:
    """Points keys matching ``"<fov>_points"``, sorted by FOV number."""
    regex = re.compile(pattern)
    keys = [k for k in sdata.points if regex.match(k)]
    return sorted(keys, key=lambda k: int(regex.match(k).group(1)))


def _prepare_fov(df: dd.DataFrame, coordinate_system: str, fov: int, feature_key: str) -> dd.DataFrame:
    transfo = get_transformation(df, to_coordinate_system=coordinate_system)
    if not isinstance(transfo, Identity):
        df = apply_affine_dask(df, transfo)
    # drop the per-FOV metadata: each FOV has its own transformation
    df = df.copy()
    df.attrs.clear()

    if CosmxKeys.FOV_KEY not in df.columns:
        df = df.assign(**{CosmxKeys.FOV_KEY: fov})

    cell_id = df[CosmxKeys.CELL_ID]
    if isinstance(cell_id.dtype, pd.CategoricalDtype):
        # categories differ between FOVs -> back to a plain integer column
        cell_id = cell_id.astype(str).astype("int64")
    # features: plain strings now, categorical once everything is concatenated
    return df.assign(**{CosmxKeys.CELL_ID: cell_id, feature_key: df[feature_key].astype(str)})


def merge_cosmx_points(
    sdata: SpatialData,
    points_keys: list[str] | None = None,
    transcript_key: str = CosmxKeys.TRANSCRIPT_KEY,
    coordinate_system: str = "global",
    feature_key: str = CosmxKeys.FEATURE_KEY,
    add_cell_key: bool = True,
    add_nucleus_flag: bool = True,
    remove_fov_points: bool = False,
    inplace: bool = True,
    parse: bool = True,
) -> dd.DataFrame:
    """Concatenate the per-FOV CosMx points into a single transcripts element.

    Parameters
    ----------
    sdata
        `SpatialData` from `spatialdata_io.cosmx`.
    points_keys
        Points to merge. Default: every ``"<fov>_points"`` element.
    transcript_key
        Name of the merged element added to `sdata`.
    coordinate_system
        Each FOV is moved to this coordinate system before concatenation; the
        merged element has an `Identity` to it.
    feature_key
        Gene column.
    add_cell_key
        Add ``cell_key = "<cell_ID>_<fov>"`` (unique across FOVs, matches the
        table obs_names). Unassigned transcripts get ``"UNASSIGNED"``.
    add_nucleus_flag
        Add ``overlaps_nucleus`` (``CellComp == "Nuclear"``).
    remove_fov_points
        Delete the per-FOV points from `sdata` (in memory only).
    inplace
        Add the merged element to `sdata` (implies `parse`).
    parse
        Validate with `PointsModel.parse` (makes `feature_key` categorical,
        one pass over the data). False is enough for statistics.

    Returns
    -------
    The merged (lazy) transcripts, with an `Identity` to `coordinate_system`.
    """
    if points_keys is None:
        points_keys = get_fov_points_keys(sdata)
    if len(points_keys) == 0:
        raise ValueError("No '<fov>_points' element found in sdata.points.")

    regex = re.compile(CosmxKeys.FOV_POINTS_PATTERN)
    parts = []
    for i, key in enumerate(points_keys):
        m = regex.match(key)
        fov = int(m.group(1)) if m else i + 1
        parts.append(_prepare_fov(sdata[key], coordinate_system, fov, feature_key))

    df = dd.concat(parts, axis=0, ignore_index=True, interleave_partitions=False)

    if add_cell_key:
        unassigned = df[CosmxKeys.CELL_ID].eq(CosmxKeys.UNASSIGNED_CELL_ID)
        key = df[CosmxKeys.CELL_ID].astype(str) + "_" + df[CosmxKeys.FOV_KEY].astype(str)
        df = df.assign(**{CosmxKeys.CELL_KEY: key.mask(unassigned, CosmxKeys.UNASSIGNED_CELL_KEY)})

    if add_nucleus_flag and CosmxKeys.CELL_COMP in df.columns:
        df = df.assign(**{CosmxKeys.NUCLEUS_ID: df[CosmxKeys.CELL_COMP].astype(str).eq(CosmxKeys.NUCLEAR_COMP)})

    if not (parse or inplace):
        # same metadata as a parsed element, so get_transformation() works downstream
        df.attrs.update({"transform": {coordinate_system: Identity()}})
        return df

    points = PointsModel.parse(
        df,
        coordinates={"x": "x", "y": "y"},
        feature_key=feature_key,
        instance_key=CosmxKeys.CELL_ID,
        transformations={coordinate_system: Identity()},
    )

    if inplace:
        sdata[transcript_key] = points
        if remove_fov_points:
            for key in points_keys:
                del sdata[key]
    return points
