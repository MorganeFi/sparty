import dask.dataframe as dd
import pandas as pd
import dask
from spatialdata import SpatialData

from .transcripts import subset_transcripts

from .._registry import TECHNO_REGISTRY
from .._constants import GENE_EXCLUDE_PATTERN
from .._validation import (
    _assert_technology_supported,
    _assert_dict_of_spatialdata,
    _assert_element_in_sdata,
    _normalize_sdatas,
)
import warnings
from typing import Literal
 

 
_COMPARTMENTS = ("outside", "nucleus", "cytoplasm")
_COUNT_COLS = ["total_counts"] + [f"{c}_counts" for c in _COMPARTMENTS]
_PCT_COLS = [f"pct_{c}" for c in _COMPARTMENTS]
 

## A METTRE AILLEURS !!
def cells_dist_min(
    sdata,
    point,
    shapes_key = 'cell_boundaries',
    centroid: bool = False,
):
    if centroid:
        return sdata[shapes_key].geometry.centroid.distance(point).idxmin()
    else:
        return sdata[shapes_key].geometry.distance(point).idxmin()


 
def _has_nucleus_column(keys, df) -> bool:
    """Whether the technology defines a nucleus flag and the data carries it."""
    nucleus_key = getattr(keys, "NUCLEUS_ID", None)
    return nucleus_key is not None and nucleus_key in df.columns


def _aggregate_compartments(df, keys, group_cols: list[str], has_nucleus: bool = True):
    """Count transcripts per group in nucleus / cytoplasm / outside.

    Lazy if `df` is a dask DataFrame. Each transcript falls in exactly one
    compartment: outside (unassigned), else nucleus or cytoplasm according
    to the nucleus flag. Without nucleus flag, nucleus and cytoplasm are NaN.
    """
    is_outside = keys.is_unassigned(df[keys.CELL_ID])
    df = df.assign(outside_i=is_outside.astype("int8"))

    if not has_nucleus:
        agg = df.groupby(group_cols, observed=True).agg(
            total_counts=("outside_i", "count"),
            outside_counts=("outside_i", "sum"),
        )
        return agg.assign(nucleus_counts=np.nan, cytoplasm_counts=np.nan)

    in_nucleus = df[keys.NUCLEUS_ID].astype(bool)
    df = df.assign(
        nucleus_i=(in_nucleus & ~is_outside).astype("int8"),
        cytoplasm_i=(~in_nucleus & ~is_outside).astype("int8"),
    )
    return df.groupby(group_cols, observed=True).agg(
        total_counts=("outside_i", "count"),
        outside_counts=("outside_i", "sum"),
        nucleus_counts=("nucleus_i", "sum"),
        cytoplasm_counts=("cytoplasm_i", "sum"),
    )


def _add_percentages(df: pd.DataFrame) -> pd.DataFrame:
    """Add a `pct_*` column (0-100) for each `*_counts` compartment present."""
    for c in _COMPARTMENTS:
        if f"{c}_counts" in df.columns:
            df[f"pct_{c}"] = df[f"{c}_counts"] / df["total_counts"] * 100
    return df




def compute_compartment_stats(
    sdatas: SpatialData | dict[str, SpatialData],
    per_cell: bool = False,
    include_unassigned: bool | None = None,
    genes: str | list[str] | None = None,
    qv: float = 20,
    technology: str = "xenium",
    gene_exclude_pattern: str = GENE_EXCLUDE_PATTERN,
    transcript_key: str = "transcripts",
    verbose: bool = True,
) -> pd.DataFrame:
    """Distribution of transcripts across nucleus, cytoplasm and outside cells.

    Filtering goes through `subset_transcripts`, so QV thresholding and gene
    exclusion are identical to the rest of the package. All samples are
    aggregated lazily and computed in a single dask pass.

    Parameters
    ----------
    sdatas
        Mapping of sample names to `SpatialData` objects.
    per_cell
        If False, one row per gene and sample. If True, one row per gene,
        cell and sample.
    include_unassigned
        If True, percentages are over all transcripts of the gene, and
        ``pct_outside + pct_nucleus + pct_cytoplasm = 100``. If False, only
        transcripts assigned to a cell are kept, outside columns are dropped,
        and ``pct_nucleus + pct_cytoplasm = 100``. Defaults to True for
        ``per_cell=False`` and False for ``per_cell=True``; True is not
        allowed with ``per_cell=True``.
    genes
        Optional gene or list of genes to restrict the computation to.
    qv
        Minimum quality value. Ignored for technologies without a QV column.
    technology
        Key of `TECHNO_REGISTRY` (e.g. ``"xenium"``, ``"merscope"``, ``"cosmx"``).
    gene_exclude_pattern
        Regex excluding control and blank probes.
    transcript_key
        Key of the transcripts element in each `SpatialData`.
    verbose
        Print a message for empty samples and samples without nucleus flag.

    Returns
    -------
    Tidy `DataFrame` with columns ``sample``, ``gene``, ``cell_id`` (if
    `per_cell`), ``total_counts``, ``outside_counts`` (if
    `include_unassigned`), ``nucleus_counts``, ``cytoplasm_counts`` and the
    matching ``pct_*`` columns (0-100). Nucleus and cytoplasm are NaN for
    samples without a nucleus flag.
    """
    if include_unassigned is None:
        include_unassigned = not per_cell
    if per_cell and include_unassigned:
        raise ValueError("per_cell=True requires include_unassigned=False.")
    
    sdatas = _normalize_sdatas(sdatas)
    technology = _assert_technology_supported(technology)
    _assert_dict_of_spatialdata(sdatas, "sdatas")
    keys = TECHNO_REGISTRY[technology]["keys"]

    group_cols = [keys.FEATURE_KEY, keys.CELL_ID] if per_cell else [keys.FEATURE_KEY]
    compartment = "all" if include_unassigned else "cell"

    lazy, no_nucleus = {}, []
    for sample, sdata in sdatas.items():
        _assert_element_in_sdata(sdata, transcript_key)
        has_nucleus = _has_nucleus_column(keys, sdata[transcript_key])
        if not has_nucleus:
            no_nucleus.append(sample)

        columns = [keys.FEATURE_KEY, keys.CELL_ID]
        if has_nucleus:
            columns.append(keys.NUCLEUS_ID)

        df = subset_transcripts(
            sdata,
            genes=genes,
            qv=qv,
            technology=technology,
            transcript_key=transcript_key,
            compartment=compartment,
            gene_exclude_pattern=gene_exclude_pattern,
            transform=False,
            columns=columns,
            compute=False,
        )
        lazy[sample] = _aggregate_compartments(df, keys, group_cols, has_nucleus)

    if verbose and no_nucleus:
        print(f"No nucleus flag in {no_nucleus}: nucleus/cytoplasm set to NaN.")

    (computed,) = dask.compute(lazy)

    out = []
    for sample, agg in computed.items():
        if agg.empty:
            if verbose:
                print(f"Sample '{sample}': no transcripts passed the filters.")
            continue
        out.append(agg.reset_index().assign(sample=sample))

    if not out:
        raise ValueError("No transcripts passed the filters in any sample.")

    stats = pd.concat(out, ignore_index=True)
    stats = stats.rename(columns={keys.FEATURE_KEY: "gene", keys.CELL_ID: "cell_id"})

    if not include_unassigned:
        if stats["outside_counts"].sum() > 0:
            raise ValueError(
                "subset_transcripts(compartment='cell') returned unassigned "
                "transcripts. Check the technology filter_fn."
            )
        stats = stats.drop(columns="outside_counts")

    stats = _add_percentages(stats)
    id_cols = ["sample", "gene"] + (["cell_id"] if per_cell else [])
    return stats[id_cols + [c for c in stats.columns if c not in id_cols]]



# def summarize_compartments_by_sample(res: pd.DataFrame) -> pd.DataFrame:
#     """Sample-level compartment percentages, derived from the gene table."""
#     cols = ["total_counts", "outside_counts", "nucleus_counts", "cytoplasm_counts"]
#     s = res.groupby("sample", observed=True)[cols].sum()
#     for c in ("outside", "nucleus", "cytoplasm"):
#         s[f"pct_{c}"] = s[f"{c}_counts"] / s["total_counts"] * 100
#     return s.reset_index()


def summarize_compartment_stats(stats: pd.DataFrame) -> pd.DataFrame:
    """Sample-level compartment percentages.

    Parameters
    ----------
    stats
        Output of `compute_compartment_stats`.

    Returns
    -------
    One row per sample with summed counts and ``pct_*`` columns (0-100).
    """
    count_cols = [c for c in stats.columns if c.endswith("_counts")]
    s = stats.groupby("sample", observed=True)[count_cols].sum(min_count=1)
    return _add_percentages(s).reset_index()


def _rank_one_direction(
    r: pd.DataFrame,
    metric: str,
    largest: bool,
    method: Literal["frequency", "median"],
    n_top: int,
    n_genes: int,
    min_samples: int | None,
    n_detected: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rank genes in one direction. Returns (summary, per-sample top rows)."""
    if method == "frequency":
        rank = r.groupby("sample", observed=True)[metric].rank(
            ascending=not largest, method="first"
        )
        pool = r[rank <= n_top]
        summary = pool.groupby("gene", observed=True).agg(
            n_top_samples=("sample", "nunique"),
            median_metric=(metric, "median"),
        )
        sort_by, ascending = ["n_top_samples", "median_metric"], [False, not largest]
    else:
        pool = r
        summary = pool.groupby("gene", observed=True).agg(median_metric=(metric, "median"))
        sort_by, ascending = ["median_metric"], [not largest]

    summary = summary.join(n_detected)
    if min_samples is not None:
        summary = summary[summary["n_detected"] >= min_samples]

    summary = summary.sort_values(sort_by, ascending=ascending).head(n_genes).reset_index()
    summary.insert(1, "rank", range(1, len(summary) + 1))
    return summary, pool[pool["gene"].isin(summary["gene"])]



def rank_compartment_genes(
    stats: pd.DataFrame,
    metric: str = "pct_outside",
    direction: Literal["high", "low", "both"] = "both",
    method: Literal["frequency", "median"] = "frequency",
    min_counts: int = 100,
    n_top: int = 10,
    n_genes: int = 10,
    min_samples: int | None = None,
    return_rows: Literal["top", "all"] | None = None,
) -> pd.DataFrame:
    """Rank genes by a compartment metric across samples.

    Only gene-sample pairs with ``total_counts >= min_counts`` are considered.

    Parameters
    ----------
    stats
        Output of `compute_compartment_stats` with ``per_cell=False``.
        Use ``include_unassigned=True`` (default) to rank on ``pct_outside``.
    metric
        Column to rank on, e.g. ``"pct_outside"`` or ``"pct_nucleus"``.
    direction
        ``"high"`` (largest values), ``"low"``, or ``"both"``.
    method
        ``"frequency"``: genes most often in the per-sample top `n_top`,
        ties broken by the median of `metric` over those top appearances.
        ``"median"``: genes with the most extreme median `metric` across all
        samples where they pass `min_counts`.
    min_counts
        Minimum transcripts for a gene in a sample to be considered.
    n_top
        Per-sample top size (``method="frequency"`` only).
    n_genes
        Number of genes returned per direction.
    min_samples
        Minimum number of samples where the gene passes `min_counts`.
        Recommended with ``method="median"``.
    return_rows
        None: one row per gene. ``"top"``: per-sample rows where the gene is
        in that sample's top `n_top` (``"frequency"`` only, equals ``"all"``
        otherwise). ``"all"``: per-sample rows for every sample where the
        gene passes `min_counts`. Gene-level columns are merged in.

    Returns
    -------
    Tidy `DataFrame` with columns ``direction``, ``gene``, ``rank``,
    ``n_detected``, ``median_metric`` (and ``n_top_samples`` for
    ``method="frequency"``), plus per-sample columns if `return_rows` is set.
    """
    if "cell_id" in stats.columns:
        raise ValueError("`stats` must come from compute_compartment_stats(per_cell=False).")
    if metric not in stats.columns:
        raise ValueError(f"`{metric}` not in stats. Use include_unassigned=True for pct_outside.")
    if direction not in ("high", "low", "both"):
        raise ValueError(f"`direction` must be 'high', 'low' or 'both', got {direction!r}.")
    if method not in ("frequency", "median"):
        raise ValueError(f"`method` must be 'frequency' or 'median', got {method!r}.")
    if return_rows not in (None, "top", "all"):
        raise ValueError(f"`return_rows` must be None, 'top' or 'all', got {return_rows!r}.")

    r = stats[stats["total_counts"] >= min_counts].dropna(subset=[metric])
    n_detected = r.groupby("gene", observed=True)["sample"].nunique().rename("n_detected")

    directions = ("high", "low") if direction == "both" else (direction,)
    summaries, rows = [], []
    for d in directions:
        summary, top_rows = _rank_one_direction(
            r, metric, d == "high", method, n_top, n_genes, min_samples, n_detected
        )
        summaries.append(summary.assign(direction=d))
        selected = top_rows if return_rows == "top" else r[r["gene"].isin(summary["gene"])]
        rows.append(selected.assign(direction=d))

    summary = pd.concat(summaries, ignore_index=True)
    summary = summary[["direction"] + [c for c in summary.columns if c != "direction"]]
    if return_rows is None:
        return summary

    rows = pd.concat(rows, ignore_index=True)
    return rows.merge(summary, on=["gene", "direction"], how="left")




### TO REMOVE ??
def compute_stat_in_cells(
    sdata,
    sample: str | None = None,
    genes: str | list | None = None,
    # data: pd.DataFrame,
    group_by: list = ['feature_name', 'cell_id'],
    qv: int = 20,
    technology = "Xenium", # 'Xenium' or 'Merscope'
    # gene_exclude_pattern = GENE_EXCLUDE_PATTERN,
    feature_key: str = 'feature_name',
    transcript_key: str= "transcripts",
    nucleus_key: str = 'overlaps_nucleus',
) -> pd.DataFrame:
    """
    Compute number the proportion of each gene in each compartment (nucleus, cytoplasm, outside cell).

    Parameters
    ----------
        to be completed

    Returns
    -------
        to be completed
    """
    data = subset_transcripts(
        sdata=sdata,
        genes=genes,
        qv=qv,
        transcript_key=transcript_key,
        technology = technology, # 'Xenium' or 'Merscope'
        compartment="cell",
        # only_in_cell = True,
        # only_outside = False,
        # feature_key=feature_key,
        # transform = True,
        # scale = False,
        # copy = True,
        return_gpd = False,
    )

    percent_in_nucleus = data.groupby(group_by, observed = True)[nucleus_key].mean() * 100

    result = pd.DataFrame({
        'percent_in_nucleus': percent_in_nucleus,
        'percent_in_cytoplasm': 100 - percent_in_nucleus
    })
    result['counts'] = data.groupby(group_by, observed = True)[group_by[0]].count()
    if sample:
        result['sample'] = sample
    return result.reset_index()



def compute_unassigned_transcripts_stats(
    # sdatas: SpatialData | dict[str, SpatialData], 
    sdatas: dict[str, SpatialData],
    qv: float = 20,
    technology: str = "xenium",
    gene_exclude_pattern: str = GENE_EXCLUDE_PATTERN,
    transcript_key: str = "transcripts",
    # feature_key: str = None,
    # cell_id_key: str = None,
    # unassigned_label: str = None,
) -> pd.DataFrame:
    """Compute the proportion of high-quality transcripts left unassigned to a cell.

    Filtering is delegated to the technology-specific `filter_fn` registered
    in `TECHNO_REGISTRY`, so QV thresholding (Xenium only) and gene exclusion
    patterns stay consistent with the rest of the filtering API.

    Parameters
    ----------
    sdata_dict
        Dictionary mapping sample names to their corresponding `SpatialData`.
    technology
        Key of `TECHNO_REGISTRY` (e.g. "xenium", "merscope", "cosmx").
    qv
        Minimum quality value. Ignored for technologies without a QV column.
    gene_exclude_pattern
        Regex excluding control/blank probes from `feature_key`.
    transcripts_key
        Key of the transcripts element in each `SpatialData`.

    Returns
    -------
    Tidy `DataFrame` with columns
    `['sample', 'pct_unassigned', 'total_unassigned', 'total_transcripts']`.
    """
    technology = _assert_technology_supported(technology=technology)
    _assert_dict_of_spatialdata(sdatas, "sdatas")
    # _assert_dict_of_spatialdata(sdatas)
    keys = TECHNO_REGISTRY[technology]["keys"]
    transcripts_fn = TECHNO_REGISTRY[technology]["transcripts_fn"]
    filter_fn = TECHNO_REGISTRY[technology]["filter_fn"]

    records = []

    for sample, sdata in sdatas.items():
        df_transcripts = transcripts_fn(sdata, transcript_key)
        # _assert_element_in_sdata(sdata, transcript_key)
        # df_transcripts = sdata[transcript_key]

        # pool of high-quality gene transcripts, regardless of cell assignment
        mol_hq = filter_fn(
            df_transcripts,
            qv=qv,
            compartment="all", # replace only_in_cell=False, only_outside=False,
            gene_exclude_pattern=gene_exclude_pattern,
        )
        
        is_unassigned = keys.is_unassigned(mol_hq[keys.CELL_ID])
        # is_unassigned = mol_hq[keys.CELL_ID].eq(keys.UNASSIGNED_CELL_ID)

        if isinstance(mol_hq, dd.DataFrame):
            nb_unassigned, nb_transcripts = dask.compute(
                is_unassigned.sum(), mol_hq.shape[0] 
            )
            if technology == "merscope":
                nb_nan_cell_id = mol_hq[keys.CELL_ID].isna().sum().compute()
        else:
            nb_unassigned = int(is_unassigned.sum())
            nb_transcripts = len(mol_hq)

            if technology == "merscope":
                nb_nan_cell_id = mol_hq[keys.CELL_ID].isna().sum()         

        if nb_transcripts == 0:
            print(f"Sample '{sample}': no transcripts passed the filters.")
            continue

        if (technology == "merscope") and (nb_nan_cell_id > 0):
            print(f"Nan is cell_id ({nb_nan_cell_id})!! ")

        records.append({
            "sample": sample,
            "pct_unassigned": nb_unassigned / nb_transcripts,
            "total_unassigned": nb_unassigned,
            "total_transcripts": nb_transcripts,
        })

    return pd.DataFrame(records)


