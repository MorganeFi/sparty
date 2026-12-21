from ._constants import (
    XeniumKeys, MerscopeKeys, CosmxKeys, GENE_EXCLUDE_PATTERN, Compartment,
)
from ._validation import _check_compartment


# def _filter_compartment(df, cell_id_key: str, unassigned_id, compartment: Compartment):
#     """Keep transcripts assigned to a cell ('cell'), unassigned ('outside'), or all ('all')."""
#     if compartment == "all":
#         return df
#     unassigned = (df[cell_id_key] == unassigned_id) | df[cell_id_key].isna()

#     if compartment == "cell":
#         return df[~unassigned]
#     else:
#         return df[unassigned]

def _unassigned_mask(df, keys):
    """Boolean mask of transcripts not assigned to a cell (NaN cell id included).

    Falls back on the optional `keys.IS_UNASSIGNED` / `keys.CELL_KEY` columns
    when `keys.CELL_ID` is absent (e.g. CosMx flat files loaded by hand).
    """
    if keys.CELL_ID in df.columns:
        cell_ids = df[keys.CELL_ID]
        return keys.is_unassigned(cell_ids) | cell_ids.isna()

    is_unassigned_col = getattr(keys, "IS_UNASSIGNED", None)
    if is_unassigned_col in df.columns:
        return df[is_unassigned_col].astype(bool)

    cell_key = getattr(keys, "CELL_KEY", None)
    if cell_key in df.columns:
        return df[cell_key].astype(str).eq(keys.UNASSIGNED_CELL_KEY) | df[cell_key].isna()

    raise KeyError(f"No cell assignment column ('{keys.CELL_ID}') in the transcripts.")


def _filter_compartment(df, keys, compartment: Compartment):
    """Keep transcripts assigned to a cell ('cell'), unassigned ('outside'), or all ('all')."""
    if compartment == "all":
        return df
    unassigned = _unassigned_mask(df, keys)
    return df[~unassigned] if compartment == "cell" else df[unassigned]


def _filter_cells(df, keys, cells):
    """Keep `cells`, matched on the unique `keys.CELL_KEY` when present, else `keys.CELL_ID`."""
    if not cells:
        return df
    cell_key = getattr(keys, "CELL_KEY", None)
    cell_col = cell_key if cell_key in df.columns else keys.CELL_ID
    return df[df[cell_col].isin(cells)]



def _exclude_genes(df, feature_key: str, pattern):
    """Drop features matching `pattern` (e.g. control probes); no-op if `pattern` is None."""
    if pattern is None:
        return df
    return df[~df[feature_key].str.contains(pattern, regex=True, na=True)]

 
def filter_xenium(
    df, 
    genes: list | None = None, 
    cells: list | None = None, 
    qv:int = 20, 
    compartment: Compartment = "cell",
    gene_exclude_pattern: str = GENE_EXCLUDE_PATTERN,
):  
    _check_compartment(compartment)

    mask = df[XeniumKeys.QV_KEY] >= qv
    if XeniumKeys.IS_GENE in df.columns:
        mask &= df[XeniumKeys.IS_GENE]
    if genes:
        mask &= df[XeniumKeys.FEATURE_KEY].isin(genes)
    if cells:
        mask &= df[XeniumKeys.CELL_ID].isin(cells)

    df = df[mask].dropna(subset=[XeniumKeys.FEATURE_KEY])
    # df = _filter_compartment(df, XeniumKeys.CELL_ID, XeniumKeys.UNASSIGNED_CELL_ID, compartment)
    df = _filter_compartment(df, XeniumKeys, compartment)
    return _exclude_genes(df, XeniumKeys.FEATURE_KEY, gene_exclude_pattern)

    

def filter_merscope(
    df, 
    genes: list | None = None, 
    cells: list | None = None, 
    qv=None, 
    compartment: Compartment = "cell",
    gene_exclude_pattern: str = GENE_EXCLUDE_PATTERN,
):  
    _check_compartment(compartment)

    df = df.dropna(subset=[MerscopeKeys.FEATURE_KEY])
    if genes:
        df = df[df[MerscopeKeys.FEATURE_KEY].isin(genes)]
    if cells:
        df = df[df[MerscopeKeys.CELL_ID].isin(cells)]

    # df = _filter_compartment(df, MerscopeKeys.CELL_ID, MerscopeKeys.UNASSIGNED_CELL_ID, compartment)
    df = _filter_compartment(df, MerscopeKeys, compartment)
    return _exclude_genes(df, MerscopeKeys.FEATURE_KEY, gene_exclude_pattern)
    


def filter_cosmx(
    df, 
    genes: list | None = None, 
    cells: list | None = None, 
    qv=None, 
    compartment: Compartment = "cell",
    gene_exclude_pattern: str = GENE_EXCLUDE_PATTERN,
):  
    _check_compartment(compartment)

    df = df.dropna(subset=[CosmxKeys.FEATURE_KEY])

    if genes:
        df = df[df[CosmxKeys.FEATURE_KEY].isin(genes)]
    # if cells:
    #     df = df[df[CosmxKeys.CELL_ID].isin(cells)]
    df = _filter_cells(df, CosmxKeys, cells)
    df = _filter_compartment(df, CosmxKeys, compartment)
    # df = _filter_compartment(df, CosmxKeys.CELL_ID, CosmxKeys.UNASSIGNED_CELL_ID, compartment)
    return _exclude_genes(df, CosmxKeys.FEATURE_KEY, gene_exclude_pattern)
