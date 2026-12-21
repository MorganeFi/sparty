from dataclasses import dataclass
from typing import Literal, get_args
import pandas as pd

import re

@dataclass(frozen=True)
class XeniumKeys:
    FEATURE_KEY = "feature_name"
    TRANSCRIPT_KEY = "transcripts"
    CELL_ID = "cell_id"
    NUCLEUS_ID = "overlaps_nucleus"
    UNASSIGNED_CELL_ID = "UNASSIGNED"
    QV_KEY = "qv"
    IS_GENE = "is_gene"
    X,Y,Z = "x", "y", "z"
    
    @staticmethod
    def is_unassigned(cell_ids):
        return cell_ids.eq(XeniumKeys.UNASSIGNED_CELL_ID)
    
@dataclass(frozen=True)
class MerscopeKeys:
    FEATURE_KEY = "gene"
    TRANSCRIPT_KEY = "transcripts" # TO MODIFIED
    CELL_ID = "cell_id"
    NUCLEUS_ID = "overlaps_nucleus"
    UNASSIGNED_CELL_ID = -1
    X,Y,Z = "x", "y", "z"

    @staticmethod
    def is_unassigned(cell_ids):
        return cell_ids.eq(MerscopeKeys.UNASSIGNED_CELL_ID)

@dataclass(frozen=True)
class CosmxKeys:
    FEATURE_KEY = "target"
    # TRANSCRIPT_KEY = "1_points" # NUMBER FOR EACH IMAGE from 1 to 30 depends on the dataset 
    TRANSCRIPT_KEY = "transcripts" # merged element; spatialdata_io.cosmx gives one "<fov>_points" per FOV
    FOV_POINTS_PATTERN = r"^(\d+)_points$" # 1 "<fov>_points" per FOV
    FOV_KEY = "fov"
    CELL_ID = "cell_ID"            # unique within a FOV only
    CELL_KEY = "cell_key"          # "<cell_ID>_<fov>", unique, = table obs_names
    NUCLEUS_ID = "overlaps_nucleus"
    UNASSIGNED_CELL_ID = 0
    UNASSIGNED_CELL_KEY = "UNASSIGNED"
    IS_UNASSIGNED = "is_unassigned"  # flat files loaded by hand
    CELL_COMP = "CellComp"           # ['Membrane', '0', 'Nuclear', 'Cytoplasm']
    NUCLEAR_COMP = "Nuclear"
    X,Y,Z = "x", "y", "z_raw"
    # OUTSIDE_COMP = "0" # # ['Membrane', '0', 'Nuclear', 'Cytoplasm'] ==> "CellComp"

    @staticmethod
    def is_unassigned(cell_ids):
        """Robust to int, str or categorical `cell_ID` (0 or "0"); NaN = unassigned."""
        is_na = cell_ids.isna()
        if isinstance(cell_ids.dtype, pd.CategoricalDtype) or not pd.api.types.is_numeric_dtype(cell_ids.dtype):
            return cell_ids.astype(str).eq(str(CosmxKeys.UNASSIGNED_CELL_ID)) | is_na
        return cell_ids.eq(CosmxKeys.UNASSIGNED_CELL_ID) | is_na
    

PACKAGE_KEY = "sparty"  
SUPPORTED_TECHNOLOGIES = ("xenium", "merscope", "cosmx")

CONTROL_PREFIXES: tuple[str, ...] = (
    # Xenium
    "UnassignedCodeword_",
    "NegControlCodeword_",
    "DeprecatedCodeword_",
    "NegControlProbe_",
    "Intergenic_Region_",
    "BLANK_", # Old Xenium panels 
    # CosMx
    "NegPrb",
    "SystemControl",
    "FalseCode",
    # MERSCOPE
    "Blank-",
)
# notarget*"
# "nan|<NA>|.*control.*|antisense.*|false.*|neg.*"
GENE_EXCLUDE_PATTERN = r"^(?:" + "|".join(map(re.escape, CONTROL_PREFIXES)) + r")"


## DE parameters
PADJ_COLUMN = "padj"
BASE_MEAN_COLUMN = "baseMean"
PCT_COLUMN = "pct"
LOGFC_COLUMN = "log2FoldChange"
PB_RESULT, PB_MATRIX, PB_PARAMS = "result", "matrix", "params"

## Compartments
Compartment = Literal["cell", "outside", "all"]
COMPARTMENTS: tuple[str, ...] = get_args(Compartment)

# VALID_DIMENSIONS = ("c", "y", "x")
# LOW_AVERAGE_COUNT = 0.01
# ATTRS_KEY = "spatialdata_attrs"