from dataclasses import dataclass
from typing import Literal, get_args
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

    @staticmethod
    def is_unassigned(cell_id_series):
        return cell_id_series.eq(XeniumKeys.UNASSIGNED_CELL_ID)
    
@dataclass(frozen=True)
class MerscopeKeys:
    FEATURE_KEY = "gene"
    TRANSCRIPT_KEY = "transcripts" # TO MODIFIED
    CELL_ID = "cell_id"
    NUCLEUS_ID = "overlaps_nucleus"
    UNASSIGNED_CELL_ID = -1

    @staticmethod
    def is_unassigned(cell_id_series):
        return cell_id_series.eq(MerscopeKeys.UNASSIGNED_CELL_ID) 
    
@dataclass(frozen=True) 
class CosmxKeys:
    FEATURE_KEY = "target"
    TRANSCRIPT_KEY = "1_points" # NUMBER FOR EACH IMAGE from 1 to 30 depends on the dataset 
    CELL_ID = "cell_ID"
    NUCLEUS_ID = "overlaps_nucleus"
    UNASSIGNED_CELL_ID = 0
    # CELL_COMP = "CellComp"
    # OUTSIDE_COMP = "0" # # ['Membrane', '0', 'Nuclear', 'Cytoplasm'] ==> "CellComp"

    @staticmethod
    def is_unassigned(cell_id_series):
        return cell_id_series.eq(CosmxKeys.UNASSIGNED_CELL_ID)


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


## Compartments
Compartment = Literal["cell", "outside", "all"]
COMPARTMENTS: tuple[str, ...] = get_args(Compartment)

# VALID_DIMENSIONS = ("c", "y", "x")
# LOW_AVERAGE_COUNT = 0.01
# ATTRS_KEY = "spatialdata_attrs"