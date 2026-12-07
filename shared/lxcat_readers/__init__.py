"""Format-specific LXCat, BOLSIG+, LoKI-B, Magboltz, and mapped-CSV swarm readers (Audit A03 E1.1)."""

from shared.lxcat_readers.common import ParsedSwarmDataset, SwarmColumn
from shared.lxcat_readers.lxcat_legacy import read_lxcat_swarm_legacy
from shared.lxcat_readers.lxcat3_json import read_lxcat3_json
from shared.lxcat_readers.bolsig import read_bolsig_output
from shared.lxcat_readers.lokib import read_lokib_swarm
from shared.lxcat_readers.magboltz import read_magboltz_table
from shared.lxcat_readers.csv_mapped import read_csv_with_map

__all__ = [
    "SwarmColumn",
    "ParsedSwarmDataset",
    "read_lxcat_swarm_legacy",
    "read_lxcat3_json",
    "read_bolsig_output",
    "read_lokib_swarm",
    "read_magboltz_table",
    "read_csv_with_map",
]
