"""HUPD patent adapter: slice spec -> unified patent records from cached tarballs.

Selection uses the metadata feather (application numbers by main-CPC/year, or
title keywords when no CPC prefixes are given); record streaming reuses the
year tarballs under data/raw/hf (downloaded once via huggingface_hub, then cached).
"""
import random

from src.config import CFG, Cfg
from src.data.hupd import download_year_tars, iter_records, select_application_ids


class HupdAdapter:
    name = "hupd"
    source_type = "patent"

    def __init__(self, cfg: Cfg = CFG, tar_provider=None):
        self.cfg = cfg
        self._tar_provider = tar_provider or download_year_tars
        self.stats: dict = {"candidates": 0, "kept": 0}

    def fetch(self, validated_slice) -> list[dict]:
        spec = validated_slice.spec
        years = validated_slice.patent_year_range
        self.stats = {"candidates": 0, "kept": 0}
        if not years:
            return []
        wanted, n_candidates = select_application_ids(
            list(spec.cpc_prefixes), years, list(spec.keywords))
        self.stats["candidates"] = n_candidates
        if len(wanted) > spec.max_patents:
            wanted = set(random.Random(self.cfg.sample_seed).sample(
                sorted(wanted), spec.max_patents))
        tar_paths = self._tar_provider(list(range(years[0], years[1] + 1)))
        records = iter_records(tar_paths, wanted)
        records = records[: spec.max_patents]
        self.stats["kept"] = len(records)
        return records
