"""Strict task overrides with explicitly open, name-keyed reference maps."""
from omegaconf import OmegaConf


def merge_overrides(cfg, *overrides):
    OmegaConf.set_struct(cfg, True)
    for path in ("scoring.mirror_filter.framework_structures", "scoring.mirror_filter.target_chain_map"):
        node = OmegaConf.select(cfg, path)
        if node is not None:
            OmegaConf.set_struct(node, False)
    return OmegaConf.merge(cfg, *overrides)
