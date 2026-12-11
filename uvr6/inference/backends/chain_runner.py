"""Run a secondary, pre process or vocal splitter model from inside another
separator (UVR5 separate.process_secondary_model and process_chain_model)."""
from __future__ import annotations

import os

from uvr6 import constants as c
from uvr6.audio import spec_utils
from uvr6.inference.model_data import ModelData


def _build(secondary_model: ModelData, process_data, **kwargs):
    from uvr6.inference.backends import separator_for

    return separator_for(secondary_model, process_data, **kwargs)


def process_secondary_model(secondary_model: ModelData, process_data, main_model_primary_stem_4_stem=None,
                            is_source_load=False, main_process_method=None, is_pre_proc_model=False,
                            is_return_dual=True, main_model_primary=None):
    if not is_pre_proc_model:
        process_data.reporter.process_iteration()

    kwargs = dict(main_model_primary_stem_4_stem=main_model_primary_stem_4_stem,
                  main_process_method=main_process_method, main_model_primary=main_model_primary)
    if secondary_model.process_method == c.DEMUCS_ARCH_TYPE or (secondary_model.process_method == c.MDX_ARCH_TYPE and secondary_model.is_mdx_c):
        kwargs["is_return_dual"] = is_return_dual
    separator = _build(secondary_model, process_data, **kwargs)
    secondary_sources = separator.separate()

    if isinstance(secondary_sources, dict) and not is_source_load and not is_pre_proc_model:
        return gather_sources(secondary_model.primary_model_primary_stem,
                              c.secondary_stem(secondary_model.primary_model_primary_stem), secondary_sources)
    return secondary_sources


def process_chain_model(secondary_model: ModelData, process_data, vocal_stem_path, master_vocal_source,
                        master_inst_source=None):
    process_data.reporter.process_iteration()

    if secondary_model.bv_model_rebalance:
        vocal_source = spec_utils.reduce_mix_bv(master_inst_source, master_vocal_source, reduction_rate=secondary_model.bv_model_rebalance)
    else:
        vocal_source = master_vocal_source

    vocal_stem_path = [vocal_source, os.path.splitext(os.path.basename(vocal_stem_path))[0]]
    separator = _build(secondary_model, process_data, vocal_stem_path=vocal_stem_path,
                       master_inst_source=master_inst_source, master_vocal_source=master_vocal_source)
    secondary_sources = separator.separate()
    return secondary_sources if isinstance(secondary_sources, dict) else None


def gather_sources(primary_stem_name, secondary_stem_name, secondary_sources: dict):
    source_primary = False
    source_secondary = False
    for key, value in secondary_sources.items():
        if key in primary_stem_name:
            source_primary = value
        if key in secondary_stem_name:
            source_secondary = value
    return source_primary, source_secondary
