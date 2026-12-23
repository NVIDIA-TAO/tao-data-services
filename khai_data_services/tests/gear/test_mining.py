# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The gear's mining method (``gear/mining``): the site's method, the complete ``hybrid_mining``
params of an iteration and each method's mine configuration contract - the cases of tao-khai's
``runner/mining`` (``test_cv_gear_data_rules``), with the resolved defaults in the argument."""

import json
from pathlib import Path

import pytest
from khai.core.errors import ValidationError
from khai_data_services.contracts import selector_schemas
from khai_data_services.gear.mining import (
    HYBRID,
    KNN,
    MINING,
    PINNED,
    configuration_schema,
    has_prompts,
    hybrid_params,
    is_hybrid,
    mining_method,
)
from khai_data_services.ops import modules

CONTRACT = json.loads(
    (Path(__file__).parents[1] / "ops" / "fixtures" / "methods" / "mining.hybrid_mining.json").read_text()
)
METHODS = {"mining.hybrid_mining": {"operation": "mine", **CONTRACT}}


def defaults(method=HYBRID, **params):
    resolved = {**CONTRACT["defaults"], **params}
    return {"methods": {"mining": {"default": method, HYBRID: resolved}}}


def test_the_site_names_its_mining_method():
    assert (mining_method(defaults(KNN)), is_hybrid(defaults(KNN))) == ("knn_embedding", False)
    assert (mining_method(defaults()), is_hybrid(defaults())) == ("hybrid_mining", True)
    assert (KNN, HYBRID) == ("knn_embedding", "hybrid_mining")


def test_the_rules_name_the_module_the_ops_declare():
    """The rules import no ops module: the mining module's name is written on each side."""
    assert MINING == modules.Module.MINING == "mining"


def test_a_prompt_bank_is_the_bindings_scoring_prompts():
    assert has_prompts({"scoring": {"prompts": ["a dog"]}})
    assert not has_prompts({}) and not has_prompts({"scoring": None}) and not has_prompts({"scoring": {}})


def test_hybrid_params_are_the_runs_resolved_method_parameters():
    params = hybrid_params(defaults(neighbors_per_query=5, max_samples=50), {})
    assert params == {
        **CONTRACT["defaults"],
        "max_samples": 50,
        "neighbors_per_query": 5,
        "exploration_fraction": 0.0,
    }


def test_hybrid_explores_only_with_a_prompt_bank_and_takes_the_sites_values():
    explored = hybrid_params(defaults(max_samples=50), {"mining": {"prompts": ["a"]}})
    assert explored["exploration_fraction"] == CONTRACT["defaults"]["exploration_fraction"]
    site = hybrid_params(defaults(diversity_weight=0.5), {})
    assert (site["diversity_weight"], site["max_samples"]) == (0.5, CONTRACT["defaults"]["max_samples"])


def test_params_that_do_not_hold_together_or_are_not_described_are_refused():
    with pytest.raises(ValidationError, match="similarities") as refused:
        hybrid_params(defaults(min_similarity=0.999), {})
    assert refused.value.code == "invalid_arguments"
    with pytest.raises(ValidationError) as refused:
        hybrid_params(defaults(max_samples=0), {})
    assert refused.value.code == "invalid_arguments"
    with pytest.raises(ValidationError, match="No method 'hybrid_mining'") as refused:
        hybrid_params({"methods": {"mining": {"default": HYBRID}}}, {})
    assert refused.value.code == "unknown_method"


def test_the_configuration_contract_is_the_described_one_else_khai_cores():
    assert configuration_schema(HYBRID, METHODS) == CONTRACT["schema"]
    fallback = configuration_schema(HYBRID, None)
    assert fallback["properties"].keys() == CONTRACT["schema"]["properties"].keys()
    assert configuration_schema(KNN, METHODS) == selector_schemas()[0]["properties"]["configuration"]
    assert all(name in configuration_schema(method, None)["properties"] for method in PINNED for name in PINNED[method])
