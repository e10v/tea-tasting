from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import tea_tasting.aggr
from tests._helpers import _compare_aggrs


if TYPE_CHECKING:
    from collections.abc import Hashable


pytest_plugins = ("tests.fixtures",)


COUNT = 100
MEANS = {"x": 5.0, "y": 4}
VARS = {"x": 3.0, "y": 2}
COVS = {("x", "y"): 1.0}


@pytest.fixture
def aggr() -> tea_tasting.aggr.Aggregate:
    return tea_tasting.aggr.Aggregate(count=COUNT, means=MEANS, vars=VARS, covs=COVS)


def test_aggr_spec_normalizes_and_infers_all_cols() -> None:
    spec = tea_tasting.aggr.AggrSpec(
        mean_cols=("b", "a", "a"),
        var_cols=("c", "b", "b"),
        cov_cols=(("d", "a"), ("a", "d"), ("c", "b")),
    )

    assert spec.mean_cols == ("a", "b")
    assert spec.var_cols == ("b", "c")
    assert spec.cov_cols == (("a", "d"), ("b", "c"))
    assert spec.all_cols == ("a", "b", "c", "d")

    universal_spec = tea_tasting.aggr.AggrSpec(mean_cols=("a",), all_cols=())
    assert universal_spec.all_cols == ()


def test_aggr_specs_merges_only_identical_samples() -> None:
    specs = tea_tasting.aggr.AggrSpecs(
        tea_tasting.aggr.AggrSpec(
            mean_cols=("a",), cov_cols=(("a", "b"),), all_cols=("a", "b"),
        ),
        tea_tasting.aggr.AggrSpec(
            var_cols=("b",), cov_cols=(("b", "a"),), all_cols=("b", "a"),
        ),
        tea_tasting.aggr.AggrSpec(mean_cols=("a",), all_cols=("a",)),
    )

    assert set(specs) == {("a",), ("a", "b")}
    assert len(specs) == 2
    assert specs[("a", "b")].mean_cols == ("a",)
    assert specs[("a", "b")].var_cols == ("b",)
    assert specs[("a", "b")].cov_cols == (("a", "b"),)

    merged = specs | tea_tasting.aggr.AggrSpecs(
        tea_tasting.aggr.AggrSpec(var_cols=("a",), all_cols=("a",)),
    )
    assert merged[("a",)].var_cols == ("a",)


def test_aggregate_init(aggr: tea_tasting.aggr.Aggregate) -> None:
    assert aggr.count == COUNT
    assert aggr.means == MEANS
    assert aggr.vars == VARS
    assert aggr.covs == COVS

def test_aggregate_normalizes_covariances() -> None:
    aggregate = tea_tasting.aggr.Aggregate(count=2, covs={("y", "x"): 3})
    assert aggregate.covs == {("x", "y"): 3}

def test_aggregate_calls(aggr: tea_tasting.aggr.Aggregate) -> None:
    assert aggr.mean("x") == MEANS["x"]
    assert aggr.mean("y") == MEANS["y"]
    assert aggr.var("x") == VARS["x"]
    assert aggr.var("y") == VARS["y"]
    assert aggr.cov("x", "y") == COVS["x", "y"]

def test_aggregate_none(aggr: tea_tasting.aggr.Aggregate) -> None:
    assert aggr.mean(None) == 1
    assert aggr.var(None) == 0
    assert aggr.cov(None, "y") == 0
    assert aggr.cov("x", None) == 0

def test_aggregate_ratio_var(aggr: tea_tasting.aggr.Aggregate) -> None:
    assert aggr.ratio_var("x", "y") == pytest.approx(0.2265625)

def test_aggregate_ratio_cov() -> None:
    aggr = tea_tasting.aggr.Aggregate(
        count=0,
        means={"a": 8, "b": 7, "c": 6, "d": 5},
        vars={},
        covs={("a", "c"): 4, ("a", "d"): 3, ("b", "c"): 2, ("b", "d"): 1},
    )
    assert aggr.ratio_cov("a", "b", "c", "d") == pytest.approx(-0.0146938775510204)

def test_aggregate_add(
    correct_aggr: tea_tasting.aggr.Aggregate,
    correct_aggr_by_variant: dict[Hashable, tea_tasting.aggr.Aggregate],
) -> None:
    combined_aggr = correct_aggr_by_variant[0] + correct_aggr_by_variant[1]
    _compare_aggrs(combined_aggr, correct_aggr)


def test_aggregates_mapping() -> None:
    aggregate = tea_tasting.aggr.Aggregate(count=1)
    aggrs = tea_tasting.aggr.Aggregates({("x",): aggregate})
    aggrs.aggregates.clear()
    assert len(aggrs) == 1
    assert list(aggrs) == [("x",)]
    assert aggrs[("x",)] is aggregate
