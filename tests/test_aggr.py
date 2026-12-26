from __future__ import annotations

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest

import tea_tasting.aggr
import tea_tasting.datasets


COUNT = 100
MEANS = {"x": 5.0, "y": 4}
VARS = {"x": 3.0, "y": 2}
COVS = {("x", "y"): 1.0}


@pytest.fixture
def aggr() -> tea_tasting.aggr.Aggregate:
    return tea_tasting.aggr.Aggregate(count=COUNT, means=MEANS, vars=VARS, covs=COVS)

@pytest.fixture
def data_arrow() -> pa.Table:
    return tea_tasting.datasets.make_users_data(n_users=100, rng=42)

@pytest.fixture
def correct_aggr(data_arrow: pa.Table) -> tea_tasting.aggr.Aggregate:
    return tea_tasting.aggr.Aggregate(
        count=data_arrow.num_rows,
        means={
            "sessions": pc.mean(data_arrow["sessions"]).as_py(),
            "orders": pc.mean(data_arrow["orders"]).as_py(),
        },
        vars={
            "sessions": pc.variance(data_arrow["sessions"], ddof=1).as_py(),
            "orders": pc.variance(data_arrow["orders"], ddof=1).as_py(),
        },
        covs={
            ("orders", "sessions"): np.cov(
                data_arrow["sessions"].combine_chunks().to_numpy(zero_copy_only=False),
                data_arrow["orders"].combine_chunks().to_numpy(zero_copy_only=False),
                ddof=1,
            )[0, 1],
        },
    )

@pytest.fixture
def correct_aggr_by_variant(
    data_arrow: pa.Table,
) -> dict[int, tea_tasting.aggr.Aggregate]:
    variant_col = data_arrow["variant"]
    aggr_by_variant = {}
    for var in variant_col.unique().to_pylist():
        var_data = data_arrow.filter(pc.equal(variant_col, pa.scalar(var)))
        aggr_by_variant |= {var: tea_tasting.aggr.Aggregate(
            count=var_data.num_rows,
            means={
                "sessions": pc.mean(var_data["sessions"]).as_py(),
                "orders": pc.mean(var_data["orders"]).as_py(),
            },
            vars={
                "sessions": pc.variance(var_data["sessions"], ddof=1).as_py(),
                "orders": pc.variance(var_data["orders"], ddof=1).as_py(),
            },
            covs={
                ("orders", "sessions"): np.cov(
                    var_data["sessions"].combine_chunks().to_numpy(zero_copy_only=False),
                    var_data["orders"].combine_chunks().to_numpy(zero_copy_only=False),
                    ddof=1,
                )[0, 1],
            },
        )}
    return aggr_by_variant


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
    assert aggr.count == COUNT
    assert aggr.mean("x") == MEANS["x"]
    assert aggr.mean("y") == MEANS["y"]
    assert aggr.var("x") == VARS["x"]
    assert aggr.mean("y") == MEANS["y"]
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
    correct_aggr_by_variant: dict[int, tea_tasting.aggr.Aggregate],
) -> None:
    combined_aggr = correct_aggr_by_variant[0] + correct_aggr_by_variant[1]
    assert combined_aggr.count == pytest.approx(correct_aggr.count)
    assert combined_aggr.means == pytest.approx(correct_aggr.means)
    assert combined_aggr.vars == pytest.approx(correct_aggr.vars)
    assert combined_aggr.covs == pytest.approx(correct_aggr.covs)


def test_aggregates_mapping() -> None:
    aggregate = tea_tasting.aggr.Aggregate(count=1)
    aggrs = tea_tasting.aggr.Aggregates({("x",): aggregate})

    assert len(aggrs) == 1
    assert list(aggrs) == [("x",)]
    assert aggrs[("x",)] is aggregate
