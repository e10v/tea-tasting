from __future__ import annotations

from typing import TYPE_CHECKING
import unittest.mock

import pytest

import tea_tasting.aggr
import tea_tasting.config
import tea_tasting.data
import tea_tasting.datasets
import tea_tasting.metrics.base
import tea_tasting.metrics.mean


if TYPE_CHECKING:
    from collections.abc import Hashable

    import pyarrow as pa


@pytest.fixture
def data_arrow() -> pa.Table:
    return tea_tasting.datasets.make_users_data(n_users=100, covariates=True, rng=42)

@pytest.fixture
def power_data_arrow() -> pa.Table:
    return tea_tasting.datasets.make_users_data(
        n_users=100, covariates=True, rng=42,
        sessions_uplift=0, orders_uplift=0, revenue_uplift=0,
    )

@pytest.fixture
def aggrs_by_variant(
    data_arrow: pa.Table,
) -> dict[Hashable, tea_tasting.aggr.Aggregates]:
    metric_specs = (
        tea_tasting.metrics.mean.RatioOfMeans("orders").aggr_spec,
        tea_tasting.metrics.mean.RatioOfMeans("orders", "sessions").aggr_spec,
        tea_tasting.metrics.mean.RatioOfMeans(
            "orders",
            "sessions",
            "orders_covariate",
            "sessions_covariate",
        ).aggr_spec,
        tea_tasting.metrics.mean.RatioOfMeans(
            "orders",
            numer_covariate="orders_covariate",
        ).aggr_spec,
    )
    return tea_tasting.data.read_aggregates(
        data_arrow,
        aggr_specs=tea_tasting.aggr.AggrSpecs(*metric_specs),
        variant="variant",
    )

@pytest.fixture
def power_aggrs(power_data_arrow: pa.Table) -> tea_tasting.aggr.Aggregates:
    metric_specs = (
        tea_tasting.metrics.mean.RatioOfMeans("orders").aggr_spec,
        tea_tasting.metrics.mean.RatioOfMeans("orders", "sessions").aggr_spec,
        tea_tasting.metrics.mean.RatioOfMeans(
            "orders",
            numer_covariate="orders_covariate",
        ).aggr_spec,
    )
    return tea_tasting.data.read_aggregates(
        power_data_arrow,
        aggr_specs=tea_tasting.aggr.AggrSpecs(*metric_specs),
    )


def test_ratio_of_means_init_default() -> None:
    metric = tea_tasting.metrics.mean.RatioOfMeans("a")
    assert metric.numer == "a"
    assert metric.denom is None
    assert metric.numer_covariate is None
    assert metric.denom_covariate is None
    assert metric.alternative == tea_tasting.config.get_config("alternative")
    assert metric.confidence_level == tea_tasting.config.get_config("confidence_level")
    assert metric.equal_var == tea_tasting.config.get_config("equal_var")
    assert metric.use_t == tea_tasting.config.get_config("use_t")
    assert metric.alpha == tea_tasting.config.get_config("alpha")
    assert metric.ratio == tea_tasting.config.get_config("ratio")
    assert metric.power == tea_tasting.config.get_config("power")
    assert metric.effect_size is None
    assert metric.rel_effect_size is None
    assert metric.n_obs is None

def test_ratio_of_means_init_custom() -> None:
    metric = tea_tasting.metrics.mean.RatioOfMeans(
        numer="a",
        denom="b",
        numer_covariate="c",
        denom_covariate="d",
        alternative="greater",
        confidence_level=0.9,
        equal_var=True,
        use_t=False,
        alpha=0.1,
        ratio=0.5,
        power=0.75,
        rel_effect_size=0.08,
        n_obs=(5_000, 10_000),
    )
    assert metric.numer == "a"
    assert metric.denom == "b"
    assert metric.numer_covariate == "c"
    assert metric.denom_covariate == "d"
    assert metric.alternative == "greater"
    assert metric.confidence_level == 0.9
    assert metric.equal_var is True
    assert metric.use_t is False
    assert metric.alpha == 0.1
    assert metric.ratio == 0.5
    assert metric.power == 0.75
    assert metric.effect_size is None
    assert metric.rel_effect_size == 0.08
    assert metric.n_obs == (5_000, 10_000)
    metric = tea_tasting.metrics.mean.RatioOfMeans("a", effect_size=(1, 0.2))
    assert metric.effect_size == (1, 0.2)

def test_ratio_of_means_init_config() -> None:
    with tea_tasting.config.config_context(
        alternative="greater",
        confidence_level=0.9,
        equal_var=True,
        use_t=False,
        alpha=0.1,
        ratio=0.5,
        power=0.75,
        n_obs=(5_000, 10_000),
    ):
        metric = tea_tasting.metrics.mean.RatioOfMeans("a")
    assert metric.alternative == "greater"
    assert metric.confidence_level == 0.9
    assert metric.equal_var is True
    assert metric.use_t is False
    assert metric.alpha == 0.1
    assert metric.ratio == 0.5
    assert metric.power == 0.75
    assert metric.n_obs == (5_000, 10_000)


def test_ratio_of_means_aggr_spec() -> None:
    metric = tea_tasting.metrics.mean.RatioOfMeans(
        numer="a",
        denom="b",
        numer_covariate="c",
    )
    aggr_spec = metric.aggr_spec
    assert isinstance(aggr_spec, tea_tasting.aggr.AggrSpec)
    assert aggr_spec.all_cols == ("a", "b", "c")
    assert set(aggr_spec.mean_cols) == {"a", "b", "c"}
    assert len(aggr_spec.mean_cols) == 3
    assert set(aggr_spec.var_cols) == {"a", "b", "c"}
    assert len(aggr_spec.var_cols) == 3
    assert len(aggr_spec.cov_cols) == 3
    assert set(aggr_spec.cov_cols) == {("a", "b"), ("a", "c"), ("b", "c")}


def test_ratio_of_means_analyze_frame(data_arrow: pa.Table) -> None:
    metric = tea_tasting.metrics.mean.RatioOfMeans(
        numer="orders",
        denom="sessions",
    )
    result = metric.analyze(data_arrow, 0, 1, variant="variant")
    assert isinstance(result, tea_tasting.metrics.mean.MeanResult)

def test_ratio_of_means_analyze_basic(
    aggrs_by_variant: dict[Hashable, tea_tasting.aggr.Aggregates],
) -> None:
    metric = tea_tasting.metrics.mean.RatioOfMeans(numer="orders")
    result = metric.analyze(aggrs_by_variant, 0, 1)
    assert isinstance(result, tea_tasting.metrics.mean.MeanResult)
    assert result.control == pytest.approx(0.5660377358490566)
    assert result.treatment == pytest.approx(0.3829787234042553)
    assert result.effect_size == pytest.approx(-0.18305901244480127)
    assert result.effect_size_ci_lower == pytest.approx(-0.5004359360326984)
    assert result.effect_size_ci_upper == pytest.approx(0.13431791114309583)
    assert result.rel_effect_size == pytest.approx(-0.32340425531914896)
    assert result.rel_effect_size_ci_lower == pytest.approx(-0.6593351111187646)
    assert result.rel_effect_size_ci_upper == pytest.approx(0.34378920945924096)
    assert result.pvalue == pytest.approx(0.2551230546709908)
    assert result.statistic == pytest.approx(-1.1447678040118034)

def test_ratio_of_means_analyze_ratio_greater_equal_var(
    aggrs_by_variant: dict[Hashable, tea_tasting.aggr.Aggregates],
) -> None:
    metric = tea_tasting.metrics.mean.RatioOfMeans(
        numer="orders",
        denom="sessions",
        alternative="greater",
        equal_var=True,
    )
    result = metric.analyze(aggrs_by_variant, 0, 1)
    assert isinstance(result, tea_tasting.metrics.mean.MeanResult)
    assert result.control == pytest.approx(0.2857142857142857)
    assert result.treatment == pytest.approx(0.20224719101123595)
    assert result.effect_size == pytest.approx(-0.08346709470304975)
    assert result.effect_size_ci_lower == pytest.approx(-0.21187246704082818)
    assert result.effect_size_ci_upper == float("inf")
    assert result.rel_effect_size == pytest.approx(-0.2921348314606741)
    assert result.rel_effect_size_ci_lower == pytest.approx(-0.593832421017105)
    assert result.rel_effect_size_ci_upper == float("inf")
    assert result.pvalue == pytest.approx(0.8584716347525132)
    assert result.statistic == pytest.approx(-1.0794048813446926)

def test_ratio_of_means_analyze_ratio_less_use_norm(
    aggrs_by_variant: dict[Hashable, tea_tasting.aggr.Aggregates],
) -> None:
    metric = tea_tasting.metrics.mean.RatioOfMeans(
        numer="orders",
        denom="sessions",
        numer_covariate="orders_covariate",
        denom_covariate="sessions_covariate",
        alternative="less",
        use_t=False,
    )
    result = metric.analyze(aggrs_by_variant, 0, 1)
    assert isinstance(result, tea_tasting.metrics.mean.MeanResult)
    assert result.control == pytest.approx(0.25572348175909004)
    assert result.treatment == pytest.approx(0.23549786496156158)
    assert result.effect_size == pytest.approx(-0.020225616797528462)
    assert result.effect_size_ci_lower == float("-inf")
    assert result.effect_size_ci_upper == pytest.approx(0.07287939184944564)
    assert result.rel_effect_size == pytest.approx(-0.07909174651619377)
    assert result.rel_effect_size_ci_lower == float("-inf")
    assert result.rel_effect_size_ci_upper == pytest.approx(0.34578466493619153)
    assert result.pvalue == pytest.approx(0.3604265417728255)
    assert result.statistic == pytest.approx(-0.3573188986307722)


def test_ratio_of_means_solve_power_frame(power_data_arrow: pa.Table) -> None:
    metric = tea_tasting.metrics.mean.RatioOfMeans(
        numer="orders",
        denom="sessions",
        rel_effect_size=0.1,
    )
    results = metric.solve_power(power_data_arrow, "power")
    assert isinstance(results, tea_tasting.metrics.base.MetricPowerResults)
    assert len(results) == 1
    result = results[0]
    assert result.power > 0
    assert result.power < 1
    assert result.rel_effect_size == 0.1

def test_ratio_of_means_solve_power_power(
    power_aggrs: tea_tasting.aggr.Aggregates,
) -> None:
    metric = tea_tasting.metrics.mean.RatioOfMeans(
        numer="orders",
        alternative="greater",
        rel_effect_size=0.1,
        n_obs=10_000,
    )
    results = metric.solve_power(power_aggrs, "power")
    assert isinstance(results, tea_tasting.metrics.base.MetricPowerResults)
    assert len(results) == 1
    result = results[0]
    assert result.power == pytest.approx(0.895653144822902)
    assert result.effect_size == pytest.approx(
        0.1 * power_aggrs[("orders",)].mean("orders"),
    )
    assert result.rel_effect_size == 0.1
    assert result.n_obs == 10_000

def test_ratio_of_means_solve_power_effect_size(
    power_aggrs: tea_tasting.aggr.Aggregates,
) -> None:
    metric = tea_tasting.metrics.mean.RatioOfMeans(
        numer="orders",
        alternative="less",
        n_obs=10_000,
    )
    results = metric.solve_power(power_aggrs, "effect_size")
    assert isinstance(results, tea_tasting.metrics.base.MetricPowerResults)
    assert len(results) == 1
    result = results[0]
    assert result.power == 0.8
    assert result.effect_size == pytest.approx(-0.04027000268908317)
    assert result.rel_effect_size == pytest.approx(-0.08568085678528335)
    assert result.n_obs == 10_000

def test_ratio_of_means_solve_power_rel_effect_size(
    power_aggrs: tea_tasting.aggr.Aggregates,
) -> None:
    metric = tea_tasting.metrics.mean.RatioOfMeans(numer="orders", n_obs=10_000)
    results = metric.solve_power(power_aggrs, "rel_effect_size")
    assert isinstance(results, tea_tasting.metrics.base.MetricPowerResults)
    assert len(results) == 1
    result = results[0]
    assert result.power == 0.8
    assert result.effect_size == pytest.approx(0.04537464375458489)
    assert result.rel_effect_size == pytest.approx(0.09654179522252104)
    assert result.n_obs == 10_000

def test_ratio_of_means_solve_power_n_obs(
    power_aggrs: tea_tasting.aggr.Aggregates,
) -> None:
    metric = tea_tasting.metrics.mean.RatioOfMeans(numer="orders", effect_size=0.05)
    results = metric.solve_power(power_aggrs, "n_obs")
    assert isinstance(results, tea_tasting.metrics.base.MetricPowerResults)
    assert len(results) == 1
    result = results[0]
    assert result.power == 0.8
    assert result.effect_size == 0.05
    assert result.rel_effect_size == pytest.approx(
        0.05 / power_aggrs[("orders",)].mean("orders"),
    )
    assert result.n_obs == 8236

def test_ratio_of_means_solve_power_multi(
    power_aggrs: tea_tasting.aggr.Aggregates,
) -> None:
    metric = tea_tasting.metrics.mean.RatioOfMeans(
        numer="orders",
        rel_effect_size=(0.05, 0.1),
        n_obs=(5_000, 10_000),
    )
    results = metric.solve_power(power_aggrs, "power")
    assert isinstance(results, tea_tasting.metrics.base.MetricPowerResults)
    assert len(results) == 4

def test_ratio_of_means_solve_power_raises_effect_size(
    power_aggrs: tea_tasting.aggr.Aggregates,
) -> None:
    metric = tea_tasting.metrics.mean.RatioOfMeans(numer="orders")
    with pytest.raises(ValueError, match="One of them should be defined"):
        metric.solve_power(power_aggrs, "power")
    with pytest.raises(ValueError, match="Only one of them should be defined"):
        tea_tasting.metrics.mean.RatioOfMeans(
            numer="orders",
            effect_size=0.05,
            rel_effect_size=0.1,
        )

def test_ratio_of_means_solve_power_raises_max_iter(
    power_aggrs: tea_tasting.aggr.Aggregates,
) -> None:
    metric = tea_tasting.metrics.mean.RatioOfMeans(numer="orders", rel_effect_size=0.01)
    with (
        unittest.mock.patch("tea_tasting.metrics.mean.MAX_ITER", 1),
        pytest.raises(RuntimeError, match="Maximum number of iterations"),
    ):
        metric.solve_power(power_aggrs, "n_obs")


def test_mean_analyze(
    aggrs_by_variant: dict[Hashable, tea_tasting.aggr.Aggregates],
) -> None:
    metric = tea_tasting.metrics.mean.Mean(
        "orders",
        covariate="orders_covariate",
        alternative="greater",
        confidence_level=0.9,
        equal_var=True,
        use_t=False,
    )
    ratio_metric = tea_tasting.metrics.mean.RatioOfMeans(
        "orders",
        numer_covariate="orders_covariate",
        alternative="greater",
        confidence_level=0.9,
        equal_var=True,
        use_t=False,
    )
    assert metric.analyze(aggrs_by_variant, 0, 1) == ratio_metric.analyze(
        aggrs_by_variant, 0, 1,
    )

def test_mean_analyze_aggregates_equal_sample_variances() -> None:
    control = tea_tasting.aggr.Aggregate(count=900, means={"x": 10}, vars={"x": 4})
    treatment = tea_tasting.aggr.Aggregate(count=100, means={"x": 11}, vars={"x": 4})
    pooled = tea_tasting.metrics.mean.Mean("x", equal_var=True, use_t=False)
    unpooled = tea_tasting.metrics.mean.Mean("x", equal_var=False, use_t=False)
    result = pooled.analyze_aggregates(control, treatment)
    expected = unpooled.analyze_aggregates(control, treatment)
    assert result.rel_effect_size_ci_lower == pytest.approx(
        expected.rel_effect_size_ci_lower,
    )
    assert result.rel_effect_size_ci_upper == pytest.approx(
        expected.rel_effect_size_ci_upper,
    )


def test_mean_solve_power(power_aggrs: tea_tasting.aggr.Aggregates) -> None:
    metric = tea_tasting.metrics.mean.Mean(
        "orders",
        covariate="orders_covariate",
        alternative="greater",
        confidence_level=0.9,
        equal_var=True,
        use_t=False,
        rel_effect_size=0.1,
    )
    ratio_metric = tea_tasting.metrics.mean.RatioOfMeans(
        "orders",
        numer_covariate="orders_covariate",
        alternative="greater",
        confidence_level=0.9,
        equal_var=True,
        use_t=False,
        rel_effect_size=0.1,
    )
    assert metric.solve_power(power_aggrs, "power") ==  ratio_metric.solve_power(
        power_aggrs, "power")
