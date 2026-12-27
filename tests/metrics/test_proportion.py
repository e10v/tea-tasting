from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple
import unittest.mock

import pyarrow as pa
import pyarrow.compute as pc
import pytest

import tea_tasting.aggr
import tea_tasting.config
import tea_tasting.data
import tea_tasting.datasets
import tea_tasting.metrics.proportion


if TYPE_CHECKING:
    from collections.abc import Hashable


pytest_plugins = ("tests.fixtures",)


@pytest.fixture
def data_with_order(data_arrow: pa.Table) -> pa.Table:
    return append_has_order(data_arrow)

@pytest.fixture
def aggrs_by_variant(
    data_with_order: pa.Table,
) -> dict[Hashable, tea_tasting.aggr.Aggregates]:
    return tea_tasting.data.read_aggregates(
        data_with_order,
        aggr_specs=tea_tasting.aggr.AggrSpecs(
            tea_tasting.aggr.AggrSpec(mean_cols=("has_order",)),
            tea_tasting.aggr.AggrSpec(all_cols=()),
        ),
        variant="variant",
    )


def test_proportion_init_default() -> None:
    metric = tea_tasting.metrics.proportion.Proportion("a")
    assert metric.column == "a"
    assert metric.method == "auto"
    assert metric.alternative == "two-sided"
    assert metric.correction == tea_tasting.config.get_config("correction")
    assert metric.equal_var is True

def test_proportion_init_custom() -> None:
    metric = tea_tasting.metrics.proportion.Proportion(
        "b",
        method="norm",
        alternative="greater",
        correction=False,
        equal_var=True,
    )
    assert metric.column == "b"
    assert metric.method == "norm"
    assert metric.alternative == "greater"
    assert metric.correction is False
    assert metric.equal_var is True

def test_proportion_init_config() -> None:
    with tea_tasting.config.config_context(
        alternative="less",
        correction=False,
        equal_var=False,
    ):
        metric = tea_tasting.metrics.proportion.Proportion("a")
    assert metric.column == "a"
    assert metric.method == "auto"
    assert metric.alternative == "less"
    assert metric.correction is False
    assert metric.equal_var is True

def test_proportion_init_raises() -> None:
    with pytest.raises(ValueError, match="two-sided"):
        tea_tasting.metrics.proportion.Proportion(
            "a",
            method="log-likelihood",
            alternative="greater",
        )


def test_proportion_aggr_spec() -> None:
    metric = tea_tasting.metrics.proportion.Proportion("a")
    aggr_spec = metric.aggr_spec
    assert aggr_spec.all_cols == ("a",)
    assert aggr_spec.mean_cols == ("a",)
    assert aggr_spec.var_cols == ()
    assert aggr_spec.cov_cols == ()


def test_proportion_analyze_frame(data_with_order: pa.Table) -> None:
    metric = tea_tasting.metrics.proportion.Proportion("has_order")
    result = metric.analyze(data_with_order, 0, 1, variant="variant")
    assert isinstance(result, tea_tasting.metrics.proportion.ProportionResult)


def test_proportion_analyze_auto() -> None:
    metric = tea_tasting.metrics.proportion.Proportion("has_order")
    with unittest.mock.patch("scipy.stats.barnard_exact") as mock:
        mock.return_value = NamedTuple("Result", (("pvalue", float),))(pvalue=0.1)
        data = append_has_order(tea_tasting.datasets.make_users_data(
            rng=42,
            n_users=tea_tasting.metrics.proportion._MAX_EXACT_THRESHOLD - 1,
        ))
        metric.analyze(data, 0, 1, variant="variant")
        mock.assert_called_once()

    data = append_has_order(tea_tasting.datasets.make_users_data(
        rng=42,
        n_users=tea_tasting.metrics.proportion._MAX_EXACT_THRESHOLD,
    ))
    result = metric.analyze(data, 0, 1, variant="variant")
    assert result.pvalue == pytest.approx(0.06929396667512468)


def test_proportion_analyze_barnard(
    aggrs_by_variant: dict[Hashable, tea_tasting.aggr.Aggregates],
) -> None:
    metric = tea_tasting.metrics.proportion.Proportion("has_order", method="barnard")
    result = metric.analyze(aggrs_by_variant, 0, 1, variant="variant")
    assert result.pvalue == pytest.approx(0.530637102766593)

def test_proportion_analyze_barnard_less_pooled(
    aggrs_by_variant: dict[Hashable, tea_tasting.aggr.Aggregates],
) -> None:
    metric = tea_tasting.metrics.proportion.Proportion(
        "has_order", method="barnard", alternative="less", equal_var=True)
    result = metric.analyze(aggrs_by_variant, 0, 1, variant="variant")
    assert result.pvalue == pytest.approx(0.2894571757676508)

def test_proportion_analyze_boschloo(
    aggrs_by_variant: dict[Hashable, tea_tasting.aggr.Aggregates],
) -> None:
    metric = tea_tasting.metrics.proportion.Proportion("has_order", method="boschloo")
    result = metric.analyze(aggrs_by_variant, 0, 1, variant="variant")
    assert result.pvalue == pytest.approx(0.4000169399363184)

def test_proportion_analyze_boschloo_greater(
    aggrs_by_variant: dict[Hashable, tea_tasting.aggr.Aggregates],
) -> None:
    metric = tea_tasting.metrics.proportion.Proportion(
        "has_order", method="boschloo", alternative="greater")
    result = metric.analyze(aggrs_by_variant, 0, 1, variant="variant")
    assert result.pvalue == pytest.approx(0.8249417819623234)

def test_proportion_analyze_fisher(
    aggrs_by_variant: dict[Hashable, tea_tasting.aggr.Aggregates],
) -> None:
    metric = tea_tasting.metrics.proportion.Proportion("has_order", method="fisher")
    result = metric.analyze(aggrs_by_variant, 0, 1, variant="variant")
    assert result.pvalue == pytest.approx(0.3999948918153569)

def test_proportion_analyze_fisher_less(
    aggrs_by_variant: dict[Hashable, tea_tasting.aggr.Aggregates],
) -> None:
    metric = tea_tasting.metrics.proportion.Proportion(
        "has_order", method="fisher", alternative="less")
    result = metric.analyze(aggrs_by_variant, 0, 1, variant="variant")
    assert result.pvalue == pytest.approx(0.2546303652212273)

def test_proportion_analyze_log_likelihood(
    aggrs_by_variant: dict[Hashable, tea_tasting.aggr.Aggregates],
) -> None:
    metric = tea_tasting.metrics.proportion.Proportion(
        "has_order", method="log-likelihood")
    result = metric.analyze(aggrs_by_variant, 0, 1, variant="variant")
    assert result.pvalue == pytest.approx(0.5076294534617167)

def test_proportion_analyze_log_likelihood_no_corr(
    aggrs_by_variant: dict[Hashable, tea_tasting.aggr.Aggregates],
) -> None:
    metric = tea_tasting.metrics.proportion.Proportion(
        "has_order", method="log-likelihood", correction=False)
    result = metric.analyze(aggrs_by_variant, 0, 1, variant="variant")
    assert result.pvalue == pytest.approx(0.37976268998844287)

def test_proportion_analyze_pearson(
    aggrs_by_variant: dict[Hashable, tea_tasting.aggr.Aggregates],
) -> None:
    metric = tea_tasting.metrics.proportion.Proportion("has_order", method="pearson")
    result = metric.analyze(aggrs_by_variant, 0, 1, variant="variant")
    assert result.pvalue == pytest.approx(0.5083165530405195)

def test_proportion_analyze_pearson_zero_margin() -> None:
    metric = tea_tasting.metrics.proportion.Proportion("has_order", method="pearson")
    data = {
        variant: tea_tasting.aggr.Aggregates({
            ("has_order",): tea_tasting.aggr.Aggregate(
                count=10,
                means={"has_order": 0},
            ),
        })
        for variant in (0, 1)
    }
    result = metric.analyze(data, 0, 1, variant="variant")  # ty:ignore[no-matching-overload]
    assert math.isnan(result.pvalue)

def test_proportion_analyze_norm(
    aggrs_by_variant: dict[Hashable, tea_tasting.aggr.Aggregates],
) -> None:
    metric = tea_tasting.metrics.proportion.Proportion("has_order", method="norm")
    result = metric.analyze(aggrs_by_variant, 0, 1, variant="variant")
    assert result._asdict() == pytest.approx({
        "control": 0.3584905660377358,
        "treatment": 0.2765957446808511,
        "effect_size": -0.08189482135688475,
        "rel_effect_size": -0.22844344904815217,
        "pvalue": 0.5083165530405196,
    })

def test_proportion_analyze_norm_unpooled(
    aggrs_by_variant: dict[Hashable, tea_tasting.aggr.Aggregates],
) -> None:
    metric = tea_tasting.metrics.proportion.Proportion(
        "has_order", method="norm", equal_var=False)
    result = metric.analyze(aggrs_by_variant, 0, 1, variant="variant")
    assert result.pvalue == pytest.approx(0.5049066155125612)

def test_proportion_analyze_norm_greater(
    aggrs_by_variant: dict[Hashable, tea_tasting.aggr.Aggregates],
) -> None:
    metric = tea_tasting.metrics.proportion.Proportion(
        "has_order", method="norm", alternative="greater")
    result = metric.analyze(aggrs_by_variant, 1, 0, variant="variant")
    assert result.pvalue == pytest.approx(0.2541582765202598)

def test_proportion_analyze_norm_less(
    aggrs_by_variant: dict[Hashable, tea_tasting.aggr.Aggregates],
) -> None:
    metric = tea_tasting.metrics.proportion.Proportion(
        "has_order", method="norm", alternative="less")
    result = metric.analyze(aggrs_by_variant, 0, 1, variant="variant")
    assert result.pvalue == pytest.approx(0.2541582765202598)

def test_proportion_analyze_norm_no_corr(
    aggrs_by_variant: dict[Hashable, tea_tasting.aggr.Aggregates],
) -> None:
    metric = tea_tasting.metrics.proportion.Proportion(
        "has_order", method="norm", correction=False)
    result = metric.analyze(aggrs_by_variant, 0, 1, variant="variant")
    assert result.pvalue == pytest.approx(0.3809096823118986)


def test_sample_ratio_init_default() -> None:
    metric = tea_tasting.metrics.proportion.SampleRatio()
    assert metric.ratio == 1
    assert metric.method == "auto"
    assert metric.correction == tea_tasting.config.get_config("correction")

def test_sample_ratio_init_custom() -> None:
    metric = tea_tasting.metrics.proportion.SampleRatio(
        {0: 0.5, 1: 0.5},
        method="norm",
        correction=False,
    )
    assert metric.ratio == {0: 0.5, 1: 0.5}
    assert metric.method == "norm"
    assert metric.correction is False

def test_sample_ratio_init_config() -> None:
    with tea_tasting.config.config_context(correction=False):
        metric = tea_tasting.metrics.proportion.SampleRatio()
    assert metric.correction is False


def test_sample_ratio_aggr_spec() -> None:
    metric = tea_tasting.metrics.proportion.SampleRatio()
    aggr_spec = metric.aggr_spec
    assert aggr_spec.all_cols == ()
    assert aggr_spec.mean_cols == ()
    assert aggr_spec.var_cols == ()
    assert aggr_spec.cov_cols == ()


def test_sample_ratio_analyze_frame(data_arrow: pa.Table) -> None:
    metric = tea_tasting.metrics.proportion.SampleRatio()
    result = metric.analyze(data_arrow, 0, 1, variant="variant")
    assert isinstance(result, tea_tasting.metrics.proportion.SampleRatioResult)

def test_sample_ratio_analyze_auto() -> None:
    metric = tea_tasting.metrics.proportion.SampleRatio()
    with unittest.mock.patch("scipy.stats.binomtest") as mock:
        mock.return_value = NamedTuple("Result", (("pvalue", float),))(pvalue=0.1)
        data = tea_tasting.datasets.make_users_data(
            rng=42,
            n_users=tea_tasting.metrics.proportion._MAX_EXACT_THRESHOLD - 1,
        )
        metric.analyze(data, 0, 1, variant="variant")
        mock.assert_called_once()
    with unittest.mock.patch("scipy.stats.norm.sf") as mock:
        mock.return_value = 0.1
        data = tea_tasting.datasets.make_users_data(
            rng=42,
            n_users=tea_tasting.metrics.proportion._MAX_EXACT_THRESHOLD,
        )
        metric.analyze(data, 0, 1, variant="variant")
        mock.assert_called_once()

def test_sample_ratio_analyze_binom(
    aggrs_by_variant: dict[Hashable, tea_tasting.aggr.Aggregates],
) -> None:
    metric = tea_tasting.metrics.proportion.SampleRatio(method="binom")
    result = metric.analyze(aggrs_by_variant, 0, 1, variant="variant")
    assert result.control == 53
    assert result.treatment == 47
    assert result.pvalue == pytest.approx(0.6172994135892521)

def test_sample_ratio_analyze_norm_corr(
    aggrs_by_variant: dict[Hashable, tea_tasting.aggr.Aggregates],
) -> None:
    metric = tea_tasting.metrics.proportion.SampleRatio(method="norm", correction=True)
    result = metric.analyze(aggrs_by_variant, 0, 1, variant="variant")
    assert result.control == 53
    assert result.treatment == 47
    assert result.pvalue == pytest.approx(0.6170750774519738)

def test_sample_ratio_analyze_norm_no_corr(
    aggrs_by_variant: dict[Hashable, tea_tasting.aggr.Aggregates],
) -> None:
    metric = tea_tasting.metrics.proportion.SampleRatio(method="norm", correction=False)
    result = metric.analyze(aggrs_by_variant, 0, 1, variant="variant")
    assert result.control == 53
    assert result.treatment == 47
    assert result.pvalue == pytest.approx(0.5485062355001472)

def test_sample_ratio_analyze_frame_requires_variant(data_arrow: pa.Table) -> None:
    metric = tea_tasting.metrics.proportion.SampleRatio()
    with pytest.raises(ValueError, match="variant"):
        metric.analyze(data_arrow, 0, 1)


def test_sample_ratio_analyze_aggregates(
    aggrs_by_variant: dict[Hashable, tea_tasting.aggr.Aggregates],
) -> None:
    metric = tea_tasting.metrics.proportion.SampleRatio()
    with pytest.raises(NotImplementedError):
        metric.analyze_aggregates(aggrs_by_variant[0][()], aggrs_by_variant[1][()])


def append_has_order(data: pa.Table) -> pa.Table:
    return data.append_column(
        "has_order",
        pc.greater(data["orders"], 0).cast(pa.int64()),
    )
