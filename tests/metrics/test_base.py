from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple
import unittest.mock

import pyarrow as pa
import pyarrow.compute as pc
import pytest

import tea_tasting.aggr
import tea_tasting.data
import tea_tasting.datasets
import tea_tasting.metrics.base


if TYPE_CHECKING:
    from collections.abc import Hashable
    from typing import Any, Literal


@pytest.fixture
def data_arrow() -> pa.Table:
    return tea_tasting.datasets.make_users_data(n_users=100, rng=42)

@pytest.fixture
def aggr_spec() -> tea_tasting.aggr.AggrSpec:
    return tea_tasting.aggr.AggrSpec(
        mean_cols=("sessions", "orders"),
        var_cols=("orders", "revenue"),
        cov_cols=(("sessions", "revenue"),),
    )

@pytest.fixture
def cols() -> tuple[str, ...]:
    return ("sessions", "orders", "revenue")

@pytest.fixture
def correct_aggrs_by_variant(
    data_arrow: pa.Table,
    aggr_spec: tea_tasting.aggr.AggrSpec,
) -> dict[Hashable, tea_tasting.aggr.Aggregates]:
    return tea_tasting.data.read_aggregates(
        data_arrow,
        aggr_specs=tea_tasting.aggr.AggrSpecs(aggr_spec),
        variant="variant",
    )

@pytest.fixture
def correct_aggr_by_variant(
    correct_aggrs_by_variant: dict[Hashable, tea_tasting.aggr.Aggregates],
    aggr_spec: tea_tasting.aggr.AggrSpec,
) -> dict[Hashable, tea_tasting.aggr.Aggregate]:
    return {
        variant: aggrs[aggr_spec.all_cols]
        for variant, aggrs in correct_aggrs_by_variant.items()
    }

@pytest.fixture
def correct_aggrs(
    data_arrow: pa.Table,
    aggr_spec: tea_tasting.aggr.AggrSpec,
) -> tea_tasting.aggr.Aggregates:
    return tea_tasting.data.read_aggregates(
        data_arrow,
        aggr_specs=tea_tasting.aggr.AggrSpecs(aggr_spec),
    )

@pytest.fixture
def correct_aggr(
    correct_aggrs: tea_tasting.aggr.Aggregates,
    aggr_spec: tea_tasting.aggr.AggrSpec,
) -> tea_tasting.aggr.Aggregate:
    return correct_aggrs[aggr_spec.all_cols]

@pytest.fixture
def correct_gran(
    data_arrow: pa.Table,
    cols: tuple[str, ...],
) -> dict[Hashable, pa.Table]:
    variant_col = data_arrow["variant"]
    table = data_arrow.select(cols)
    return {
        var: table.filter(pc.equal(variant_col, pa.scalar(var)))
        for var in variant_col.unique().to_pylist()
    }

@pytest.fixture
def aggr_metric(
    aggr_spec: tea_tasting.aggr.AggrSpec,
) -> tea_tasting.metrics.base.MetricBaseAggregated[dict[str, object]]:
    class AggrMetric(tea_tasting.metrics.base.MetricBaseAggregated[dict[str, object]]):
        @property
        def aggr_spec(self) -> tea_tasting.aggr.AggrSpec:
            return aggr_spec

        def analyze_aggregates(
            self,
            control: tea_tasting.aggr.Aggregate,  # noqa: ARG002
            treatment: tea_tasting.aggr.Aggregate,  # noqa: ARG002
        ) -> dict[str, object]:
            return {}

    return AggrMetric()

@pytest.fixture
def aggr_power(
    aggr_spec: tea_tasting.aggr.AggrSpec,
) -> tea_tasting.metrics.base.PowerBaseAggregated[
    tea_tasting.metrics.base.MetricPowerResults[dict[str, object]]
]:
    class AggrPower(
        tea_tasting.metrics.base.PowerBaseAggregated[
            tea_tasting.metrics.base.MetricPowerResults[dict[str, object]]
        ],
    ):
        @property
        def aggr_spec(self) -> tea_tasting.aggr.AggrSpec:
            return aggr_spec

        def solve_power_from_aggregates(
            self,
            data: tea_tasting.aggr.Aggregate,  # noqa: ARG002
            parameter: Literal[  # noqa: ARG002
                "power",
                "effect_size",
                "rel_effect_size",
                "n_obs",
            ] = "power",
        ) -> tea_tasting.metrics.base.MetricPowerResults[dict[str, object]]:
            return tea_tasting.metrics.base.MetricPowerResults()
    return AggrPower()

@pytest.fixture
def gran_metric(
    cols: tuple[str, ...],
) -> tea_tasting.metrics.base.MetricBaseGranular[dict[str, object]]:
    class GranMetric(tea_tasting.metrics.base.MetricBaseGranular[dict[str, object]]):
        @property
        def cols(self) -> tuple[str, ...]:
            return cols

        def analyze_granular(
            self,
            control: pa.Table,  # noqa: ARG002
            treatment: pa.Table,  # noqa: ARG002
        ) -> dict[str, object]:
            return {}

    return GranMetric()


def test_metric_power_results_to_dicts() -> None:
    result0 = {
        "power": 0.8,
        "effect_size": 1,
        "rel_effect_size": 0.05,
        "n_obs": 10_000,
    }
    result1 = {
        "power": 0.9,
        "effect_size": 2,
        "rel_effect_size": 0.1,
        "n_obs": 20_000,
    }

    results = tea_tasting.metrics.base.MetricPowerResults[dict[str, float | int]](
        [result0, result1])
    assert results.to_dicts() == (result0, result1)

    class PowerResult(NamedTuple):
        power: float
        effect_size: float
        rel_effect_size: float
        n_obs: float
    results = tea_tasting.metrics.base.MetricPowerResults[PowerResult]([
        PowerResult(**result0),
        PowerResult(**result1),
    ])
    assert results.to_dicts() == (result0, result1)


def test_metric_base_aggregated_analyze_frame(
    aggr_metric: tea_tasting.metrics.base.MetricBaseAggregated[dict[str, object]],
    data_arrow: pa.Table,
    correct_aggr_by_variant: dict[Hashable, tea_tasting.aggr.Aggregate],
) -> None:
    aggr_metric.analyze_aggregates = unittest.mock.MagicMock()
    aggr_metric.analyze(data_arrow, control=0, treatment=1, variant="variant")
    aggr_metric.analyze_aggregates.assert_called_once()
    kwargs = aggr_metric.analyze_aggregates.call_args.kwargs
    _compare_aggrs(kwargs["control"], correct_aggr_by_variant[0])
    _compare_aggrs(kwargs["treatment"], correct_aggr_by_variant[1])

def test_metric_base_aggregated_analyze_aggr_mapping(
    aggr_metric: tea_tasting.metrics.base.MetricBaseAggregated[dict[str, object]],
    correct_aggrs_by_variant: dict[Hashable, tea_tasting.aggr.Aggregates],
    correct_aggr_by_variant: dict[Hashable, tea_tasting.aggr.Aggregate],
) -> None:
    aggr_metric.analyze_aggregates = unittest.mock.MagicMock()
    aggr_metric.analyze(
        MappingProxyType(correct_aggrs_by_variant), control=0, treatment=1,
    )
    aggr_metric.analyze_aggregates.assert_called_once()
    kwargs = aggr_metric.analyze_aggregates.call_args.kwargs
    _compare_aggrs(kwargs["control"], correct_aggr_by_variant[0])
    _compare_aggrs(kwargs["treatment"], correct_aggr_by_variant[1])

def test_metric_base_aggregated_requires_variant(
    data_arrow: pa.Table,
    aggr_spec: tea_tasting.aggr.AggrSpec,
) -> None:
    class AggrMetric(tea_tasting.metrics.base.MetricBaseAggregated[dict[str, object]]):
        @property
        def aggr_spec(self) -> tea_tasting.aggr.AggrSpec:
            return aggr_spec

        def analyze_aggregates(
            self,
            control: tea_tasting.aggr.Aggregate,  # noqa: ARG002
            treatment: tea_tasting.aggr.Aggregate,  # noqa: ARG002
        ) -> dict[str, object]:
            return {}

    with pytest.raises(ValueError, match="variant"):
        AggrMetric().analyze(data_arrow, control=0, treatment=1)


def test_power_base_aggregated_analyze_frame(
    aggr_power: tea_tasting.metrics.base.PowerBaseAggregated[Any],
    data_arrow: pa.Table,
    correct_aggr: tea_tasting.aggr.Aggregate,
) -> None:
    aggr_power.solve_power_from_aggregates = unittest.mock.MagicMock()
    aggr_power.solve_power(data_arrow, "effect_size")
    aggr_power.solve_power_from_aggregates.assert_called_once()
    kwargs = aggr_power.solve_power_from_aggregates.call_args.kwargs
    _compare_aggrs(kwargs["data"], correct_aggr)
    assert kwargs["parameter"] == "effect_size"

def test_power_base_aggregated_analyze_aggr(
    aggr_power: tea_tasting.metrics.base.PowerBaseAggregated[Any],
    correct_aggrs: tea_tasting.aggr.Aggregates,
    correct_aggr: tea_tasting.aggr.Aggregate,
) -> None:
    aggr_power.solve_power_from_aggregates = unittest.mock.MagicMock()
    aggr_power.solve_power(correct_aggrs, "rel_effect_size")
    aggr_power.solve_power_from_aggregates.assert_called_once()
    kwargs = aggr_power.solve_power_from_aggregates.call_args.kwargs
    _compare_aggrs(kwargs["data"], correct_aggr)
    assert kwargs["parameter"] == "rel_effect_size"


def test_metric_base_granular_frame(
    gran_metric: tea_tasting.metrics.base.MetricBaseGranular[dict[str, object]],
    data_arrow: pa.Table,
    correct_gran: dict[Hashable, pa.Table],
) -> None:
    gran_metric.analyze_granular = unittest.mock.MagicMock()
    gran_metric.analyze(data_arrow, control=0, treatment=1, variant="variant")
    gran_metric.analyze_granular.assert_called_once()
    kwargs = gran_metric.analyze_granular.call_args.kwargs
    assert kwargs["control"].equals(correct_gran[0])
    assert kwargs["treatment"].equals(correct_gran[1])

def test_metric_base_granular_mapping(
    gran_metric: tea_tasting.metrics.base.MetricBaseGranular[dict[str, object]],
    correct_gran: dict[Hashable, pa.Table],
) -> None:
    gran_metric.analyze_granular = unittest.mock.MagicMock()
    gran_metric.analyze(MappingProxyType(correct_gran), control=0, treatment=1)
    gran_metric.analyze_granular.assert_called_once()
    kwargs = gran_metric.analyze_granular.call_args.kwargs
    assert kwargs["control"].equals(correct_gran[0])
    assert kwargs["treatment"].equals(correct_gran[1])

def test_metric_base_granular_requires_variant(
    gran_metric: tea_tasting.metrics.base.MetricBaseGranular[dict[str, object]],
    data_arrow: pa.Table,
) -> None:
    with pytest.raises(ValueError, match="variant"):
        gran_metric.analyze(data_arrow, control=0, treatment=1)


def _compare_aggrs(
    left: tea_tasting.aggr.Aggregate,
    right: tea_tasting.aggr.Aggregate,
) -> None:
    assert left.count == right.count
    assert left.means == pytest.approx(right.means)
    assert left.vars == pytest.approx(right.vars)
    assert left.covs == pytest.approx(right.covs)
