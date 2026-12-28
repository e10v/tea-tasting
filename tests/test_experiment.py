from __future__ import annotations

import concurrent.futures
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple, Self, TypedDict

import pyarrow as pa
import pyarrow.compute as pc
import pytest

import tea_tasting.aggr
import tea_tasting.config
import tea_tasting.data
import tea_tasting.datasets
import tea_tasting.experiment
import tea_tasting.metrics
import tea_tasting.utils
from tests.backends._helpers import _track_fetches


if TYPE_CHECKING:
    from collections.abc import Callable, Hashable
    from typing import Any, Literal

    import numpy as np


pytest_plugins = ("tests.fixtures",)


class _MetricResultTuple(NamedTuple):
    control: float
    treatment: float
    effect_size: float


class _MetricResultDict(TypedDict):
    control: float
    treatment: float
    effect_size: float


class _PowerResult(NamedTuple):
    power: float
    effect_size: float
    rel_effect_size: float
    n_obs: float


class _Metric(
    tea_tasting.metrics.MetricBase[_MetricResultTuple],
    tea_tasting.metrics.PowerBase[tea_tasting.metrics.MetricPowerResults[_PowerResult]],
):
    def __init__(self, column: str) -> None:
        self.column = column

    def analyze(
        self,
        data: tea_tasting.data.Table | tea_tasting.data.AggregatesByVariant,
        control: Hashable,
        treatment: Hashable,
        variant: str,
    ) -> _MetricResultTuple:
        spec = tea_tasting.aggr.AggrSpec(mean_cols=(self.column,))
        aggrs_by_variant = tea_tasting.data.read_aggregates(
            data, tea_tasting.aggr.AggrSpecs(spec), variant=variant,
        )
        contr_mean = aggrs_by_variant[control][spec.all_cols].mean(self.column)
        treat_mean = aggrs_by_variant[treatment][spec.all_cols].mean(self.column)
        return _MetricResultTuple(
            control=contr_mean,
            treatment=treat_mean,
            effect_size=treat_mean - contr_mean,
        )

    def solve_power(
        self,
        data: tea_tasting.data.Table,  # noqa: ARG002
        parameter: Literal[  # noqa: ARG002
            "power", "effect_size", "rel_effect_size", "n_obs"] = "rel_effect_size",
    ) -> tea_tasting.metrics.MetricPowerResults[_PowerResult]:
        return tea_tasting.metrics.MetricPowerResults((
            _PowerResult(power=0.8, effect_size=1, rel_effect_size=0.05, n_obs=10_000),
            _PowerResult(power=0.9, effect_size=2, rel_effect_size=0.1, n_obs=20_000),
        ))


class _MetricAggregated(
    tea_tasting.metrics.MetricBaseAggregated[_MetricResultTuple],
    tea_tasting.metrics.PowerBaseAggregated[
        tea_tasting.metrics.MetricPowerResults[dict[str, object]]],
):
    def __init__(self, column: str) -> None:
        self.column = column

    @property
    def aggr_spec(self) -> tea_tasting.aggr.AggrSpec:
        return tea_tasting.aggr.AggrSpec(mean_cols=(self.column,))

    def analyze_aggregates(
        self,
        control: tea_tasting.aggr.Aggregate,
        treatment: tea_tasting.aggr.Aggregate,
    ) -> _MetricResultTuple:
        contr_mean = control.mean(self.column)
        treat_mean = treatment.mean(self.column)
        return _MetricResultTuple(
            control=contr_mean,
            treatment=treat_mean,
            effect_size=treat_mean - contr_mean,
        )

    def solve_power_from_aggregates(
        self,
        data: tea_tasting.aggr.Aggregate,  # noqa: ARG002
        parameter: Literal[  # noqa: ARG002
            "power", "effect_size", "rel_effect_size", "n_obs"] = "rel_effect_size",
    ) -> tea_tasting.metrics.MetricPowerResults[dict[str, Any]]:
        return tea_tasting.metrics.MetricPowerResults((
            {"power": 0.8, "effect_size": 1, "rel_effect_size": 0.05, "n_obs": 10_000},
            {"power": 0.9, "effect_size": 2, "rel_effect_size": 0.1, "n_obs": 20_000},
        ))


class _MetricGranular(tea_tasting.metrics.MetricBaseGranular[_MetricResultDict]):
    def __init__(self, column: str) -> None:
        self.column = column

    @property
    def cols(self) -> tuple[str, ...]:
        return (self.column,)

    def analyze_granular(
        self,
        control: pa.Table,
        treatment: pa.Table,
    ) -> _MetricResultDict:
        contr_mean = pc.mean(control[self.column]).as_py()
        treat_mean = pc.mean(treatment[self.column]).as_py()
        return _MetricResultDict(
            control=contr_mean,
            treatment=treat_mean,
            effect_size=treat_mean - contr_mean,
        )


class ExperimentWithSimulationResults(tea_tasting.experiment.Experiment):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.simulation_results: list[tea_tasting.experiment.ExperimentResult] = []
        self.data: list[pa.Table] = []
        super().__init__(*args, **kwargs)

    def analyze(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> tea_tasting.experiment.ExperimentResult:  # ty:ignore[incompatible-method-override]
        self.data.append(args[0])
        result = super().analyze(*args, **kwargs)
        self.simulation_results.append(result)
        return result


@pytest.fixture
def result() -> tea_tasting.experiment.ExperimentResult:
    return tea_tasting.experiment.ExperimentResult(
        metric_tuple=_MetricResultTuple(10, 11, 1),
        metric_dict=_MetricResultDict(control=20, treatment=22, effect_size=2),
    )

@pytest.fixture
def results(
    result: tea_tasting.experiment.ExperimentResult,
) -> tea_tasting.experiment.ExperimentResults:
    return tea_tasting.experiment.ExperimentResults({
        (0, 1): result,
        (0, 2): tea_tasting.experiment.ExperimentResult(
            metric_tuple=result["metric_tuple"],
            metric_dict=_MetricResultDict(control=30, treatment=33, effect_size=3),
        ),
    })

@pytest.fixture
def data_arrow_multi(data_arrow: pa.Table) -> pa.Table:
    data2 = data_arrow.filter(pc.equal(data_arrow["variant"], pa.scalar(1)))
    return pa.concat_tables((
        data_arrow,
        data2.set_column(
            data_arrow.schema.get_field_index("variant"),
            "variant",
            pa.array([2] * data2.num_rows),
        ),
    ))

@pytest.fixture
def data_with_nulls() -> pa.Table:
    return pa.table({
        "variant": [0, 0, 1, 1],
        "sessions": [1, 3, 5, None],
        "orders": [None, 1, 2, 4],
    })

@pytest.fixture
def aggrs_by_variant(data_arrow: pa.Table) -> tea_tasting.data.AggregatesByVariant:
    return _read_aggrs_by_variant(data_arrow)

@pytest.fixture
def metrics() -> dict[str, tea_tasting.metrics.MetricBase[Any]]:
    return {
        "avg_sessions": _Metric("sessions"),
        "avg_orders": _MetricAggregated("orders"),
        "avg_revenue": _MetricGranular("revenue"),
    }

@pytest.fixture
def experiment(
    metrics: dict[str, tea_tasting.metrics.MetricBase[Any]],
) -> tea_tasting.experiment.Experiment:
    return tea_tasting.experiment.Experiment(metrics)

@pytest.fixture
def ref_result(
    data_arrow: pa.Table,
    metrics: dict[str, tea_tasting.metrics.MetricBase[Any]],
) -> tea_tasting.experiment.ExperimentResult:
    return tea_tasting.experiment.ExperimentResult({
        name: metric.analyze(data_arrow, 0, 1, "variant")
        for name, metric in metrics.items()
    })

@pytest.fixture
def aggregated_experiment() -> tea_tasting.experiment.Experiment:
    return tea_tasting.experiment.Experiment(
        avg_sessions=_MetricAggregated("sessions"),
        avg_orders=_MetricAggregated("orders"),
    )

@pytest.fixture
def aggregated_result(
    ref_result: tea_tasting.experiment.ExperimentResult,
) -> tea_tasting.experiment.ExperimentResult:
    return tea_tasting.experiment.ExperimentResult(
        avg_sessions=ref_result["avg_sessions"],
        avg_orders=ref_result["avg_orders"],
    )

@pytest.fixture
def simulation_metrics() -> dict[str, tea_tasting.metrics.MetricBase[Any]]:
    return {
        "avg_sessions": _MetricAggregated("sessions"),
        "avg_orders": _MetricGranular("orders"),
        "avg_revenue": _Metric("revenue"),
    }

@pytest.fixture
def simulation_experiment(
    simulation_metrics: dict[str, tea_tasting.metrics.MetricBase[Any]],
) -> tea_tasting.experiment.Experiment:
    return tea_tasting.experiment.Experiment(simulation_metrics)


def test_experiment_result_read_only() -> None:
    metrics = {"x": {"control": 1.0}}
    result = tea_tasting.experiment.ExperimentResult(metrics)
    metrics.clear()
    assert result["x"] == {"control": 1.0}
    with pytest.raises(TypeError):
        result["x"] = {"control": 2.0}  # ty: ignore[invalid-assignment]

def test_experiment_result_to_dicts(
    result: tea_tasting.experiment.ExperimentResult,
) -> None:
    assert result.to_dicts() == (
        {"metric": "metric_tuple", "control": 10, "treatment": 11, "effect_size": 1},
        {"metric": "metric_dict", "control": 20, "treatment": 22, "effect_size": 2},
    )

def test_experiment_result_to_arrow_mixed_metrics() -> None:
    result = tea_tasting.experiment.ExperimentResult(
        conversion={"effect_size": 0.01},
        revenue={"effect_size": 2.0, "effect_size_ci_lower": 0.5},
    )
    assert result.to_arrow()["effect_size_ci_lower"].to_pylist() == [None, 0.5]


def test_experiment_results_to_dicts(
    results: tea_tasting.experiment.ExperimentResults,
) -> None:
    assert results.to_dicts() == (
        {
            "variants": "(0, 1)",
            "metric": "metric_tuple",
            "control": 10,
            "treatment": 11,
            "effect_size": 1,
        },
        {
            "variants": "(0, 1)",
            "metric": "metric_dict",
            "control": 20,
            "treatment": 22,
            "effect_size": 2,
        },
        {
            "variants": "(0, 2)",
            "metric": "metric_tuple",
            "control": 10,
            "treatment": 11,
            "effect_size": 1,
        },
        {
            "variants": "(0, 2)",
            "metric": "metric_dict",
            "control": 30,
            "treatment": 33,
            "effect_size": 3,
        },
    )


def test_simulation_results_to_dicts(
    results: tea_tasting.experiment.ExperimentResults,
) -> None:
    simulations = tea_tasting.experiment.SimulationResults(results.values())
    rows = simulations.to_dicts()
    assert simulations.to_dicts() is rows
    assert rows == (
        {
            "metric": "metric_tuple",
            "control": 10,
            "treatment": 11,
            "effect_size": 1,
        },
        {
            "metric": "metric_dict",
            "control": 20,
            "treatment": 22,
            "effect_size": 2,
        },
        {
            "metric": "metric_tuple",
            "control": 10,
            "treatment": 11,
            "effect_size": 1,
        },
        {
            "metric": "metric_dict",
            "control": 30,
            "treatment": 33,
            "effect_size": 3,
        },
    )

def test_simulation_results_with_defaults(
    results: tea_tasting.experiment.ExperimentResults,
) -> None:
    simulations = tea_tasting.experiment.SimulationResults(results.values())
    original = str(simulations)
    updated = simulations.with_keys(["metric"])
    assert updated == tuple(results.values())
    assert str(updated) == simulations.to_string(keys=("metric",))
    assert str(updated) != original


def test_experiment_power_result_to_dicts() -> None:
    raw_results = (
        {"power": 0.8, "effect_size": 1, "rel_effect_size": 0.05, "n_obs": 20_000},
        {"power": 0.9, "effect_size": 1, "rel_effect_size": 0.05, "n_obs": 10_000},
        {"power": 0.8, "effect_size": 2, "rel_effect_size": 0.1, "n_obs": 10_000},
        {"power": 0.9, "effect_size": 2, "rel_effect_size": 0.1, "n_obs": 20_000},
    )
    result = tea_tasting.experiment.ExperimentPowerResult({
        "metric_dict": tea_tasting.metrics.MetricPowerResults[dict[str, float | int]](
            raw_results[0:2]),
        "metric_tuple": tea_tasting.metrics.MetricPowerResults[_PowerResult]([
            _PowerResult(**raw_results[2]),
            _PowerResult(**raw_results[3]),
        ]),
    })
    assert isinstance(result, tea_tasting.utils.DictsReprMixin)
    assert result.default_keys == (
        "metric", "power", "effect_size", "rel_effect_size", "n_obs")
    assert result.to_dicts() == (
        {"metric": "metric_dict", "power": 0.8, "effect_size": 1,
            "rel_effect_size": 0.05, "n_obs": 20_000},
        {"metric": "metric_dict", "power": 0.9, "effect_size": 1,
            "rel_effect_size": 0.05, "n_obs": 10_000},
        {"metric": "metric_tuple", "power": 0.8, "effect_size": 2,
            "rel_effect_size": 0.1, "n_obs": 10_000},
        {"metric": "metric_tuple", "power": 0.9, "effect_size": 2,
            "rel_effect_size": 0.1, "n_obs": 20_000},
    )


def test_experiment_init_default(
    metrics: dict[str, tea_tasting.metrics.MetricBase[Any]],
) -> None:
    experiment = tea_tasting.experiment.Experiment(metrics)
    assert experiment.metrics == metrics
    assert experiment.variant == "variant"

def test_experiment_init_kwargs(
    metrics: dict[str, tea_tasting.metrics.MetricBase[Any]],
) -> None:
    experiment = tea_tasting.experiment.Experiment(**metrics)  # ty: ignore[invalid-argument-type]
    assert experiment.metrics == metrics
    assert experiment.variant == "variant"

def test_experiment_init_custom(
    metrics: dict[str, tea_tasting.metrics.MetricBase[Any]],
) -> None:
    experiment = tea_tasting.experiment.Experiment(metrics, "group")
    assert experiment.metrics == metrics
    assert experiment.variant == "group"

def test_experiment_analyze_default(
    experiment: tea_tasting.experiment.Experiment,
    data: tea_tasting.data.Table,
    ref_result: tea_tasting.experiment.ExperimentResult,
) -> None:
    assert experiment.analyze(data) == ref_result

def test_experiment_analyze_base(
    data: tea_tasting.data.Table,
    ref_result: tea_tasting.experiment.ExperimentResult,
) -> None:
    experiment = tea_tasting.experiment.Experiment({
        "avg_sessions": _Metric("sessions"),
    })
    assert experiment.analyze(data) == tea_tasting.experiment.ExperimentResult(
        avg_sessions=ref_result["avg_sessions"])

def test_experiment_analyze_aggr(
    data: tea_tasting.data.Table,
    ref_result: tea_tasting.experiment.ExperimentResult,
) -> None:
    experiment = tea_tasting.experiment.Experiment({
        "avg_orders": _MetricAggregated("orders"),
    })
    assert experiment.analyze(data) == tea_tasting.experiment.ExperimentResult(
        avg_orders=ref_result["avg_orders"])

def test_experiment_analyze_aggr_nulls(
    aggregated_experiment: tea_tasting.experiment.Experiment,
    data_with_nulls: pa.Table,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _track_fetches("narwhals_arrow", monkeypatch)
    result = aggregated_experiment.analyze(data_with_nulls, aggr_nulls="complete_cases")
    assert len(calls) == 1
    assert result["avg_sessions"] == _MetricResultTuple(2, 5, 3)
    assert result["avg_orders"] == _MetricResultTuple(1, 3, 2)

def test_experiment_analyze_gran(
    data: tea_tasting.data.Table,
    ref_result: tea_tasting.experiment.ExperimentResult,
) -> None:
    experiment = tea_tasting.experiment.Experiment({
        "avg_revenue": _MetricGranular("revenue"),
    })
    assert experiment.analyze(data) == tea_tasting.experiment.ExperimentResult(
        avg_revenue=ref_result["avg_revenue"])

def test_experiment_analyze_all_pairs(
    experiment: tea_tasting.experiment.Experiment,
    data_arrow_multi: pa.Table,
    ref_result: tea_tasting.experiment.ExperimentResult,
) -> None:
    results = experiment.analyze(data_arrow_multi, all_variants=True)
    assert set(results) == {(0, 1), (0, 2), (1, 2)}
    assert results[0, 1] == ref_result
    assert results[0, 2] == ref_result

def test_experiment_analyze_two_treatments(
    experiment: tea_tasting.experiment.Experiment,
    data_arrow_multi: pa.Table,
    ref_result: tea_tasting.experiment.ExperimentResult,
) -> None:
    results = experiment.analyze(data_arrow_multi, control=0, all_variants=True)
    assert results == tea_tasting.experiment.ExperimentResults({
        (0, 1): ref_result,
        (0, 2): ref_result,
    })

def test_experiment_analyze_aggregated_mapping(
    aggregated_experiment: tea_tasting.experiment.Experiment,
    aggrs_by_variant: tea_tasting.data.AggregatesByVariant,
    aggregated_result: tea_tasting.experiment.ExperimentResult,
) -> None:
    data = MappingProxyType(aggrs_by_variant)
    assert aggregated_experiment.analyze(data) == aggregated_result

def test_experiment_analyze_aggregated_data_all_pairs(
    aggregated_experiment: tea_tasting.experiment.Experiment,
    data_arrow_multi: pa.Table,
    aggregated_result: tea_tasting.experiment.ExperimentResult,
) -> None:
    data = _read_aggrs_by_variant(data_arrow_multi)
    results = aggregated_experiment.analyze(data, control=0, all_variants=True)
    assert results == tea_tasting.experiment.ExperimentResults({
        (0, 1): aggregated_result,
        (0, 2): aggregated_result,
    })

def test_experiment_analyze_all_pairs_raises(
    experiment: tea_tasting.experiment.Experiment,
    data_arrow_multi: pa.Table,
) -> None:
    with pytest.raises(ValueError, match="all_variants"):
        experiment.analyze(data_arrow_multi)

def test_experiment_analyze_aggregated_data_raises_for_non_aggregated_metric(
    aggrs_by_variant: tea_tasting.data.AggregatesByVariant,
) -> None:
    experiment = tea_tasting.experiment.Experiment({
        "avg_sessions": _Metric("sessions"),
        "avg_orders": _MetricAggregated("orders"),
    })
    with pytest.raises(TypeError, match="not based on aggregated statistics"):
        experiment.analyze(aggrs_by_variant)

def test_experiment_analyze_aggregated_data_raises_for_granular_metric(
    aggrs_by_variant: tea_tasting.data.AggregatesByVariant,
) -> None:
    experiment = tea_tasting.experiment.Experiment({
        "avg_orders": _MetricAggregated("orders"),
        "avg_revenue": _MetricGranular("revenue"),
    })
    with pytest.raises(TypeError, match="not based on aggregated statistics"):
        experiment.analyze(aggrs_by_variant)


def test_experiment_solve_power(data_arrow: pa.Table) -> None:
    experiment = tea_tasting.experiment.Experiment(
        metric=_Metric("sessions"),
        metric_aggr=_MetricAggregated("orders"),
    )
    result = experiment.solve_power(data_arrow)
    assert result == tea_tasting.experiment.ExperimentPowerResult({
        "metric": tea_tasting.metrics.MetricPowerResults((
            _PowerResult(power=0.8, effect_size=1, rel_effect_size=0.05, n_obs=10_000),
            _PowerResult(power=0.9, effect_size=2, rel_effect_size=0.1, n_obs=20_000),
        )),
        "metric_aggr": tea_tasting.metrics.MetricPowerResults((
            {"power": 0.8, "effect_size": 1, "rel_effect_size": 0.05, "n_obs": 10_000},
            {"power": 0.9, "effect_size": 2, "rel_effect_size": 0.1, "n_obs": 20_000},
        )),
    })

def test_experiment_solve_power_aggr_nulls(
    aggregated_experiment: tea_tasting.experiment.Experiment,
    data_with_nulls: pa.Table,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _track_fetches("narwhals_arrow", monkeypatch)
    with tea_tasting.config.config_context(aggr_nulls="complete_cases"):
        aggregated_experiment.solve_power(data_with_nulls, aggr_nulls="auto")
    assert len(calls) == 2


def test_experiment_simulate_default(
    data: tea_tasting.data.Table,
    simulation_metrics: dict[str, tea_tasting.metrics.MetricBase[Any]],
) -> None:
    experiment = ExperimentWithSimulationResults(simulation_metrics)
    assert experiment.simulate(data, 10, rng=42) == tuple(experiment.simulation_results)

def test_experiment_simulate_cols(
    data: tea_tasting.data.Table,
    data_arrow: pa.Table,
    simulation_metrics: dict[str, tea_tasting.metrics.MetricBase[Any]],
) -> None:
    for name, columns in (
        ("avg_sessions", {"sessions", "variant"}),
        ("avg_orders", {"orders", "variant"}),
        ("avg_revenue", set(data_arrow.column_names)),
    ):
        experiment = ExperimentWithSimulationResults({name: simulation_metrics[name]})
        experiment.simulate(data, 1, rng=42)
        assert set(experiment.data[0].column_names) == columns

def test_experiment_simulate_treat(
    simulation_experiment: tea_tasting.experiment.Experiment,
) -> None:
    data = tea_tasting.datasets.make_users_data(
        rng=42,
        n_users=1000,
        orders_uplift=0,
        revenue_uplift=0,
    )
    def treat(data: pa.Table) -> pa.Table:
        return (
            data.drop_columns(["orders", "revenue"])
            .append_column("orders", pc.multiply(data["orders"], pa.scalar(1.1)))
            .append_column("revenue", pc.multiply(data["revenue"], pa.scalar(1.1)))
        )
    results = simulation_experiment.simulate(data, 100, rng=42, treat=treat)
    means = (
        results.to_polars()
        .select("metric", "effect_size")
        .group_by("metric").mean()
        .sort("metric")
    )
    assert means.item(2, "effect_size") == pytest.approx(0, abs=0.001)
    assert means.item(0, "effect_size") == pytest.approx(0.05, rel=0.1)
    assert means.item(1, "effect_size") == pytest.approx(0.5, rel=0.1)

def test_experiment_simulate_callable(
    simulation_experiment: tea_tasting.experiment.Experiment,
) -> None:
    tables: list[pa.Table] = []
    def make_data(rng: np.random.Generator) -> pa.Table:
        table = tea_tasting.datasets.make_users_data(rng=rng, n_users=100)
        tables.append(table)
        return table
    results = simulation_experiment.simulate(make_data, 2, rng=42)
    assert len(results) == 2
    assert results == tuple(simulation_experiment.analyze(table) for table in tables)

def test_experiment_simulate_callable_aggregated(
    aggregated_experiment: tea_tasting.experiment.Experiment,
) -> None:
    simulated_aggrs: list[tea_tasting.data.AggregatesByVariant] = []
    def make_data(rng: np.random.Generator) -> tea_tasting.data.AggregatesByVariant:
        table = tea_tasting.datasets.make_users_data(rng=rng, n_users=100)
        aggrs = _read_aggrs_by_variant(table)
        simulated_aggrs.append(aggrs)
        return aggrs
    results = aggregated_experiment.simulate(make_data, 2, rng=42)
    assert len(results) == 2
    assert results == tuple(
        aggregated_experiment.analyze(data) for data in simulated_aggrs)

def test_experiment_simulate_map(
    simulation_experiment: tea_tasting.experiment.Experiment,
    data_arrow: pa.Table,
) -> None:
    with concurrent.futures.ProcessPoolExecutor() as executor:
        results = simulation_experiment.simulate(
            data_arrow, 10, rng=42, map_=executor.map,
        )
    assert results == simulation_experiment.simulate(data_arrow, 10, rng=42)

def test_experiment_simulate_batch_size(
    simulation_experiment: tea_tasting.experiment.Experiment,
    data_arrow: pa.Table,
) -> None:
    results = simulation_experiment.simulate(data_arrow, 10, rng=42, batch_size=4)
    assert results == simulation_experiment.simulate(data_arrow, 10, rng=42)


def test_experiment_simulate_progress(
    simulation_experiment: tea_tasting.experiment.Experiment,
    data_arrow: pa.Table,
) -> None:
    events: list[object] = []

    class ProgressBar:
        def __enter__(self) -> Self:
            events.append("__enter__")
            return self

        def __exit__(self, *args: object) -> None:
            events.append("__exit__")

        def update(self, n: int) -> None:
            events.append(n)

    def progress(*args: object, total: int, **kwargs: object) -> ProgressBar:  # noqa: ARG001
        events.append((args, total))
        return ProgressBar()

    results = simulation_experiment.simulate(
        data_arrow,
        10,
        rng=42,
        batch_size=4,
        progress=progress,
    )
    assert results == simulation_experiment.simulate(data_arrow, 10, rng=42)
    assert events == [((), 10), "__enter__", 4, 4, 2, "__exit__"]


def test_experiment_simulate_progress_tqdm(data_arrow: pa.Table) -> None:
    tqdm = pytest.importorskip("tqdm")
    experiment = tea_tasting.experiment.Experiment({
        "avg_sessions": _MetricAggregated("sessions"),
    })
    results = experiment.simulate(
        data_arrow,
        2,
        rng=42,
        batch_size=2,
        progress=tqdm.tqdm,
    )
    assert results == experiment.simulate(data_arrow, 2, rng=42)

def test_experiment_simulate_progress_marimo(data_arrow: pa.Table) -> None:
    marimo = pytest.importorskip("marimo")
    experiment = tea_tasting.experiment.Experiment({
        "avg_sessions": _MetricAggregated("sessions"),
    })
    results = experiment.simulate(
        data_arrow,
        2,
        rng=42,
        batch_size=2,
        progress=marimo.status.progress_bar,
    )
    assert results == experiment.simulate(data_arrow, 2, rng=42)


def test_experiment_simulate_preserves_sample_columns() -> None:
    class EligibleMetric(_MetricAggregated):
        @property
        def aggr_spec(self) -> tea_tasting.aggr.AggrSpec:
            return tea_tasting.aggr.AggrSpec(
                mean_cols=(self.column,),
                all_cols=(self.column, "eligible"),
            )

    data = pa.table({
        "x": [1.0, 1000.0, 1.0, 1000.0] * 25,
        "eligible": [True, None, False, None] * 25,
        "unused": [0] * 100,
    })
    experiment = ExperimentWithSimulationResults({"mean": EligibleMetric("x")})
    results = experiment.simulate(data, 1, rng=42)

    assert len(results) == 1
    for result, simulated_data in zip(results, experiment.data, strict=True):
        assert set(simulated_data.column_names) == {"x", "eligible", "variant"}
        assert simulated_data["eligible"].equals(data["eligible"])
        assert result["mean"] == _MetricResultTuple(
            control=1.0, treatment=1.0, effect_size=0.0,
        )


@pytest.mark.parametrize(
    ("ratio", "treat", "parameter"),
    [(2, None, "ratio"), (1, lambda data: data, "treat")],
)
def test_experiment_simulate_callable_aggregated_raises(
    aggregated_experiment: tea_tasting.experiment.Experiment,
    aggrs_by_variant: tea_tasting.data.AggregatesByVariant,
    ratio: float,
    treat: Callable[[pa.Table], pa.Table] | None,
    parameter: str,
) -> None:
    with pytest.raises(ValueError, match=f"{parameter} parameter"):
        aggregated_experiment.simulate(
            lambda **_: aggrs_by_variant, 1, rng=42, ratio=ratio, treat=treat,
        )


def _read_aggrs_by_variant(data: pa.Table) -> tea_tasting.data.AggregatesByVariant:
    return tea_tasting.data.read_aggregates(
        data,
        aggr_specs=tea_tasting.aggr.AggrSpecs(
            tea_tasting.aggr.AggrSpec(mean_cols=("sessions",)),
            tea_tasting.aggr.AggrSpec(mean_cols=("orders",)),
        ),
        variant="variant",
    )
