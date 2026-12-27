from __future__ import annotations

import builtins
from types import MappingProxyType
from typing import TYPE_CHECKING

import narwhals as nw
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest
import sqlglot

import tea_tasting.aggr
import tea_tasting.backends
import tea_tasting.config
import tea_tasting.data
from tests._helpers import _compare_aggrs
from tests.backends._helpers import (
    _assert_aggr,
    _assert_no_sample_conditions,
    _make_adapter,
    _row_filters,
    _sample_data,
    _sample_specs,
    _track_fetches,
)


if TYPE_CHECKING:
    from collections.abc import Hashable
    from types import ModuleType
    from typing import Literal


pytest_plugins = ("tests.fixtures",)


class FakeTable(tea_tasting.backends.BaseTable):
    def __init__(self, data: pa.Table) -> None:
        self.data = data

    def drop_nulls(self, *cols: str) -> FakeTable:
        data = self.data
        for col in cols:
            data = data.filter(pc.is_valid(data[col]))
        return FakeTable(data)

    def select(self, *cols: str) -> pa.Table:
        return self.data.select(cols) if len(cols) > 0 else self.data

    def select_col_unique(self, col: str) -> list[Hashable]:
        return self.data[col].unique().to_pylist()

    def group_by(self, by: str) -> FakeTableGroupBy:
        return FakeTableGroupBy(self.data, by)

    def aggregate(
        self,
        aggr_specs: tea_tasting.aggr.AggrSpecs,
    ) -> tea_tasting.aggr.Aggregates:
        return tea_tasting.backends.NarwhalsFrame(self.data).aggregate(aggr_specs)


class FakeTableGroupBy(tea_tasting.backends.BaseTableGroupBy):
    def __init__(self, data: pa.Table, group_col: str) -> None:
        self.data = data
        self.group_col = group_col

    def aggregate(
        self,
        aggr_specs: tea_tasting.aggr.AggrSpecs,
    ) -> dict[Hashable, tea_tasting.aggr.Aggregates]:
        return tea_tasting.backends.NarwhalsFrame(self.data).group_by(
            self.group_col,
        ).aggregate(aggr_specs)


class CountingFakeTable(FakeTable):
    def __init__(self, data: pa.Table) -> None:
        super().__init__(data)
        self.aggregate_calls: list[tea_tasting.aggr.AggrSpecs] = []

    def aggregate(
        self,
        aggr_specs: tea_tasting.aggr.AggrSpecs,
    ) -> tea_tasting.aggr.Aggregates:
        self.aggregate_calls.append(aggr_specs)
        return super().aggregate(aggr_specs)


@pytest.fixture
def aggr_specs(
    aggr_spec: tea_tasting.aggr.AggrSpec,
) -> tea_tasting.aggr.AggrSpecs:
    return tea_tasting.aggr.AggrSpecs(aggr_spec)


def test_read_aggregates_no_groups(
    data: tea_tasting.data.Table,
    aggr_spec: tea_tasting.aggr.AggrSpec,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    correct_aggr: tea_tasting.aggr.Aggregate,
) -> None:
    aggrs = tea_tasting.data.read_aggregates(data, aggr_specs=aggr_specs)
    _compare_aggrs(aggrs[aggr_spec.all_cols], correct_aggr)

def test_read_aggregates_groups(
    data: tea_tasting.data.Table,
    aggr_spec: tea_tasting.aggr.AggrSpec,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    correct_aggr_by_variant: dict[Hashable, tea_tasting.aggr.Aggregate],
) -> None:
    aggrs_by_variant = tea_tasting.data.read_aggregates(
        data,
        aggr_specs=aggr_specs,
        variant="variant",
    )
    _compare_aggrs(aggrs_by_variant[0][aggr_spec.all_cols], correct_aggr_by_variant[0])
    _compare_aggrs(aggrs_by_variant[1][aggr_spec.all_cols], correct_aggr_by_variant[1])

def test_read_aggregates_accepts_precomputed() -> None:
    aggrs = tea_tasting.aggr.Aggregates({(): tea_tasting.aggr.Aggregate(count=1)})
    specs = tea_tasting.aggr.AggrSpecs(tea_tasting.aggr.AggrSpec(all_cols=()))
    assert tea_tasting.data.read_aggregates(aggrs, specs) is aggrs
    with pytest.raises(ValueError, match="variant"):
        tea_tasting.data.read_aggregates(aggrs, specs, variant="variant")  # ty: ignore[no-matching-overload]

def test_read_aggregates_accepts_precomputed_mapping(
    aggr_spec: tea_tasting.aggr.AggrSpec,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    correct_aggr_by_variant: dict[Hashable, tea_tasting.aggr.Aggregate],
) -> None:
    aggrs_mapping = MappingProxyType({
        variant: tea_tasting.aggr.Aggregates({aggr_spec.all_cols: aggregate})
        for variant, aggregate in correct_aggr_by_variant.items()
    })
    aggrs_by_variant = tea_tasting.data.read_aggregates(
        aggrs_mapping,
        aggr_specs=aggr_specs,
        variant="variant",
    )
    assert aggrs_by_variant is aggrs_mapping

def test_read_aggregates_custom_backend(data_arrow: pa.Table) -> None:
    spec = tea_tasting.aggr.AggrSpec(
        mean_cols=("sessions", "orders"),
        var_cols=("sessions",),
    )
    aggrs = tea_tasting.data.read_aggregates(
        FakeTable(data_arrow), tea_tasting.aggr.AggrSpecs(spec),
    )
    _assert_aggr(aggrs[spec.all_cols], data_arrow, spec)

def test_read_aggregates_empty_specs(data_arrow: pa.Table) -> None:
    aggrs = tea_tasting.data.read_aggregates(
        data_arrow, tea_tasting.aggr.AggrSpecs(), aggr_nulls="complete_cases",
    )
    assert not aggrs


@pytest.mark.parametrize("aggr_nulls", ["auto", "complete_cases"])
def test_read_aggregates_uses_complete_cases_per_sample(
    aggr_nulls: Literal["auto", "complete_cases"],
) -> None:
    data = pa.table({
        "variant": [0, 0, 0, 1, 1],
        "a": [1.0, 3.0, None, 10.0, None],
        "b": [2.0, None, 6.0, None, None],
    })
    specs = tea_tasting.aggr.AggrSpecs(
        tea_tasting.aggr.AggrSpec(mean_cols=("a",)),
        tea_tasting.aggr.AggrSpec(
            mean_cols=("a", "b"),
            var_cols=("a", "b"),
            cov_cols=(("a", "b"),),
        ),
    )

    result = tea_tasting.data.read_aggregates(
        data, specs, variant="variant", aggr_nulls=aggr_nulls,
    )

    assert result[0][("a",)].count == 2
    assert result[0][("a",)].mean("a") == 2
    assert result[0][("a", "b")].count == 1
    assert result[0][("a", "b")].mean("a") == 1
    assert result[1][("a",)].count == 1
    empty = result[1][("a", "b")]
    assert empty.count == 0
    assert all(np.isnan(value) for value in empty.means.values())
    assert all(np.isnan(value) for value in empty.vars.values())
    assert all(np.isnan(value) for value in empty.covs.values())

    ungrouped = tea_tasting.data.read_aggregates(data, specs, aggr_nulls=aggr_nulls)
    assert ungrouped[("a",)].count == 3
    assert ungrouped[("a",)].vars == {}
    assert ungrouped[("a",)].covs == {}
    assert ungrouped[("a", "b")].count == 1


@pytest.mark.parametrize("backend", ["ibis", "narwhals", "sql"])
@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(tea_tasting.aggr.AggrSpec(all_cols=("a",)), id="count-only"),
        pytest.param(
            tea_tasting.aggr.AggrSpec(mean_cols=("a",), var_cols=("a",)), id="moments",
        ),
    ],
)
def test_read_aggregates_preserves_empty_and_null_groups(
    backend: str,
    spec: tea_tasting.aggr.AggrSpec,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = pa.table({"segment": [None, 0, 1], "a": [1.0, None, None]})
    adapter = _make_adapter(backend, data)
    calls = _track_fetches(backend, monkeypatch)

    aggrs_by_variant = tea_tasting.data.read_aggregates(
        adapter, tea_tasting.aggr.AggrSpecs(spec), variant="segment",
    )

    assert len(calls) == 1
    assert set(aggrs_by_variant) == {None, 0, 1}
    for variant, aggrs in aggrs_by_variant.items():
        mask = (
            pc.is_null(data["segment"])
            if variant is None else pc.equal(data["segment"], variant)
        )
        _assert_aggr(aggrs[spec.all_cols], data.filter(mask), spec)


@pytest.mark.parametrize("backend", ["ibis", "narwhals", "sql"])
def test_read_aggregates_single_count_only_sample(
    backend: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = pa.table({"a": [1.0, None, None]})
    adapter = _make_adapter(backend, data)
    spec = tea_tasting.aggr.AggrSpec(all_cols=("a",))
    queries: list[sqlglot.exp.Expr] = []
    _track_fetches(backend, monkeypatch, queries=queries)
    aggrs = tea_tasting.data.read_aggregates(adapter, tea_tasting.aggr.AggrSpecs(spec))
    assert len(queries) == 1
    assert not _row_filters(queries[0])
    _assert_aggr(aggrs[spec.all_cols], data, spec)


def test_read_aggregates_fetches_once_when_all_samples_are_complete() -> None:
    table = CountingFakeTable(pa.table({
        "a": [1.0, 3.0, 5.0],
        "b": [2.0, 4.0, 6.0],
    }))
    specs = tea_tasting.aggr.AggrSpecs(
        tea_tasting.aggr.AggrSpec(mean_cols=("a",)),
        tea_tasting.aggr.AggrSpec(mean_cols=("a", "b")),
    )

    tea_tasting.data.read_aggregates(table, specs)

    assert len(table.aggregate_calls) == 1
    assert set(table.aggregate_calls[0]) == {(), ("a",), ("a", "b")}


def test_read_aggregates_fetches_twice_for_all_incomplete_samples() -> None:
    table = CountingFakeTable(pa.table({
        "a": [1.0, 3.0, None, 7.0],
        "b": [2.0, None, 6.0, 8.0],
    }))
    specs = tea_tasting.aggr.AggrSpecs(
        tea_tasting.aggr.AggrSpec(mean_cols=("a",)),
        tea_tasting.aggr.AggrSpec(mean_cols=("a", "b")),
    )

    tea_tasting.data.read_aggregates(table, specs)

    assert len(table.aggregate_calls) == 2
    assert set(table.aggregate_calls[1]) == {("a",), ("a", "b")}


def test_read_aggregates_aggr_nulls_config(
    data_arrow: pa.Table,
    aggr_spec: tea_tasting.aggr.AggrSpec,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    correct_aggr: tea_tasting.aggr.Aggregate,
) -> None:
    table = CountingFakeTable(data_arrow)
    with tea_tasting.config.config_context(aggr_nulls="assume_no_nulls"):
        aggrs = tea_tasting.data.read_aggregates(table, aggr_specs)
    assert len(table.aggregate_calls) == 1
    assert set(table.aggregate_calls[0]) == {()}
    _compare_aggrs(aggrs[aggr_spec.all_cols], correct_aggr)


@pytest.mark.parametrize("backend", ["ibis", "narwhals", "sql"])
@pytest.mark.parametrize("nullable", [False, True])
def test_read_aggregates_assume_no_nulls(
    backend: str,
    nullable: bool,  # noqa: FBT001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _sample_data(nullable=nullable)
    adapter = _make_adapter(backend, data)
    specs = tea_tasting.aggr.AggrSpecs(
        tea_tasting.aggr.AggrSpec(),
        tea_tasting.aggr.AggrSpec(mean_cols=("a",)),
        tea_tasting.aggr.AggrSpec(var_cols=("b",), cov_cols=(("a", "b"),)),
    )
    queries: list[sqlglot.exp.Expr] = []
    _track_fetches(backend, monkeypatch, queries=queries)

    grouped = tea_tasting.data.read_aggregates(
        adapter, specs, variant="segment", aggr_nulls="assume_no_nulls",
    )

    assert len(queries) == 1
    _assert_no_sample_conditions(queries[0])
    assert not list(queries[0].find_all(sqlglot.exp.Is))
    assert set(grouped) == {0, 1}
    for group, aggrs in grouped.items():
        group_data = data.filter(pc.equal(data["segment"], group))
        for key, spec in specs.items():
            if nullable:
                assert aggrs[key].count == group_data.num_rows
            else:
                _assert_aggr(aggrs[key], group_data, spec)


@pytest.mark.parametrize("backend", ["ibis", "narwhals", "sql"])
@pytest.mark.parametrize("native", [True, False])
def test_read_aggregates_filters_single_recomputed_sample(
    backend: str,
    native: bool,  # noqa: FBT001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _sample_data(nullable=True)
    adapter = _make_adapter(backend, data, has_var=native, has_cov=native)
    specs = _sample_specs(((), ("a", "b")), nullable=True)
    queries: list[sqlglot.exp.Expr] = []
    calls = _track_fetches(backend, monkeypatch, queries=queries)

    aggrs_by_variant = tea_tasting.data.read_aggregates(
        adapter, specs, variant="segment",
    )

    assert len(calls) == len(queries) == 2
    assert not _row_filters(queries[0])
    assert _row_filters(queries[1])
    _assert_no_sample_conditions(queries[1])
    for query in queries:
        assert not list(query.find_all(sqlglot.exp.Union))
    assert set(aggrs_by_variant) == {0, 1}
    for variant, aggrs in aggrs_by_variant.items():
        group_data = data.filter(pc.equal(data["segment"], variant))
        _assert_aggr(aggrs[("a", "b")], group_data, specs[("a", "b")])


@pytest.mark.parametrize("backend", ["ibis", "narwhals", "sql"])
@pytest.mark.parametrize("nullable", [False, True])
def test_read_aggregates_batches_recomputation(
    backend: str,
    nullable: bool,  # noqa: FBT001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _sample_data(nullable=nullable)
    adapter = _make_adapter(backend, data)
    specs = _sample_specs(((), ("a",), ("a", "b")), nullable=nullable)
    queries: list[sqlglot.exp.Expr] = []
    calls = _track_fetches(backend, monkeypatch, queries=queries)

    aggrs_by_variant = tea_tasting.data.read_aggregates(
        adapter, specs, variant="segment",
    )

    assert len(calls) == len(queries) == (2 if nullable else 1)
    for query in queries:
        assert not _row_filters(query)
        assert not list(query.find_all(sqlglot.exp.Union))
    assert set(aggrs_by_variant) == {0, 1}
    for variant, aggrs in aggrs_by_variant.items():
        assert set(aggrs) == set(specs)
        group_data = data.filter(pc.equal(data["segment"], variant))
        for key, spec in specs.items():
            _assert_aggr(aggrs[key], group_data, spec)


def test_read_granular_no_groups(
    data: tea_tasting.data.Table,
    cols: tuple[str, ...],
    data_arrow: pa.Table,
) -> None:
    gran = tea_tasting.data.read_granular(data, cols=cols)
    assert gran.equals(data_arrow.select(cols))

def test_read_granular_groups(
    data: tea_tasting.data.Table,
    cols: tuple[str, ...],
    correct_gran: dict[Hashable, pa.Table],
) -> None:
    gran = tea_tasting.data.read_granular(
        data,
        cols=cols,
        variant="variant",
    )
    assert gran[0].equals(correct_gran[0])
    assert gran[1].equals(correct_gran[1])

def test_read_granular_mapping(
    cols: tuple[str, ...],
    correct_gran: dict[Hashable, pa.Table],
) -> None:
    gran_mapping = MappingProxyType(correct_gran)
    gran = tea_tasting.data.read_granular(
        gran_mapping,
        cols=cols,
        variant="variant",
    )
    assert gran is gran_mapping

def test_read_granular_narwhals_frame(data_arrow: pa.Table) -> None:
    assert tea_tasting.data.read_granular(
        nw.from_native(data_arrow),
        ("sessions",),
    ).equals(data_arrow.select(("sessions",)))

def test_read_granular_custom_backend(data_arrow: pa.Table) -> None:
    gran = tea_tasting.data.read_granular(
        FakeTable(data_arrow),
        cols=("sessions",),
        variant="variant",
    )
    assert set(gran) == {0, 1}
    assert gran[0].column_names == ["sessions"]
    assert gran[1].column_names == ["sessions"]

def test_read_granular_without_ibis(
    monkeypatch: pytest.MonkeyPatch,
    data_arrow: pa.Table,
) -> None:
    def import_without_ibis(
        name: str,
        globals_: dict[str, object] | None = None,
        locals_: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> ModuleType:
        if name == "ibis" or name.startswith("ibis."):
            raise ModuleNotFoundError("No module named 'ibis'", name="ibis")
        return real_import(name, globals_, locals_, fromlist, level)
    real_import = builtins.__import__
    monkeypatch.setattr(builtins, "__import__", import_without_ibis)
    assert tea_tasting.data.read_granular(data_arrow, ("sessions",)).equals(
        data_arrow.select(("sessions",)),
    )

def test_read_granular_missing_ibis_dependency(
    monkeypatch: pytest.MonkeyPatch,
    data_arrow: pa.Table,
) -> None:
    def import_with_missing_dependency(
        name: str,
        globals_: dict[str, object] | None = None,
        locals_: dict[str, object] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> ModuleType:
        if name == "ibis" or name.startswith("ibis."):
            raise ModuleNotFoundError("No module named 'missing'", name="missing")
        return real_import(name, globals_, locals_, fromlist, level)
    real_import = builtins.__import__
    monkeypatch.setattr(builtins, "__import__", import_with_missing_dependency)
    with pytest.raises(ModuleNotFoundError):
        tea_tasting.data.read_granular(data_arrow)


def test_read_variants_custom_backend(data_arrow: pa.Table) -> None:
    assert set(tea_tasting.data.read_variants(FakeTable(data_arrow), "variant")) == {
        0,
        1,
    }
