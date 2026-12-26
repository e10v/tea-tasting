from __future__ import annotations

import ibis
import pyarrow as pa
import pyarrow.compute as pc
import pytest
import sqlglot

import tea_tasting.aggr
import tea_tasting.backends
import tea_tasting.data
from tests.backends._helpers import (
    _assert_aggr,
    _assert_no_sample_conditions,
    _make_adapter,
    _row_filters,
    _sample_data,
    _sample_specs,
    _track_fetches,
)


pytest_plugins = ("tests.fixtures",)


@pytest.fixture
def adapter(data: tea_tasting.data.Table) -> tea_tasting.backends.BaseTable:
    if isinstance(data, tea_tasting.backends.BaseTable):
        return data
    if isinstance(data, ibis.Table):
        return tea_tasting.backends.IbisTable(data)
    return tea_tasting.backends.NarwhalsFrame(data)


@pytest.mark.parametrize("backend", ["ibis", "narwhals", "sql"])
def test_drop_nulls_is_lazy_and_preserves_source(
    backend: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = pa.table({
        "segment": [0, 0, 1],
        "a": [1.0, None, None],
        "b": [None, 2.0, None],
    })
    adapter = _make_adapter(backend, data, has_var=False, has_cov=False)
    calls = _track_fetches(backend, monkeypatch)
    specs = tea_tasting.aggr.AggrSpecs(tea_tasting.aggr.AggrSpec(all_cols=()))
    unchanged = adapter.drop_nulls()
    filtered = adapter.drop_nulls("a")
    empty = filtered.drop_nulls("b")
    assert calls == []

    assert unchanged.select().equals(data)
    assert filtered.aggregate(specs)[()].count == 1
    assert set(filtered.group_by("segment").aggregate(specs)) == {0}
    assert empty.aggregate(specs)[()].count == 0
    assert empty.group_by("segment").aggregate(specs) == {}
    assert adapter.select().equals(data)


@pytest.mark.parametrize("cols", [(), ("sessions", "orders")])
def test_select(
    adapter: tea_tasting.backends.BaseTable,
    data_arrow: pa.Table,
    cols: tuple[str, ...],
) -> None:
    expected = data_arrow.select(cols) if cols else data_arrow
    assert adapter.select(*cols).equals(expected)


def test_select_col_unique(adapter: tea_tasting.backends.BaseTable) -> None:
    assert set(adapter.select_col_unique("variant")) == {0, 1}


@pytest.mark.parametrize("group_col", [None, "variant"])
@pytest.mark.parametrize(
    "spec",
    [
        pytest.param(
            tea_tasting.aggr.AggrSpec(
                mean_cols=("sessions", "orders"),
                var_cols=("sessions", "orders"),
                cov_cols=(("sessions", "orders"),),
            ),
            id="moments",
        ),
        pytest.param(
            tea_tasting.aggr.AggrSpec(mean_cols=("sessions",)), id="mean-only",
        ),
        pytest.param(tea_tasting.aggr.AggrSpec(), id="count-only"),
    ],
)
def test_aggregate(
    adapter: tea_tasting.backends.BaseTable,
    data_arrow: pa.Table,
    spec: tea_tasting.aggr.AggrSpec,
    group_col: str | None,
) -> None:
    specs = tea_tasting.aggr.AggrSpecs(spec)
    if group_col is None:
        aggrs = adapter.aggregate(specs)
        assert set(aggrs) == {spec.all_cols}
        _assert_aggr(aggrs[spec.all_cols], data_arrow, spec)
    else:
        aggrs_by_variant = adapter.group_by(group_col).aggregate(specs)
        assert set(aggrs_by_variant) == {0, 1}
        for variant, aggrs in aggrs_by_variant.items():
            assert set(aggrs) == {spec.all_cols}
            group_data = data_arrow.filter(pc.equal(data_arrow[group_col], variant))
            _assert_aggr(aggrs[spec.all_cols], group_data, spec)


@pytest.mark.parametrize("backend", ["ibis", "narwhals", "sql"])
@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("group_col", [None, "segment"])
@pytest.mark.parametrize("nullable", [False, True])
def test_aggregate_complete_cases(
    backend: str,
    native: bool,  # noqa: FBT001
    group_col: str | None,
    nullable: bool,  # noqa: FBT001
) -> None:
    data = _sample_data(nullable=nullable)
    keys = ((), ("a",), ("a", "b"))
    specs = _sample_specs(keys, nullable=nullable)
    adapter = _make_adapter(backend, data, has_var=native, has_cov=native)

    if group_col is None:
        result = adapter.aggregate(specs)
        assert set(result) == set(keys)
        for key in keys:
            _assert_aggr(result[key], data, specs[key])
    else:
        grouped = adapter.group_by(group_col).aggregate(specs)
        assert set(grouped) == {0, 1}
        for group, aggrs in grouped.items():
            assert set(aggrs) == set(keys)
            group_data = data.filter(pc.equal(data[group_col], group))
            for key in keys:
                _assert_aggr(aggrs[key], group_data, specs[key])


@pytest.mark.parametrize("backend", ["ibis", "narwhals", "sql"])
def test_aggregate_count_only_filters_sample(backend: str) -> None:
    data = pa.table({"a": [1.0, None, None]})
    adapter = _make_adapter(backend, data)
    spec = tea_tasting.aggr.AggrSpec(all_cols=("a",))
    aggrs = adapter.aggregate(tea_tasting.aggr.AggrSpecs(spec))
    _assert_aggr(aggrs[spec.all_cols], data, spec)


@pytest.mark.parametrize("backend", ["ibis", "sql"])
@pytest.mark.parametrize(
    ("has_var", "has_cov"),
    [(True, True), (True, False), (False, True), (False, False)],
)
@pytest.mark.parametrize("group_col", [None, "segment"])
def test_aggregate_empty_sample(
    backend: str,
    has_var: bool,  # noqa: FBT001
    has_cov: bool,  # noqa: FBT001
    group_col: str | None,
) -> None:
    data = pa.table({
        "segment": [0, 0, 1, 1],
        "x": [1.0, None, 3.0, 4.0],
        "y": [2.0, 4.0, None, 8.0],
        "empty": pa.array([None] * 4, type=pa.float64()),
    })
    adapter = _make_adapter(backend, data, has_var=has_var, has_cov=has_cov)
    spec = tea_tasting.aggr.AggrSpec(
        mean_cols=("x", "y", "empty"),
        var_cols=("x", "y", "empty"),
        cov_cols=(("x", "y"), ("empty", "x")),
    )
    specs = tea_tasting.aggr.AggrSpecs(spec)
    if group_col is None:
        aggrs = adapter.aggregate(specs)
        _assert_aggr(aggrs[spec.all_cols], data, spec)
    else:
        grouped = adapter.group_by(group_col).aggregate(specs)
        assert set(grouped) == {0, 1}
        for group, aggrs in grouped.items():
            group_data = data.filter(pc.equal(data[group_col], group))
            _assert_aggr(aggrs[spec.all_cols], group_data, spec)


@pytest.mark.parametrize(
    ("backend", "native"),
    [
        ("ibis", True), ("ibis", False),
        ("sql", True), ("sql", False),
        ("narwhals", True), ("narwhals", False),
        ("narwhals_arrow", False),
    ],
)
def test_aggregate_insufficient_covariance_data(backend: str, native: bool) -> None:  # noqa: FBT001
    data = pa.table({"x": [1.0, None], "y": [2.0, 3.0]})
    adapter = _make_adapter(backend, data, has_var=native, has_cov=native)
    spec = tea_tasting.aggr.AggrSpec(cov_cols=(("x", "y"),))
    aggrs = adapter.aggregate(tea_tasting.aggr.AggrSpecs(spec))
    _assert_aggr(aggrs[spec.all_cols], data, spec)


@pytest.mark.parametrize("backend", ["ibis", "narwhals", "sql"])
def test_group_by_aggregate_preserves_empty_and_null_groups(backend: str) -> None:
    adapter = _make_adapter(
        backend, pa.table({"segment": [None, 0, 1], "a": [1.0, None, None]}),
    )
    specs = tea_tasting.aggr.AggrSpecs(tea_tasting.aggr.AggrSpec(all_cols=("a",)))
    grouped = adapter.group_by("segment").aggregate(specs)
    assert set(grouped) == {None, 0, 1}
    assert grouped[None][("a",)].count == 1
    assert grouped[0][("a",)].count == 0
    assert grouped[1][("a",)].count == 0


@pytest.mark.parametrize("backend", ["ibis", "narwhals", "sql"])
@pytest.mark.parametrize("group_col", [None, "segment"])
@pytest.mark.parametrize(
    ("keys", "native"),
    [
        pytest.param(((),), True, id="universal-native"),
        pytest.param(((),), False, id="universal-fallback"),
        pytest.param((("a", "b"),), True, id="single-sample"),
        pytest.param(((), ("a",), ("a", "b")), False, id="multiple-samples"),
    ],
)
def test_aggregate_query_shape(
    backend: str,
    group_col: str | None,
    keys: tuple[tuple[str, ...], ...],
    native: bool,  # noqa: FBT001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = _make_adapter(
        backend, _sample_data(nullable=True), has_var=native, has_cov=native,
    )
    specs = _sample_specs(keys, nullable=True)
    queries: list[sqlglot.exp.Expr] = []
    calls = _track_fetches(backend, monkeypatch, queries=queries)

    if group_col is None:
        adapter.aggregate(specs)
    else:
        adapter.group_by(group_col).aggregate(specs)

    assert len(calls) == 1
    assert len(queries) == 1
    query = queries[0]
    # One execution must not hide a separate query branch for each sample.
    assert not list(query.find_all(sqlglot.exp.Union))
    assert not _row_filters(query)
    if keys == ((),):
        _assert_no_sample_conditions(query)
        assert not list(query.find_all(sqlglot.exp.Is))
