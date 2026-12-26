from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import duckdb
import narwhals as nw
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest
import sqlglot

import tea_tasting.aggr
import tea_tasting.backends
import tea_tasting.backends._executor


if TYPE_CHECKING:
    import ibis.expr.types


def _sample_data(*, nullable: bool) -> pa.Table:
    return pa.table({
        "segment": [0, 0, 0, 0, 1, 1],
        "a": (
            [1e12 + 1, 1e12 + 2, 1e100, None, None, None]
            if nullable else [1e12 + i for i in range(6)]
        ),
        "b": (
            [2e12 + 3, 2e12 + 5, None, 2e12 + 7, None, 2e12 + 9]
            if nullable else [2e12 + 2 * i for i in range(6)]
        ),
    })


def _sample_specs(
    keys: tuple[tuple[str, ...], ...],
    *,
    nullable: bool,
) -> tea_tasting.aggr.AggrSpecs:
    # Covariance requires non-null pairs, guaranteed by the data or sample key.
    return tea_tasting.aggr.AggrSpecs(*(
        tea_tasting.aggr.AggrSpec(
            mean_cols=("a", "b"),
            var_cols=("a", "b"),
            cov_cols=(("a", "b"),) if not nullable or key == ("a", "b") else (),
            all_cols=key,
        )
        for key in keys
    ))


def _make_adapter(
    backend: str,
    data: pa.Table,
    *,
    has_var: bool = True,
    has_cov: bool = True,
) -> tea_tasting.backends.BaseTable:
    if backend == "ibis":
        import ibis  # noqa: PLC0415

        table = ibis.connect("duckdb://").create_table("data", data)
        return tea_tasting.backends.IbisTable(table, has_var=has_var, has_cov=has_cov)
    if backend == "narwhals_arrow":
        return tea_tasting.backends.NarwhalsFrame(data, cov="none")

    connection = duckdb.connect()
    connection.register("data", data)
    connection.execute("CREATE TABLE source AS SELECT * FROM data")
    if backend == "narwhals":
        return tea_tasting.backends.NarwhalsFrame(
            connection.table("source"), cov="full" if has_cov else "none",
        )
    return tea_tasting.backends.SQLQuery(
        "SELECT * FROM source", connection, var=has_var, cov=has_cov,
    )


def _track_fetches(
    backend: str,
    monkeypatch: pytest.MonkeyPatch,
    *,
    queries: list[sqlglot.exp.Expr] | None = None,
) -> list[None]:
    calls: list[None] = []
    if backend == "ibis":
        import ibis  # noqa: PLC0415
        import ibis.expr.types  # noqa: PLC0415

        original_to_pyarrow = ibis.expr.types.Table.to_pyarrow

        def to_pyarrow(table: ibis.expr.types.Table, **kwargs: Any) -> pa.Table:
            calls.append(None)
            if queries is not None:
                queries.append(sqlglot.parse_one(
                    ibis.to_sql(table, dialect="duckdb"), read="duckdb",
                ))
            return original_to_pyarrow(table, **kwargs)

        monkeypatch.setattr(ibis.expr.types.Table, "to_pyarrow", to_pyarrow)
    elif backend in {"narwhals", "narwhals_arrow"}:
        original_collect = nw.LazyFrame.collect

        def collect(frame: nw.LazyFrame, *args: Any, **kwargs: Any) -> nw.DataFrame:
            calls.append(None)
            if queries is not None:
                queries.append(sqlglot.parse_one(
                    frame.to_native().sql_query(), read="duckdb",
                ))
            return original_collect(frame, *args, **kwargs)

        monkeypatch.setattr(nw.LazyFrame, "collect", collect)
    else:
        original_execute = tea_tasting.backends._executor.Executor.execute

        def execute(
            executor: tea_tasting.backends._executor.Executor,
            query: str,
        ) -> tea_tasting.backends._executor.Executor:
            calls.append(None)
            if queries is not None:
                queries.append(sqlglot.parse_one(query, read="duckdb"))
            return original_execute(executor, query)

        monkeypatch.setattr(tea_tasting.backends._executor.Executor, "execute", execute)
    return calls


def _assert_aggr(
    aggr: tea_tasting.aggr.Aggregate,
    data: pa.Table,
    spec: tea_tasting.aggr.AggrSpec,
) -> None:
    assert set(aggr.means) == set(spec.mean_cols)
    assert set(aggr.vars) == set(spec.var_cols)
    assert set(aggr.covs) == set(spec.cov_cols)
    sample = data
    for col in spec.all_cols:
        sample = sample.filter(pc.is_valid(sample[col]))
    assert aggr.count == sample.num_rows
    for col, value in aggr.means.items():
        mean = pc.mean(sample[col]).as_py()
        assert value == pytest.approx(math.nan if mean is None else mean, nan_ok=True)
    for col, value in aggr.vars.items():
        var = pc.variance(sample[col], ddof=1).as_py()
        assert value == pytest.approx(math.nan if var is None else var, nan_ok=True)
    for (left, right), value in aggr.covs.items():
        covariance = (
            np.cov(sample[left].to_numpy(), sample[right].to_numpy(), ddof=1)[0, 1]
            if sample.num_rows > 1 else math.nan
        )
        assert value == pytest.approx(covariance, nan_ok=True)


def _row_filters(query: sqlglot.exp.Expr) -> list[sqlglot.exp.Where]:
    return [
        where for where in query.find_all(sqlglot.exp.Where)
        if where.find_ancestor(sqlglot.exp.Filter) is None
    ]


def _assert_no_sample_conditions(query: sqlglot.exp.Expr) -> None:
    assert not list(query.find_all(sqlglot.exp.Filter))
    # Fallbacks may still guard against insufficient sample sizes.
    for conditional in query.find_all(sqlglot.exp.Case, sqlglot.exp.If):
        assert not list(conditional.find_all(sqlglot.exp.Is))
