from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING, Any

import duckdb
import pytest
import sqlglot

import tea_tasting
import tea_tasting.aggr
import tea_tasting.backends
import tea_tasting.backends._executor
import tea_tasting.backends.sql
from tests.backends._helpers import _assert_aggr


if TYPE_CHECKING:
    import pyarrow as pa


pytest_plugins = ("tests.fixtures",)


def test_sql_query_init(data_sql_duckdb: tea_tasting.backends.sql.SQLQuery) -> None:
    assert data_sql_duckdb.query.sql(dialect="duckdb") == (
        'SELECT * FROM data ORDER BY "user"'
    )
    assert data_sql_duckdb.dialect == "duckdb"
    assert data_sql_duckdb.var is True
    assert data_sql_duckdb.cov is True
    assert data_sql_duckdb.chunk_size == 100_000


def test_sql_query_init_sqlglot_query(data_arrow: pa.Table) -> None:
    conn = duckdb.connect()
    conn.register("data_arrow", data_arrow)
    conn.execute("CREATE TABLE data AS SELECT * FROM data_arrow")
    query = sqlglot.parse_one("SELECT * FROM data").assert_is(sqlglot.exp.Query)

    adapter = tea_tasting.backends.sql.SQLQuery(query, conn, dialect="duckdb")

    assert adapter.query is not query
    assert isinstance(adapter.query, sqlglot.exp.Query)
    assert adapter.query.sql(dialect="duckdb") == "SELECT * FROM data"
    assert adapter.select("sessions").column_names == ["sessions"]


def test_sql_query_init_overrides(data_arrow: pa.Table) -> None:
    query = _duckdb_query(
        data_arrow,
        dialect="duckdb",
        var="VAR_SAMP",
        cov=False,
        chunk_size=None,
    )
    assert query.dialect == "duckdb"
    assert query.var == "VAR_SAMP"
    assert query.cov is False
    assert query.chunk_size is None


def test_sql_query_infers_dialect() -> None:
    class BigQueryConnection:
        pass

    class DuckDBConnection:
        pass

    class ChDBConnection:
        pass

    class MssqlConnection:
        pass

    class UnknownConnection:
        pass

    BigQueryConnection.__module__ = "google.cloud.bigquery.dbapi.connection"
    DuckDBConnection.__module__ = "duckdb"
    ChDBConnection.__module__ = "chdb"
    MssqlConnection.__module__ = "pymssql"
    UnknownConnection.__module__ = "package.driver"

    def dialect(connection: Any) -> str:
        return tea_tasting.backends.sql.SQLQuery("SELECT 1", connection).dialect

    assert dialect(BigQueryConnection()) == "bigquery"
    assert dialect(DuckDBConnection()) == "duckdb"
    assert dialect(ChDBConnection()) == "clickhouse"
    assert dialect(MssqlConnection()) == "tsql"
    assert dialect(UnknownConnection()) == "postgres"


def test_sql_query_drop_nulls_preserves_options(data_arrow: pa.Table) -> None:
    query = _duckdb_query(
        data_arrow, dialect="duckdb", var="VAR_SAMP", cov=False, chunk_size=None,
    )
    original_sql = query.query.sql()
    filtered = query.drop_nulls("sessions", "orders")
    assert filtered is not query
    assert filtered.connection is query.connection
    assert filtered.dialect == "duckdb"
    assert filtered.var == "VAR_SAMP"
    assert filtered.cov is False
    assert filtered.chunk_size is None
    assert query.query.sql() == original_sql


def test_sql_query_select_all_without_chunks(data_arrow: pa.Table) -> None:
    assert _duckdb_query(data_arrow, chunk_size=None).select().equals(data_arrow)


def test_sql_query_group_by(data_sql_duckdb: tea_tasting.backends.sql.SQLQuery) -> None:
    grouped = data_sql_duckdb.group_by("variant")
    assert isinstance(grouped, tea_tasting.backends.sql.SQLQueryGroupBy)
    assert grouped.sql_query is data_sql_duckdb
    assert grouped.by == "variant"


def test_sql_query_aggregate_function_overrides(data_arrow: pa.Table) -> None:
    spec = tea_tasting.aggr.AggrSpec(
        mean_cols=("sessions", "orders"),
        var_cols=("sessions", "orders"),
        cov_cols=(("orders", "sessions"),),
    )
    aggrs = _duckdb_query(
        data_arrow, var="VAR_SAMP", cov="COVAR_SAMP",
    ).aggregate(tea_tasting.aggr.AggrSpecs(spec))
    _assert_aggr(aggrs[spec.all_cols], data_arrow, spec)


def test_sql_query_sqlite_uses_fallback() -> None:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE data (x INTEGER, y INTEGER)")
    conn.executemany("INSERT INTO data VALUES (?, ?)", [(1, 2), (2, 4), (3, 6)])
    query = tea_tasting.backends.sql.SQLQuery("SELECT * FROM data", conn)

    assert query.dialect == "sqlite"
    assert query.var is False
    assert query.cov is False
    aggrs = query.aggregate(
        tea_tasting.aggr.AggrSpecs(tea_tasting.aggr.AggrSpec(
            mean_cols=(),
            var_cols=("x",),
            cov_cols=(("x", "y"),),
        )),
    )
    aggr = aggrs[("x", "y")]
    assert aggr.vars == pytest.approx({"x": 1.0})
    assert aggr.covs == pytest.approx({("x", "y"): 2.0})


def _duckdb_query(
    data: pa.Table,
    **kwargs: Any,
) -> tea_tasting.backends.sql.SQLQuery:
    conn = duckdb.connect()
    conn.register("data_arrow", data)
    conn.execute("CREATE TABLE data AS SELECT * FROM data_arrow")
    return tea_tasting.backends.sql.SQLQuery("SELECT * FROM data", conn, **kwargs)
