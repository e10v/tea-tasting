from __future__ import annotations

import logging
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


@pytest.fixture
def traced_sqlite(
    sqlite_conn: sqlite3.Connection,
) -> tuple[sqlite3.Connection, list[str]]:
    statements: list[str] = []
    sqlite_conn.set_trace_callback(statements.append)
    return sqlite_conn, statements


def test_sql_query_init(data_sql_duckdb: tea_tasting.backends.sql.SQLQuery) -> None:
    assert data_sql_duckdb.query.sql(dialect="duckdb") == (
        'SELECT * FROM data ORDER BY "user"'
    )
    assert data_sql_duckdb.dialect == "duckdb"
    assert data_sql_duckdb.var is True
    assert data_sql_duckdb.cov is True
    assert data_sql_duckdb.chunk_size == 100_000
    assert data_sql_duckdb.log_level is None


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


def test_sql_query_sqlite_uses_fallback(sqlite_conn: sqlite3.Connection) -> None:
    sqlite_conn.execute("CREATE TABLE data (x INTEGER, y INTEGER)")
    sqlite_conn.executemany("INSERT INTO data VALUES (?, ?)", [(1, 2), (2, 4), (3, 6)])
    query = tea_tasting.backends.sql.SQLQuery("SELECT * FROM data", sqlite_conn)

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


def test_sql_query_logs_executed_sql(
    traced_sqlite: tuple[sqlite3.Connection, list[str]],
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG, logger="tea_tasting.backends.sql")
    conn, statements = traced_sqlite
    query = tea_tasting.backends.sql.SQLQuery(
        "SELECT 0 AS variant, 1 AS sessions", conn, log_level=logging.INFO,
    )
    specs = tea_tasting.aggr.AggrSpecs(
        tea_tasting.aggr.AggrSpec(mean_cols=("sessions",)),
    )

    query.select("sessions")
    query.select_col_unique("variant")
    query.aggregate(specs)
    query.drop_nulls("sessions").group_by("variant").aggregate(specs)

    assert len(statements) == 4
    assert all("\n  " in sql for sql in statements)
    assert caplog.record_tuples == [
        ("tea_tasting.backends.sql", logging.INFO, f"\n{sql}") for sql in statements
    ]


@pytest.mark.parametrize(
    ("log_level", "logger_level"),
    [(None, logging.DEBUG), (logging.DEBUG, logging.INFO)],
)
def test_sql_query_skips_logging(
    traced_sqlite: tuple[sqlite3.Connection, list[str]],
    caplog: pytest.LogCaptureFixture,
    log_level: int | None,
    logger_level: int,
) -> None:
    caplog.set_level(logger_level, logger="tea_tasting.backends.sql")
    conn, statements = traced_sqlite
    query = tea_tasting.backends.sql.SQLQuery("SELECT 1", conn, log_level=log_level)
    query.select()
    assert statements == ["SELECT 1"]
    assert not caplog.records

def test_sql_query_logs_failed_statement(
    sqlite_conn: sqlite3.Connection,
    caplog: pytest.LogCaptureFixture,
) -> None:
    query = tea_tasting.backends.sql.SQLQuery(
        "SELECT * FROM missing", sqlite_conn, log_level=logging.WARNING,
    )
    with pytest.raises(sqlite3.OperationalError, match="no such table"):
        query.select()
    assert "FROM missing" in caplog.text


def _duckdb_query(
    data: pa.Table,
    **kwargs: Any,
) -> tea_tasting.backends.sql.SQLQuery:
    conn = duckdb.connect()
    conn.register("data_arrow", data)
    conn.execute("CREATE TABLE data AS SELECT * FROM data_arrow")
    return tea_tasting.backends.sql.SQLQuery("SELECT * FROM data", conn, **kwargs)
