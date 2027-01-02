from __future__ import annotations

import contextlib
import sqlite3
from typing import TYPE_CHECKING

import duckdb
import ibis
import polars as pl
import pyarrow.compute as pc
import pytest
import sqlframe.duckdb

import tea_tasting.aggr
import tea_tasting.backends.sql
import tea_tasting.data
import tea_tasting.datasets
from tests._helpers import _expected_aggr


if TYPE_CHECKING:
    from collections.abc import Hashable, Iterator

    import narwhals.typing
    import pandas as pd
    import pyarrow as pa


_NARWHALS_DATA = (
    "data_arrow", "data_pandas", "data_duckdb",
    "data_polars", "data_polars_lazy", "data_sqlframe_duckdb",
)
_IBIS_DATA = ("data_ibis_duckdb", "data_ibis_sqlite")
_SQL_DATA = ("data_sql_duckdb", "data_sql_sqlite")


@pytest.fixture
def data_arrow() -> pa.Table:
    return tea_tasting.datasets.make_users_data(n_users=100, rng=42)

@pytest.fixture
def data_pandas(data_arrow: pa.Table) -> pd.DataFrame:
    return data_arrow.to_pandas()

@pytest.fixture
def data_duckdb(data_arrow: pa.Table) -> duckdb.DuckDBPyRelation:
    return duckdb.from_arrow(data_arrow)

@pytest.fixture
def data_polars(data_arrow: pa.Table) -> pl.DataFrame:
    return pl.DataFrame(data_arrow)

@pytest.fixture
def data_polars_lazy(data_polars: pl.DataFrame) -> pl.LazyFrame:
    return data_polars.lazy()

@pytest.fixture
def data_sqlframe_duckdb(
    data_pandas: pd.DataFrame,
) -> sqlframe.duckdb.DuckDBDataFrame:
    return sqlframe.duckdb.DuckDBSession().createDataFrame(data_pandas)

@pytest.fixture
def data_ibis_duckdb(data_arrow: pa.Table) -> ibis.Table:
    return ibis.connect("duckdb://").create_table("data", data_arrow)

@pytest.fixture
def data_ibis_sqlite(data_arrow: pa.Table) -> ibis.Table:
    return ibis.connect("sqlite://").create_table("data", data_arrow)

@pytest.fixture
def data_sql_duckdb(data_arrow: pa.Table) -> tea_tasting.backends.sql.SQLQuery:
    conn = duckdb.connect()
    conn.register("data_arrow", data_arrow)
    conn.execute("CREATE TABLE data AS SELECT * FROM data_arrow")
    return tea_tasting.backends.sql.SQLQuery("SELECT * FROM data ORDER BY user", conn)

@pytest.fixture
def sqlite_conn() -> Iterator[sqlite3.Connection]:
    with contextlib.closing(sqlite3.connect(":memory:")) as conn:
        yield conn

@pytest.fixture
def data_sql_sqlite(
    data_arrow: pa.Table,
    sqlite_conn: sqlite3.Connection,
) -> tea_tasting.backends.sql.SQLQuery:
    sqlite_conn.execute(
        "CREATE TABLE data ("
        "user INTEGER, variant INTEGER, sessions INTEGER, "
        "orders INTEGER, revenue REAL"
        ")",
    )
    sqlite_conn.executemany(
        "INSERT INTO data VALUES (?, ?, ?, ?, ?)",
        (
            (
                row["user"],
                row["variant"],
                row["sessions"],
                row["orders"],
                row["revenue"],
            )
            for row in data_arrow.to_pylist()
        ),
    )
    return tea_tasting.backends.sql.SQLQuery(
        "SELECT * FROM data ORDER BY user", sqlite_conn,
    )

@pytest.fixture(params=_IBIS_DATA)
def data_ibis(request: pytest.FixtureRequest) -> ibis.Table:
    return request.getfixturevalue(request.param)

@pytest.fixture(params=_SQL_DATA)
def data_sql(request: pytest.FixtureRequest) -> tea_tasting.backends.sql.SQLQuery:
    return request.getfixturevalue(request.param)

@pytest.fixture(params=_NARWHALS_DATA)
def data_narwhals(request: pytest.FixtureRequest) -> narwhals.typing.IntoFrame:
    return request.getfixturevalue(request.param)

@pytest.fixture(params=(*_NARWHALS_DATA, *_IBIS_DATA, *_SQL_DATA))
def data(request: pytest.FixtureRequest) -> tea_tasting.data.Table:
    return request.getfixturevalue(request.param)


@pytest.fixture
def cols() -> tuple[str, ...]:
    return ("sessions", "orders", "revenue")

@pytest.fixture
def correct_gran(
    data_arrow: pa.Table,
    cols: tuple[str, ...],
) -> dict[Hashable, pa.Table]:
    variants = data_arrow["variant"]
    table = data_arrow.select(cols)
    return {
        variant: table.filter(pc.equal(variants, variant))
        for variant in variants.unique().to_pylist()
    }

@pytest.fixture
def aggr_spec() -> tea_tasting.aggr.AggrSpec:
    return tea_tasting.aggr.AggrSpec(
        mean_cols=("sessions", "orders"),
        var_cols=("sessions", "orders"),
        cov_cols=(("sessions", "orders"),),
    )

@pytest.fixture
def correct_aggr(
    data_arrow: pa.Table,
    aggr_spec: tea_tasting.aggr.AggrSpec,
) -> tea_tasting.aggr.Aggregate:
    return _expected_aggr(data_arrow, aggr_spec)

@pytest.fixture
def correct_aggr_by_variant(
    correct_gran: dict[Hashable, pa.Table],
    aggr_spec: tea_tasting.aggr.AggrSpec,
) -> dict[Hashable, tea_tasting.aggr.Aggregate]:
    return {
        variant: _expected_aggr(table, aggr_spec)
        for variant, table in correct_gran.items()
    }
