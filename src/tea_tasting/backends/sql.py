"""SQL data backend adapter."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, overload

import sqlglot

import tea_tasting.aggr
import tea_tasting.backends._executor
from tea_tasting.backends.base import (
    _COUNT,
    _COV,
    _MEAN,
    _VAR,
    BaseTable,
    BaseTableGroupBy,
    _get_aggregates,
)
import tea_tasting.utils


if TYPE_CHECKING:
    from collections.abc import Hashable
    from typing import Literal

    import pyarrow as pa

    type Dialect = Literal[
        "athena",
        "bigquery",
        "clickhouse",
        "databricks",
        "doris",
        "dremio",
        "drill",
        "druid",
        "duckdb",
        "dune",
        "exasol",
        "fabric",
        "hive",
        "materialize",
        "mysql",
        "oracle",
        "postgres",
        "presto",
        "prql",
        "redshift",
        "risingwave",
        "singlestore",
        "snowflake",
        "solr",
        "spark",
        "spark2",
        "sqlite",
        "starrocks",
        "tableau",
        "teradata",
        "trino",
        "tsql",
    ]


DIALECT_VAR: dict[str, bool | str] = {
    sqlglot.Dialects.ATHENA: True,
    sqlglot.Dialects.BIGQUERY: True,
    sqlglot.Dialects.CLICKHOUSE: True,
    sqlglot.Dialects.DATABRICKS: True,
    sqlglot.Dialects.DORIS: "VAR_SAMP",
    sqlglot.Dialects.DREMIO: "VAR_SAMP",
    sqlglot.Dialects.DRILL: True,
    sqlglot.Dialects.DRUID: True,
    sqlglot.Dialects.DUCKDB: True,
    sqlglot.Dialects.DUNE: True,
    sqlglot.Dialects.EXASOL: True,
    sqlglot.Dialects.FABRIC: "VAR",
    sqlglot.Dialects.HIVE: "VAR_SAMP",
    sqlglot.Dialects.MATERIALIZE: True,
    sqlglot.Dialects.MYSQL: "VAR_SAMP",
    sqlglot.Dialects.ORACLE: True,
    sqlglot.Dialects.POSTGRES: True,
    sqlglot.Dialects.PRESTO: True,
    sqlglot.Dialects.PRQL: False,
    sqlglot.Dialects.REDSHIFT: True,
    sqlglot.Dialects.RISINGWAVE: True,
    "singlestore": True,
    sqlglot.Dialects.SNOWFLAKE: True,
    sqlglot.Dialects.SOLR: False,
    sqlglot.Dialects.SPARK: True,
    sqlglot.Dialects.SPARK2: True,
    sqlglot.Dialects.SQLITE: False,
    sqlglot.Dialects.STARROCKS: "VAR_SAMP",
    sqlglot.Dialects.TABLEAU: "VAR",
    sqlglot.Dialects.TERADATA: "VAR_SAMP",
    sqlglot.Dialects.TRINO: True,
    sqlglot.Dialects.TSQL: "VAR",
}
DIALECT_COV: dict[str, bool | str] = {
    sqlglot.Dialects.ATHENA: True,
    sqlglot.Dialects.BIGQUERY: True,
    sqlglot.Dialects.CLICKHOUSE: "covarSamp",
    sqlglot.Dialects.DATABRICKS: True,
    sqlglot.Dialects.DORIS: True,
    sqlglot.Dialects.DREMIO: True,
    sqlglot.Dialects.DRILL: True,
    sqlglot.Dialects.DRUID: False,
    sqlglot.Dialects.DUCKDB: True,
    sqlglot.Dialects.DUNE: True,
    sqlglot.Dialects.EXASOL: True,
    sqlglot.Dialects.FABRIC: False,
    sqlglot.Dialects.HIVE: True,
    sqlglot.Dialects.MATERIALIZE: False,
    sqlglot.Dialects.MYSQL: False,
    sqlglot.Dialects.ORACLE: True,
    sqlglot.Dialects.POSTGRES: True,
    sqlglot.Dialects.PRESTO: True,
    sqlglot.Dialects.PRQL: False,
    sqlglot.Dialects.REDSHIFT: False,
    sqlglot.Dialects.RISINGWAVE: False,
    "singlestore": False,
    sqlglot.Dialects.SNOWFLAKE: True,
    sqlglot.Dialects.SOLR: False,
    sqlglot.Dialects.SPARK: True,
    sqlglot.Dialects.SPARK2: True,
    sqlglot.Dialects.SQLITE: False,
    sqlglot.Dialects.STARROCKS: True,
    sqlglot.Dialects.TABLEAU: "COVAR",
    sqlglot.Dialects.TERADATA: True,
    sqlglot.Dialects.TRINO: True,
    sqlglot.Dialects.TSQL: False,
}

_DIALECTS = frozenset(
    dialect.value for dialect in sqlglot.Dialects if dialect.value
) | {"singlestore"}

_SUBQUERY = "__subquery__"
_CENTERED_SQUARE = "__centered_square__{}__{}__"
_CENTERED_PRODUCT = "__centered_product__{}__{}__{}__"

_logger = logging.getLogger(__name__)


class SQLQuery(BaseTable):  # noqa: D101
    def __init__(
        self,
        query: str | sqlglot.exp.Query,
        connection: (
            tea_tasting.backends._executor.Connection |
            tea_tasting.backends._executor.Cursor
        ),
        dialect: Dialect | sqlglot.Dialects | None = None,
        *,
        var: bool | str | None = None,
        cov: bool | str | None = None,
        chunk_size: int | None = 100_000,
        log_level: int | None = None,
    ) -> None:
        """SQL query adapter.

        Args:
            query: SQL query string or SQLGlot query expression.
            connection: PEP 249-compatible DB-API connection or cursor.
            dialect: SQLGlot dialect. If `None`, infer it from `connection`.
            var: Sample variance support. If `True`, use SQLGlot variance.
                If `False`, use a fallback expression. If a string, call a
                function with that name. If `None`, infer from `dialect`.
            cov: Sample covariance support. If `True`, use SQLGlot covariance.
                If `False`, use a fallback expression. If a string, call a
                function with that name. If `None`, infer from `dialect`.
            chunk_size: Chunk size for fetching data. Used only in the `select`
                method when the cursor does not fetch Arrow directly. If `None`,
                fetch all rows.
            log_level: Log each formatted SQL statement before execution at this
                level, such as `logging.DEBUG` or `logging.INFO`, using the
                `tea_tasting.backends.sql` logger. If `None`, disable SQL logging.
        """
        tea_tasting.utils.check_scalar(query, "query", typ=str | sqlglot.exp.Query)
        tea_tasting.utils.check_scalar(var, "var", typ=bool | str | None)
        tea_tasting.utils.check_scalar(cov, "cov", typ=bool | str | None)
        if chunk_size is not None:
            tea_tasting.utils.check_scalar(chunk_size, "chunk_size", typ=int, gt=0)
        tea_tasting.utils.check_scalar(log_level, "log_level", typ=int | None)

        self.connection = connection
        self.dialect = (
            _infer_dialect(connection) if dialect is None else
            tea_tasting.utils.check_scalar(dialect, "dialect", typ=str, in_=_DIALECTS)
        )
        self.var = DIALECT_VAR.get(self.dialect, True) if var is None else var
        self.cov = DIALECT_COV.get(self.dialect, True) if cov is None else cov
        self.chunk_size = chunk_size
        self.log_level = log_level
        self.query = (
            sqlglot.parse_one(query, dialect=self.dialect).assert_is(sqlglot.exp.Query)
            if isinstance(query, str) else query.copy()
        )

    def drop_nulls(self, *cols: str) -> SQLQuery:
        """Return a lazy query with nulls removed from the selected columns.

        Args:
            *cols: Columns that must be non-null. If empty, keep all rows.

        Returns:
            Filtered SQL query adapter with the same execution options.
        """
        if not cols:
            return self
        query = sqlglot.exp.select("*").from_(
            self.query.copy().subquery(_SUBQUERY),
        ).where(*(_col(col).is_(sqlglot.exp.Null()).not_() for col in cols))
        return SQLQuery(
            query,
            self.connection,
            dialect=self.dialect,  # ty: ignore[invalid-argument-type]
            var=self.var,
            cov=self.cov,
            chunk_size=self.chunk_size,
            log_level=self.log_level,
        )

    def select(self, *cols: str) -> pa.Table:
        """Select columns and return data as a PyArrow Table.

        Args:
            *cols: Column names. If empty, select all columns.

        Returns:
            Selected data.
        """
        query = self.query.copy()
        if len(cols) > 0:
            exprs = (_col(col) for col in cols)
            query = sqlglot.exp.select(*exprs).from_(query.subquery(_SUBQUERY))
        with tea_tasting.backends._executor.Executor(self.connection) as executor:
            return executor.execute(self._render_sql(query)).to_arrow(self.chunk_size)

    def select_col_unique(self, col: str) -> list[Hashable]:
        """Select unique column values.

        Args:
            col: Column name.

        Returns:
            Unique column values.
        """
        query = sqlglot.exp.select(
            sqlglot.exp.Distinct(expressions=[_col(col)]),
        ).from_(self.query.copy().subquery(_SUBQUERY))
        with tea_tasting.backends._executor.Executor(self.connection) as executor:
            return executor.execute(self._render_sql(query)).to_list()

    def group_by(self, by: str) -> SQLQueryGroupBy:
        """Group table by a column.

        Args:
            by: Column name to group by.

        Returns:
            Grouped SQL query adapter.
        """
        return SQLQueryGroupBy(self, by)

    def aggregate(
        self,
        aggr_specs: tea_tasting.aggr.AggrSpecs,
    ) -> tea_tasting.aggr.Aggregates:
        """Aggregate table data.

        Args:
            aggr_specs: Aggregation specifications.

        Returns:
            Aggregated statistics.
        """
        return _aggregate(self, aggr_specs)

    def _render_sql(self, query: sqlglot.exp.Query) -> str:
        if self.log_level is None or not _logger.isEnabledFor(self.log_level):
            return query.sql(dialect=self.dialect)
        sql = query.sql(dialect=self.dialect, pretty=True)
        _logger.log(self.log_level, "\n%s", sql)
        return sql


class SQLQueryGroupBy(BaseTableGroupBy):  # noqa: D101
    def __init__(
        self,
        sql_query: SQLQuery,
        by: str,
    ) -> None:
        """Grouped SQL query adapter.

        Args:
            sql_query: SQL query adapter.
            by: Column name to group by.
        """
        self.sql_query = sql_query
        self.by = by

    def aggregate(
        self,
        aggr_specs: tea_tasting.aggr.AggrSpecs,
    ) -> dict[Hashable, tea_tasting.aggr.Aggregates]:
        """Aggregate grouped table data.

        Args:
            aggr_specs: Aggregation specifications.

        Returns:
            Aggregated statistics by group value.
        """
        return _aggregate(self.sql_query, aggr_specs, self.by)


@overload
def _aggregate(
    sql_query: SQLQuery,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    group_col: None = None,
) -> tea_tasting.aggr.Aggregates:
    ...

@overload
def _aggregate(
    sql_query: SQLQuery,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    group_col: str,
) -> dict[Hashable, tea_tasting.aggr.Aggregates]:
    ...

def _aggregate(
    sql_query: SQLQuery,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    group_col: str | None = None,
) -> tea_tasting.aggr.Aggregates | dict[Hashable, tea_tasting.aggr.Aggregates]:
    query = sql_query.query.copy().subquery(_SUBQUERY)
    if (
        (not sql_query.var and any(spec.var_cols for spec in aggr_specs.values()))
        or (not sql_query.cov and any(spec.cov_cols for spec in aggr_specs.values()))
    ):
        query = _add_centered_product_cols(
            query=query,
            aggr_specs=aggr_specs,
            group_col=group_col,
            var=sql_query.var,
            cov=sql_query.cov,
        )

    exprs = _aggr_exprs(aggr_specs, group_col, var=sql_query.var, cov=sql_query.cov)
    query = sqlglot.exp.select(*exprs).from_(query)
    if group_col is not None:
        query = query.group_by(_col(group_col))

    with tea_tasting.backends._executor.Executor(sql_query.connection) as executor:
        data = executor.execute(sql_query._render_sql(query)).to_dicts()
    return _get_aggregates(data, aggr_specs, group_col)


def _add_centered_product_cols(
    query: sqlglot.exp.Subquery,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    group_col: str | None,
    *,
    var: bool | str,
    cov: bool | str,
) -> sqlglot.exp.Subquery:
    keep_cols = {
        col
        for spec in aggr_specs.values()
        for col in (
            *spec.mean_cols,
            *spec.var_cols,
            *(col for pair in spec.cov_cols for col in pair),
            *spec.all_cols,
        )
    }
    if group_col is not None:
        keep_cols.add(group_col)

    exprs: list[sqlglot.exp.Expr] = [_col(col) for col in sorted(keep_cols)]
    for index, spec in enumerate(aggr_specs.values()):
        condition = _condition(spec)
        if var is False:
            for col in spec.var_cols:
                valid_col = _if_valid(condition, _float(col))
                centered_col = valid_col - _mean_over(valid_col.copy(), group_col)
                exprs.append(
                    sqlglot.exp.alias_(
                        centered_col * centered_col.copy(),
                        _CENTERED_SQUARE.format(index, col),
                    ),
                )
        if cov is False:
            for left, right in spec.cov_cols:
                valid_left = _if_valid(condition, _float(left))
                valid_right = _if_valid(condition, _float(right))
                centered_left = valid_left - _mean_over(valid_left.copy(), group_col)
                centered_right = valid_right - _mean_over(valid_right.copy(), group_col)
                exprs.append(
                    sqlglot.exp.alias_(
                        centered_left * centered_right,
                        _CENTERED_PRODUCT.format(index, left, right),
                    ),
                )
    return sqlglot.exp.select(*exprs).from_(query).subquery(_SUBQUERY)


def _aggr_exprs(
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    group_col: str | None,
    *,
    var: bool | str,
    cov: bool | str,
) -> list[sqlglot.exp.Expr]:
    exprs: list[sqlglot.exp.Expr] = [_col(group_col)] if group_col is not None else []
    for index, spec in enumerate(aggr_specs.values()):
        condition = _condition(spec)
        exprs.append(
            sqlglot.exp.alias_(
                sqlglot.exp.Count(
                    this=sqlglot.exp.Star() if condition is None else _if_valid(
                        condition,
                        sqlglot.exp.Literal.number(1),
                    ),
                ),
                _COUNT.format(index),
            ),
        )
        exprs.extend(
            sqlglot.exp.alias_(
                sqlglot.exp.Avg(this=_if_valid(condition, _float(col))),
                _MEAN.format(index, col),
            )
            for col in spec.mean_cols
        )
        exprs.extend(
            sqlglot.exp.alias_(
                _sample_var(index, col, condition, var=var),
                _VAR.format(index, col),
            )
            for col in spec.var_cols
        )
        exprs.extend(
            sqlglot.exp.alias_(
                _sample_cov(index, left, right, condition, cov=cov),
                _COV.format(index, left, right),
            )
            for left, right in spec.cov_cols
        )
    return exprs


def _sample_var(
    index: int,
    col: str,
    condition: sqlglot.exp.Expr | None,
    *,
    var: bool | str,
) -> sqlglot.exp.Expr:
    if var is False:
        return _fallback_sample_aggr(_col(_CENTERED_SQUARE.format(index, col)))
    value = _if_valid(condition, _float(col))
    if var is True:
        return sqlglot.exp.Variance(this=value)
    return sqlglot.exp.Anonymous(this=var, expressions=[value])


def _sample_cov(
    index: int,
    left: str,
    right: str,
    condition: sqlglot.exp.Expr | None,
    *,
    cov: bool | str,
) -> sqlglot.exp.Expr:
    if cov is False:
        return _fallback_sample_aggr(_col(_CENTERED_PRODUCT.format(index, left, right)))
    left_expr = _if_valid(condition, _float(left))
    right_expr = _if_valid(condition, _float(right))
    if cov is True:
        return sqlglot.exp.CovarSamp(this=left_expr, expression=right_expr)
    return sqlglot.exp.Anonymous(this=cov, expressions=[left_expr, right_expr])


def _fallback_sample_aggr(
    product_expr: sqlglot.exp.Expr,
) -> sqlglot.exp.Expr:
    count = sqlglot.exp.Count(this=product_expr.copy())
    one = sqlglot.exp.Literal.number(1)
    return sqlglot.exp.Case().when(
        count > one,
        sqlglot.exp.Sum(this=product_expr) / (count.copy() - one.copy()),
    ).else_(sqlglot.exp.Null())


def _mean_over(
    expr: sqlglot.exp.Expr,
    group_col: str | None,
) -> sqlglot.exp.Expr:
    return sqlglot.exp.Window(
        this=sqlglot.exp.Avg(this=expr),
        partition_by=[_col(group_col)] if group_col is not None else None,
    )


def _condition(
    aggr_spec: tea_tasting.aggr.AggrSpec,
) -> sqlglot.exp.Expr | None:
    condition = None
    for col in aggr_spec.all_cols:
        predicate = _col(col).is_(sqlglot.exp.Null()).not_()
        condition = predicate if condition is None else condition & predicate
    return condition


def _if_valid(
    condition: sqlglot.exp.Expr | None,
    expr: sqlglot.exp.Expr,
) -> sqlglot.exp.Expr:
    if condition is None:
        return expr
    return sqlglot.exp.Case().when(condition, expr).else_(sqlglot.exp.Null())


def _float(col: str) -> sqlglot.exp.Expr:
    return sqlglot.exp.cast(_col(col), "DOUBLE")


def _col(col: str) -> sqlglot.exp.Column:
    return sqlglot.exp.column(col)


def _infer_dialect(connection: object) -> str:
    module = connection.__class__.__module__.lower()
    for dialect in sorted(DIALECT_VAR):
        if dialect in module:
            return dialect
    if "chdb" in module:
        return sqlglot.Dialects.CLICKHOUSE
    if "mssql" in module:
        return sqlglot.Dialects.TSQL
    return sqlglot.Dialects.POSTGRES
