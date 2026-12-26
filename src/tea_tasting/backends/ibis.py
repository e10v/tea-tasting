"""Ibis data backend adapter."""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

import tea_tasting.aggr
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

    import ibis.expr.types
    import pyarrow as pa


_CENTERED_SQUARE = "__centered_square__{}__{}__"
_CENTERED_PRODUCT = "__centered_product__{}__{}__{}__"


class IbisTable(BaseTable):  # noqa: D101
    def __init__(
        self,
        data: ibis.expr.types.Table,
        *,
        has_var: bool | None = None,
        has_cov: bool | None = None,
        chunk_size: int | None = 100_000,
    ) -> None:
        """Ibis table adapter.

        Args:
            data: Ibis Table.
            has_var: If `True`, assume that the backend supports sample variance.
                If `None`, use the Ibis backend's operation support.
            has_cov: If `True`, assume that the backend supports sample covariance.
                If `None`, use the Ibis backend's operation support.
            chunk_size: Chunk size for fetching data. Used only in the `select` method.
                If `None`, fetch all rows.
        """
        import ibis  # noqa: PLC0415
        import ibis.expr.operations  # noqa: PLC0415

        tea_tasting.utils.check_scalar(has_var, "has_var", typ=bool | None)
        tea_tasting.utils.check_scalar(has_cov, "has_cov", typ=bool | None)
        if chunk_size is not None:
            tea_tasting.utils.check_scalar(chunk_size, "chunk_size", typ=int, gt=0)

        if has_var is None or has_cov is None:
            backend = ibis.get_backend(data)
            if has_var is None:
                has_var = backend.has_operation(ibis.expr.operations.Variance)
            if has_cov is None:
                has_cov = backend.has_operation(ibis.expr.operations.Covariance)

        self.data = data
        self.has_var = has_var
        self.has_cov = has_cov
        self.chunk_size = chunk_size

    def drop_nulls(self, *cols: str) -> IbisTable:
        """Return a lazy table with nulls removed from the selected columns.

        Args:
            *cols: Columns that must be non-null. If empty, keep all rows.

        Returns:
            Filtered Ibis table adapter with the same backend options.
        """
        if not cols:
            return self
        return IbisTable(
            self.data.filter(*(self.data[col].notnull() for col in cols)),
            has_var=self.has_var,
            has_cov=self.has_cov,
            chunk_size=self.chunk_size,
        )

    def select(self, *cols: str) -> pa.Table:
        """Select columns and return data as a PyArrow Table.

        Args:
            *cols: Column names. If empty, select all columns.

        Returns:
            Selected data.
        """
        data = self.data.select(*cols) if len(cols) > 0 else self.data
        if self.chunk_size is None:
            return data.to_pyarrow()
        return data.to_pyarrow_batches(chunk_size=self.chunk_size).read_all()

    def select_col_unique(self, col: str) -> list[Hashable]:
        """Select unique column values.

        Args:
            col: Column name.

        Returns:
            Unique column values.
        """
        return self.data.select(col).distinct().to_pyarrow()[col].to_pylist()

    def group_by(self, by: str) -> IbisTableGroupBy:
        """Group table by a column.

        Args:
            by: Column name to group by.

        Returns:
            Grouped Ibis table adapter.
        """
        return IbisTableGroupBy(self, by)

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


class IbisTableGroupBy(BaseTableGroupBy):  # noqa: D101
    def __init__(
        self,
        ibis_table: IbisTable,
        by: str,
    ) -> None:
        """Grouped Ibis table adapter.

        Args:
            ibis_table: Ibis table adapter.
            by: Column name to group by.
        """
        self.ibis_table = ibis_table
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
        return _aggregate(self.ibis_table, aggr_specs, self.by)


@overload
def _aggregate(
    ibis_table: IbisTable,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    group_col: None = None,
) -> tea_tasting.aggr.Aggregates:
    ...

@overload
def _aggregate(
    ibis_table: IbisTable,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    group_col: str,
) -> dict[Hashable, tea_tasting.aggr.Aggregates]:
    ...

def _aggregate(
    ibis_table: IbisTable,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    group_col: str | None = None,
) -> tea_tasting.aggr.Aggregates | dict[Hashable, tea_tasting.aggr.Aggregates]:
    data = ibis_table.data
    if (
        (not ibis_table.has_var and any(spec.var_cols for spec in aggr_specs.values()))
        or (
            not ibis_table.has_cov
            and any(spec.cov_cols for spec in aggr_specs.values())
        )
    ):
        data = _add_centered_product_cols(
            data=data,
            aggr_specs=aggr_specs,
            group_col=group_col,
            has_var=ibis_table.has_var,
            has_cov=ibis_table.has_cov,
        )

    exprs = _aggr_exprs(
        data,
        aggr_specs,
        has_var=ibis_table.has_var,
        has_cov=ibis_table.has_cov,
    )
    grouped_data = data.group_by(group_col) if group_col is not None else data
    result_table = grouped_data.aggregate(exprs)  # ty:ignore[invalid-argument-type]
    result = result_table.to_pyarrow().to_pylist()
    return _get_aggregates(result, aggr_specs, group_col)


def _add_centered_product_cols(
    data: ibis.expr.types.Table,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    group_col: str | None,
    *,
    has_var: bool,
    has_cov: bool,
) -> ibis.expr.types.Table:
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

    exprs: list[ibis.expr.types.Value] = [data[col] for col in sorted(keep_cols)]
    for index, spec in enumerate(aggr_specs.values()):
        condition = _condition(data, spec)
        if not has_var:
            for col in spec.var_cols:
                valid_col = _if_valid(condition, data[col].cast("float"))
                centered_col = valid_col - _mean_over(data, valid_col, group_col)
                exprs.append(
                    (centered_col * centered_col).name(
                        _CENTERED_SQUARE.format(index, col),
                    ),
                )

        if not has_cov:
            for left, right in spec.cov_cols:
                valid_left = _if_valid(condition, data[left].cast("float"))
                valid_right = _if_valid(condition, data[right].cast("float"))
                centered_left = valid_left - _mean_over(data, valid_left, group_col)
                centered_right = valid_right - _mean_over(data, valid_right, group_col)
                exprs.append(
                    (centered_left * centered_right).name(
                        _CENTERED_PRODUCT.format(index, left, right),
                    ),
                )
    return data.select(*exprs)


def _aggr_exprs(
    data: ibis.expr.types.Table,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    *,
    has_var: bool,
    has_cov: bool,
) -> list[ibis.expr.types.Value]:
    exprs: list[ibis.expr.types.Value] = []
    for index, spec in enumerate(aggr_specs.values()):
        condition = _condition(data, spec)
        exprs.append(
            (data.count() if condition is None else data.count(where=condition))
                .name(_COUNT.format(index)),
        )
        exprs.extend(
            _if_valid(condition, data[col].cast("float")).mean().name(
                _MEAN.format(index, col),
            )
            for col in spec.mean_cols
        )
        exprs.extend(
            _sample_var(
                data,
                index,
                col,
                condition,
                has_var=has_var,
            ).name(_VAR.format(index, col))
            for col in spec.var_cols
        )
        exprs.extend(
            _sample_cov(
                data,
                index,
                left,
                right,
                condition,
                has_cov=has_cov,
            ).name(_COV.format(index, left, right))
            for left, right in spec.cov_cols
        )
    return exprs


def _sample_var(
    data: ibis.expr.types.Table,
    index: int,
    col: str,
    condition: ibis.expr.types.BooleanValue | None,
    *,
    has_var: bool,
) -> ibis.expr.types.Value:
    if has_var:
        return _if_valid(condition, data[col].cast("float")).var(how="sample")
    return _fallback_sample_aggr(data[_CENTERED_SQUARE.format(index, col)])


def _sample_cov(
    data: ibis.expr.types.Table,
    index: int,
    left: str,
    right: str,
    condition: ibis.expr.types.BooleanValue | None,
    *,
    has_cov: bool,
) -> ibis.expr.types.Value:
    if has_cov:
        left_expr = _if_valid(condition, data[left].cast("float"))
        right_expr = _if_valid(condition, data[right].cast("float"))
        return left_expr.cov(right_expr, how="sample")
    return _fallback_sample_aggr(data[_CENTERED_PRODUCT.format(index, left, right)])


def _fallback_sample_aggr(
    product_expr: ibis.expr.types.Column,
) -> ibis.expr.types.Value:
    import ibis  # noqa: PLC0415

    count = product_expr.count()
    return (count > 1).ifelse(product_expr.sum() / (count - 1), ibis.null())  # ty:ignore[unsupported-operator]


def _mean_over(
    data: ibis.expr.types.Table,
    expr: ibis.expr.types.NumericValue,
    group_col: str | None,
) -> ibis.expr.types.NumericValue:
    import ibis  # noqa: PLC0415

    return expr.mean().over(ibis.window(  # ty:ignore[missing-attribute]
        group_by=data[group_col] if group_col is not None else None,
    ))


def _condition(
    data: ibis.expr.types.Table,
    aggr_spec: tea_tasting.aggr.AggrSpec,
) -> ibis.expr.types.BooleanValue | None:
    condition = None
    for col in aggr_spec.all_cols:
        predicate = data[col].notnull()
        condition = predicate if condition is None else condition & predicate
    return condition


def _if_valid(
    condition: ibis.expr.types.BooleanValue | None,
    expr: ibis.expr.types.NumericValue,
) -> ibis.expr.types.NumericColumn:
    import ibis  # noqa: PLC0415

    if condition is None:
        return expr  # ty: ignore[invalid-explicit-return]
    return condition.ifelse(expr, ibis.null())  # ty: ignore[invalid-explicit-return]
