"""Narwhals data backend adapter."""

from __future__ import annotations

from typing import TYPE_CHECKING, overload

import narwhals as nw
import narwhals.typing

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
    from typing import Literal

    import pyarrow as pa

    type CovarianceSupport = Literal["full", "ungrouped_only", "none", "auto"]


_CENTERED_PRODUCT = "__centered_product__{}__{}__{}__"
_VALID = "__valid__{}__"
_VALUE = "__value__{}__{}__"
_FLOAT = "__float__{}__"
_COV_COUNT = "__cov_count__{}__{}__{}__"
_COV_SUM = "__cov_sum__{}__{}__{}__"


IMPLEMENTATION_COV: dict[nw.Implementation, CovarianceSupport] = {
    nw.Implementation.CUDF: "ungrouped_only",
    nw.Implementation.DASK: "ungrouped_only",
    nw.Implementation.DUCKDB: "full",
    nw.Implementation.IBIS: "full",
    nw.Implementation.MODIN: "ungrouped_only",
    nw.Implementation.PANDAS: "ungrouped_only",
    nw.Implementation.POLARS: "full",
    nw.Implementation.PYARROW: "ungrouped_only",
    nw.Implementation.PYSPARK: "full",
    nw.Implementation.PYSPARK_CONNECT: "full",
    nw.Implementation.SQLFRAME: "full",
    nw.Implementation.UNKNOWN: "none",
}


class NarwhalsFrame(BaseTable):  # noqa: D101
    def __init__(
        self,
        data: narwhals.typing.IntoFrame | narwhals.typing.Frame,
        *,
        cov: CovarianceSupport = "auto",
    ) -> None:
        """Narwhals-compatible frame adapter.

        Args:
            data: Narwhals-compatible native frame.
            cov: Sample covariance support. Use `"full"` for grouped and
                ungrouped support, `"ungrouped_only"` for ungrouped support,
                `"none"` for no support, or `"auto"` to infer support from the
                data implementation.
        """
        frame = nw.from_native(data)
        self._frame = frame if isinstance(frame, nw.LazyFrame) else frame.lazy()
        self.cov: CovarianceSupport = (
            IMPLEMENTATION_COV.get(self._frame.implementation, "none")
            if cov == "auto"
            else tea_tasting.utils.check_scalar(
                cov,
                "cov",
                typ=str,
                in_={"full", "ungrouped_only", "none", "auto"},
            )
        )

    def drop_nulls(self, *cols: str) -> NarwhalsFrame:
        """Return a lazy frame with nulls removed from the selected columns.

        Args:
            *cols: Columns that must be non-null. If empty, keep all rows.

        Returns:
            Filtered frame adapter with the same covariance support.
        """
        if not cols:
            return self
        return NarwhalsFrame(
            self._frame.filter(*(~nw.col(col).is_null() for col in cols)),
            cov=self.cov,
        )

    def select(self, *cols: str) -> pa.Table:
        """Select columns and return data as a PyArrow Table.

        Args:
            *cols: Column names. If empty, select all columns.

        Returns:
            Selected data.
        """
        frame = self._frame.select(*cols) if len(cols) > 0 else self._frame
        return nw.maybe_reset_index(frame.collect()).to_arrow()

    def select_col_unique(self, col: str) -> list[Hashable]:
        """Select unique column values.

        Args:
            col: Column name.

        Returns:
            Unique column values.
        """
        return self._frame.select(col).unique().collect().get_column(col).to_list()

    def group_by(self, by: str) -> NarwhalsFrameGroupBy:
        """Group table by a column.

        Args:
            by: Column name to group by.

        Returns:
            Grouped Narwhals-compatible frame adapter.
        """
        return NarwhalsFrameGroupBy(self, by)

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


class NarwhalsFrameGroupBy(BaseTableGroupBy):  # noqa: D101
    def __init__(
        self,
        narwhals_frame: NarwhalsFrame,
        by: str,
    ) -> None:
        """Grouped Narwhals-compatible frame adapter.

        Args:
            narwhals_frame: Narwhals-compatible frame adapter.
            by: Column name to group by.
        """
        self.narwhals_frame = narwhals_frame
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
        return _aggregate(self.narwhals_frame, aggr_specs, self.by)


@overload
def _aggregate(
    narwhals_frame: NarwhalsFrame,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    group_col: None = None,
) -> tea_tasting.aggr.Aggregates:
    ...

@overload
def _aggregate(
    narwhals_frame: NarwhalsFrame,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    group_col: str,
) -> dict[Hashable, tea_tasting.aggr.Aggregates]:
    ...

def _aggregate(
    narwhals_frame: NarwhalsFrame,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    group_col: str | None = None,
) -> tea_tasting.aggr.Aggregates | dict[Hashable, tea_tasting.aggr.Aggregates]:
    frame = narwhals_frame._frame
    has_cov = narwhals_frame.cov == "full" or (
        narwhals_frame.cov == "ungrouped_only" and group_col is None
    )
    frame = _add_value_cols(frame, aggr_specs)
    if not has_cov and any(spec.cov_cols for spec in aggr_specs.values()):
        frame = _add_centered_product_cols(frame, aggr_specs, group_col)

    exprs = _aggr_exprs(aggr_specs, has_cov=has_cov)
    frame = (
        frame.select(*exprs)
        if group_col is None
        else frame.group_by(group_col).agg(*exprs)
    )
    if not has_cov and any(spec.cov_cols for spec in aggr_specs.values()):
        frame = _add_fallback_cov(frame, aggr_specs)

    rows = frame.collect().to_arrow().to_pylist()
    return _get_aggregates(rows, aggr_specs, group_col)


def _add_value_cols(
    frame: nw.LazyFrame,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
) -> nw.LazyFrame:
    exprs = []
    for index, spec in enumerate(aggr_specs.values()):
        condition = _condition(spec)
        if condition is not None:
            exprs.append(
                nw.when(condition)
                    .then(nw.lit(value=1))
                    .otherwise(nw.lit(value=0))
                    .alias(_VALID.format(index)),
            )
        exprs.extend(
            _if_valid(condition, nw.col(col).cast(nw.Float64)).alias(
                _VALUE.format(index, col) if spec.all_cols else _FLOAT.format(col),
            )
            for col in sorted({
                *spec.mean_cols,
                *spec.var_cols,
                *(col for pair in spec.cov_cols for col in pair),
            })
        )
    return frame.with_columns(*exprs) if exprs else frame


def _add_centered_product_cols(
    frame: nw.LazyFrame,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    group_col: str | None,
) -> nw.LazyFrame:
    exprs: list[nw.Expr] = []
    for index, spec in enumerate(aggr_specs.values()):
        for left, right in spec.cov_cols:
            centered_cols: list[nw.Expr] = []
            for col in (left, right):
                valid_col = _value(index, spec, col)
                mean = valid_col.mean()
                if group_col is not None:
                    mean = mean.over(group_col)
                centered_cols.append(valid_col - mean)
            exprs.append(
                (centered_cols[0] * centered_cols[1]).alias(
                    _CENTERED_PRODUCT.format(index, left, right),
                ),
            )
    return frame.with_columns(*exprs)


def _aggr_exprs(
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    *,
    has_cov: bool,
) -> list[nw.Expr]:
    exprs = []
    for index, spec in enumerate(aggr_specs.values()):
        exprs.append(
            (
                nw.col(_VALID.format(index)).sum()
                if spec.all_cols else nw.len()
            ).alias(
                _COUNT.format(index),
            ),
        )
        exprs.extend(
            _value(index, spec, col).mean().alias(_MEAN.format(index, col))
            for col in spec.mean_cols
        )
        exprs.extend(
            _value(index, spec, col).var(ddof=1).alias(_VAR.format(index, col))
            for col in spec.var_cols
        )
        if has_cov:
            exprs.extend(
                nw.cov(
                    _value(index, spec, left),
                    _value(index, spec, right),
                    ddof=1,
                ).alias(_COV.format(index, left, right))
                for left, right in spec.cov_cols
            )
        else:
            for left, right in spec.cov_cols:
                centered_product = nw.col(_CENTERED_PRODUCT.format(index, left, right))
                exprs.extend((
                    centered_product.sum().alias(_COV_SUM.format(index, left, right)),
                    centered_product.count().alias(
                        _COV_COUNT.format(index, left, right),
                    ),
                ))
    return exprs


def _add_fallback_cov(
    frame: nw.LazyFrame,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
) -> nw.LazyFrame:
    return frame.with_columns(*(
        nw.when(nw.col(_COV_COUNT.format(index, left, right)) > 1)
            .then(
                nw.col(_COV_SUM.format(index, left, right)) /
                (nw.col(_COV_COUNT.format(index, left, right)) - 1),
            )
            .alias(_COV.format(index, left, right))
        for index, spec in enumerate(aggr_specs.values())
        for left, right in spec.cov_cols
    )).drop(*(
        name.format(index, left, right)
        for index, spec in enumerate(aggr_specs.values())
        for left, right in spec.cov_cols
        for name in (_COV_SUM, _COV_COUNT)
    ))


def _value(index: int, spec: tea_tasting.aggr.AggrSpec, col: str) -> nw.Expr:
    return nw.col(_VALUE.format(index, col) if spec.all_cols else _FLOAT.format(col))


def _condition(aggr_spec: tea_tasting.aggr.AggrSpec) -> nw.Expr | None:
    condition = None
    for col in aggr_spec.all_cols:
        predicate = ~nw.col(col).is_null()
        condition = predicate if condition is None else condition & predicate
    return condition


def _if_valid(condition: nw.Expr | None, expr: nw.Expr) -> nw.Expr:
    return expr if condition is None else nw.when(condition).then(expr)
