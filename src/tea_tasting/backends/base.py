"""Base classes for data backend adapters."""

from __future__ import annotations

import abc
import math
from typing import TYPE_CHECKING, overload

import tea_tasting.aggr


if TYPE_CHECKING:
    from collections.abc import Hashable, Mapping, Sequence

    import pyarrow as pa


_COUNT = "__count__{}__"
_MEAN = "__mean__{}__{}__"
_VAR = "__var__{}__{}__"
_COV = "__cov__{}__{}__{}__"


class BaseTable(abc.ABC):
    """Base class for data backend table adapters."""

    @abc.abstractmethod
    def drop_nulls(self, *cols: str) -> BaseTable:
        """Return a table containing rows where every selected column is non-null.

        Filtering is lazy and does not fetch data.

        Args:
            *cols: Columns that must be non-null. If empty, keep all rows.

        Returns:
            Filtered table adapter.
        """

    @abc.abstractmethod
    def select(self, *cols: str) -> pa.Table:
        """Select columns and return data as a PyArrow Table.

        Args:
            *cols: Column names. If empty, select all columns.

        Returns:
            Selected data.
        """

    @abc.abstractmethod
    def select_col_unique(self, col: str) -> list[Hashable]:
        """Select unique column values.

        Args:
            col: Column name.

        Returns:
            Unique column values.
        """

    @abc.abstractmethod
    def group_by(self, by: str) -> BaseTableGroupBy:
        """Group table by a column.

        Args:
            by: Column name to group by.

        Returns:
            Grouped table adapter.
        """

    @abc.abstractmethod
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


class BaseTableGroupBy(abc.ABC):
    """Base class for grouped data backend table adapters."""

    @abc.abstractmethod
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


@overload
def _get_aggregates(
    data: Sequence[Mapping[str, object]],
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    group_col: None = None,
) -> tea_tasting.aggr.Aggregates:
    ...

@overload
def _get_aggregates(
    data: Sequence[Mapping[str, object]],
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    group_col: str,
) -> dict[Hashable, tea_tasting.aggr.Aggregates]:
    ...

def _get_aggregates(
    data: Sequence[Mapping[str, object]],
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    group_col: str | None = None,
) -> tea_tasting.aggr.Aggregates | dict[Hashable, tea_tasting.aggr.Aggregates]:
    if group_col is None:
        return _get_row_aggregates(_ResultRow(data[0]), aggr_specs)

    return {
        row[group_col]: _get_row_aggregates(row, aggr_specs)
        for row in (_ResultRow(row_data) for row_data in data)
    }


def _get_row_aggregates(
    data: _ResultRow,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
) -> tea_tasting.aggr.Aggregates:
    return tea_tasting.aggr.Aggregates({
        key: tea_tasting.aggr.Aggregate(
            count=int(data[_COUNT.format(index)]),  # ty:ignore[invalid-argument-type]
            means={
                col: _float(data[_MEAN.format(index, col)])
                for col in aggr_spec.mean_cols
            },
            vars={
                col: _float(data[_VAR.format(index, col)])
                for col in aggr_spec.var_cols
            },
            covs={
                cols: _float(data[_COV.format(index, *cols)])
                for cols in aggr_spec.cov_cols
            },
        )
        for index, (key, aggr_spec) in enumerate(aggr_specs.items())
    })


class _ResultRow:
    def __init__(self, data: Mapping[str, object]) -> None:
        self.data = data
        self.casefold_keys = _casefold_keys(data)

    def __getitem__(self, key: str) -> object:
        if key in self.data:
            return self.data[key]

        result_key = self.casefold_keys[key.casefold()]
        if result_key is None:
            raise KeyError(f"Ambiguous result column name: {key!r}")
        return self.data[result_key]


def _casefold_keys(data: Mapping[str, object]) -> dict[str, str | None]:
    casefold_keys: dict[str, str | None] = {}
    for key in data:
        casefold_key = key.casefold()
        if casefold_key in casefold_keys:
            casefold_keys[casefold_key] = None
        else:
            casefold_keys[casefold_key] = key
    return casefold_keys


def _float(value: object) -> float:
    return math.nan if value is None else float(value)  # ty: ignore[invalid-argument-type]
