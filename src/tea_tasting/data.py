"""Data access helpers and backend dispatch."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from typing import TYPE_CHECKING, overload

import narwhals.typing
import pyarrow as pa
import pyarrow.compute as pc

import tea_tasting.aggr
import tea_tasting.backends
import tea_tasting.config
import tea_tasting.utils


if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import Literal, TypeGuard

    import ibis.expr.types


type Table = (
    tea_tasting.backends.BaseTable |
    narwhals.typing.IntoFrame |
    narwhals.typing.Frame
)
type AggregatesByVariant = Mapping[Hashable, tea_tasting.aggr.Aggregates]
type TablesByVariant = Mapping[Hashable, pa.Table]


@overload
def read_aggregates(
    data: AggregatesByVariant,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    variant: str | None = None,
    *,
    aggr_nulls: Literal["auto", "complete_cases", "assume_no_nulls"] | None = None,
) -> AggregatesByVariant:
    ...

@overload
def read_aggregates(
    data: Table | tea_tasting.aggr.Aggregates,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    variant: None = None,
    *,
    aggr_nulls: Literal["auto", "complete_cases", "assume_no_nulls"] | None = None,
) -> tea_tasting.aggr.Aggregates:
    ...

@overload
def read_aggregates(
    data: Table,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    variant: str,
    *,
    aggr_nulls: Literal["auto", "complete_cases", "assume_no_nulls"] | None = None,
) -> dict[Hashable, tea_tasting.aggr.Aggregates]:
    ...

def read_aggregates(
    data: Table
        | tea_tasting.aggr.Aggregates
        | AggregatesByVariant,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    variant: str | None = None,
    *,
    aggr_nulls: Literal["auto", "complete_cases", "assume_no_nulls"] | None = None,
) -> tea_tasting.aggr.Aggregates | AggregatesByVariant:
    """Read aggregated statistics.

    Args:
        data: Experimental data or aggregated statistics.
        aggr_specs: Aggregation specifications.
        variant: Variant column name.
        aggr_nulls: How to handle nulls in aggregation queries.
            If `None`, use the global setting (default `"auto"`).

            - `"auto"` uses complete cases for a single sample. For multiple
                samples, the first query computes shared statistics and counts
                complete rows per sample. A second query recomputes statistics
                only for samples with missing values.
            - `"complete_cases"` computes all statistics in one query. Each
                sample includes only rows where all its required columns are
                non-null.
            - `"assume_no_nulls"` computes shared statistics in one query without
                checking for nulls. Missing values can lead to incorrect results.

    Returns:
        Aggregated statistics.
    """
    if _is_aggregates_mapping(data):
        return data
    if isinstance(data, tea_tasting.aggr.Aggregates):
        if variant is not None:
            raise ValueError("The variant parameter is not supported for Aggregates.")
        return data

    aggr_nulls = (
        tea_tasting.utils.auto_check(aggr_nulls, "aggr_nulls")
        if aggr_nulls is not None
        else tea_tasting.config.get_config("aggr_nulls")
    )
    if aggr_nulls == "auto" and len(aggr_specs) == 1:
        aggr_nulls = "complete_cases"

    table = _table(data)  # ty: ignore[invalid-argument-type]
    if aggr_nulls == "complete_cases" and aggr_specs:
        # Filtering rows first can copy unused columns or discard entire variants.
        if variant is None:
            return table.aggregate(aggr_specs)
        return table.group_by(variant).aggregate(aggr_specs)

    universal = tea_tasting.aggr.AggrSpec(
        mean_cols=(col for spec in aggr_specs.values() for col in spec.mean_cols),
        var_cols=(col for spec in aggr_specs.values() for col in spec.var_cols),
        cov_cols=(cols for spec in aggr_specs.values() for cols in spec.cov_cols),
        all_cols=(),
    )
    check_keys = aggr_specs if aggr_nulls == "auto" else ()
    initial_specs = tea_tasting.aggr.AggrSpecs(
        universal,
        *(tea_tasting.aggr.AggrSpec(all_cols=key) for key in check_keys if key),
    )
    if variant is None:
        return _aggregate_ungrouped(table, aggr_specs, initial_specs)
    return _aggregate_grouped(table, aggr_specs, initial_specs, variant)


@overload
def read_granular(
    data: Table,
    cols: Sequence[str] = (),
    variant: None = None,
) -> pa.Table:
    ...

@overload
def read_granular(
    data: TablesByVariant,
    cols: Sequence[str] = (),
    variant: str | None = None,
) -> TablesByVariant:
    ...

@overload
def read_granular(
    data: Table,
    cols: Sequence[str],
    variant: str,
) -> dict[Hashable, pa.Table]:
    ...

def read_granular(
    data: Table | TablesByVariant,
    cols: Sequence[str] = (),
    variant: str | None = None,
) -> pa.Table | TablesByVariant:
    """Read granular experimental data.

    Args:
        data: Experimental data.
        cols: Columns to read.
        variant: Variant column name.

    Returns:
        Experimental data as a PyArrow Table or as PyArrow Tables by variant.
    """
    if _is_tables_mapping(data):
        return data

    variant_cols = () if variant is None else (variant,)
    table = _table(data).select(*cols, *variant_cols)  # ty: ignore[invalid-argument-type]
    if variant is None:
        return table

    variant_array = table[variant]
    table = table.select(cols) if len(cols) > 0 else table.select([])
    return {
        var: table.filter(pc.equal(variant_array, pa.scalar(var)))  # ty:ignore[missing-attribute]
        for var in variant_array.unique().to_pylist()
    }


def read_variants(data: Table, variant: str) -> list[Hashable]:
    """Read unique variant values.

    Args:
        data: Experimental data.
        variant: Variant column name.

    Returns:
        Unique variant values.
    """
    return _table(data).select_col_unique(variant)


def _aggregate_ungrouped(
    table: tea_tasting.backends.BaseTable,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    initial_specs: tea_tasting.aggr.AggrSpecs,
) -> tea_tasting.aggr.Aggregates:
    initial = table.aggregate(initial_specs)
    universal = initial[()]
    result: dict[tuple[str, ...], tea_tasting.aggr.Aggregate] = {}
    recompute_specs = []
    for key, spec in aggr_specs.items():
        if key in initial_specs and initial[key].count != universal.count:
            recompute_specs.append(spec)
        else:
            result[key] = _select_aggregate(universal, spec)

    if recompute_specs:
        recomputed = _aggregate_table(
            table, tea_tasting.aggr.AggrSpecs(*recompute_specs), variant=None,
        )
        result.update(recomputed.aggregates)
    return tea_tasting.aggr.Aggregates(result)


def _aggregate_grouped(
    table: tea_tasting.backends.BaseTable,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    initial_specs: tea_tasting.aggr.AggrSpecs,
    variant: str,
) -> dict[Hashable, tea_tasting.aggr.Aggregates]:
    initial = table.group_by(variant).aggregate(initial_specs)
    recompute_specs = {
        key: aggr_specs[key]
        for key in initial_specs
        if key and any(
            aggrs[key].count != aggrs[()].count
            for aggrs in initial.values()
        )
    }
    recomputed: Mapping[Hashable, tea_tasting.aggr.Aggregates] = {}
    if recompute_specs:
        recomputed = _aggregate_table(
            table, tea_tasting.aggr.AggrSpecs(*recompute_specs.values()), variant,
        )

    result = {}
    for group, initial_aggrs in initial.items():
        aggrs = {}
        for key, spec in aggr_specs.items():
            if key not in recompute_specs:
                aggrs[key] = _select_aggregate(initial_aggrs[()], spec)
            elif initial_aggrs[key].count == 0:
                aggrs[key] = _empty_aggregate(spec)
            else:
                aggrs[key] = recomputed[group][key]
        result[group] = tea_tasting.aggr.Aggregates(aggrs)
    return result


@overload
def _aggregate_table(
    table: tea_tasting.backends.BaseTable,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    variant: None,
) -> tea_tasting.aggr.Aggregates:
    ...

@overload
def _aggregate_table(
    table: tea_tasting.backends.BaseTable,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    variant: str,
) -> dict[Hashable, tea_tasting.aggr.Aggregates]:
    ...

def _aggregate_table(
    table: tea_tasting.backends.BaseTable,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    variant: str | None,
) -> tea_tasting.aggr.Aggregates | dict[Hashable, tea_tasting.aggr.Aggregates]:
    key = next(iter(aggr_specs)) if len(aggr_specs) == 1 else ()
    if key:
        spec = aggr_specs[key]
        table = table.drop_nulls(*key)
        aggr_specs = tea_tasting.aggr.AggrSpecs(tea_tasting.aggr.AggrSpec(
            mean_cols=spec.mean_cols,
            var_cols=spec.var_cols,
            cov_cols=spec.cov_cols,
            all_cols=(),
        ))

    if variant is None:
        result = table.aggregate(aggr_specs)
        return tea_tasting.aggr.Aggregates({key: result[()]}) if key else result

    grouped = table.group_by(variant).aggregate(aggr_specs)
    return (
        {group: tea_tasting.aggr.Aggregates({key: result[()]})
         for group, result in grouped.items()}
        if key else grouped
    )


def _empty_aggregate(
    aggr_spec: tea_tasting.aggr.AggrSpec,
) -> tea_tasting.aggr.Aggregate:
    return tea_tasting.aggr.Aggregate(
        count=0,
        means=dict.fromkeys(aggr_spec.mean_cols, float("nan")),
        vars=dict.fromkeys(aggr_spec.var_cols, float("nan")),
        covs=dict.fromkeys(aggr_spec.cov_cols, float("nan")),
    )


def _select_aggregate(
    aggregate: tea_tasting.aggr.Aggregate,
    aggr_spec: tea_tasting.aggr.AggrSpec,
) -> tea_tasting.aggr.Aggregate:
    return tea_tasting.aggr.Aggregate(
        count=aggregate.count,
        means={col: aggregate.means[col] for col in aggr_spec.mean_cols},
        vars={col: aggregate.vars[col] for col in aggr_spec.var_cols},
        covs={pair: aggregate.covs[pair] for pair in aggr_spec.cov_cols},
    )


def _table(data: Table) -> tea_tasting.backends.BaseTable:
    if isinstance(data, tea_tasting.backends.BaseTable):
        return data
    if _is_ibis_table(data):
        return tea_tasting.backends.IbisTable(data)
    return tea_tasting.backends.NarwhalsFrame(data)

def _is_aggregates_mapping(data: object) -> TypeGuard[AggregatesByVariant]:
    return (
        isinstance(data, Mapping)
        and all(
            isinstance(value, tea_tasting.aggr.Aggregates)
            for value in data.values()
        )
    )

def _is_tables_mapping(data: object) -> TypeGuard[TablesByVariant]:
    return (
        isinstance(data, Mapping)
        and all(isinstance(value, pa.Table) for value in data.values())
    )

def _is_ibis_table(data: object) -> TypeGuard[ibis.expr.types.Table]:
    try:
        import ibis.expr.types  # noqa: PLC0415
    except ModuleNotFoundError as exc:
        if exc.name == "ibis":
            return False
        raise
    return isinstance(data, ibis.expr.types.Table)
