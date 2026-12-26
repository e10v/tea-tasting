"""Data access helpers and backend dispatch."""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from typing import TYPE_CHECKING, overload

import narwhals.typing
import pyarrow as pa
import pyarrow.compute as pc

import tea_tasting.aggr
import tea_tasting.backends


if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import TypeGuard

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
) -> AggregatesByVariant:
    ...

@overload
def read_aggregates(
    data: Table | tea_tasting.aggr.Aggregates,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    variant: None = None,
) -> tea_tasting.aggr.Aggregates:
    ...

@overload
def read_aggregates(
    data: Table,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    variant: str,
) -> dict[Hashable, tea_tasting.aggr.Aggregates]:
    ...

def read_aggregates(
    data: Table
        | tea_tasting.aggr.Aggregates
        | AggregatesByVariant,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    variant: str | None = None,
) -> tea_tasting.aggr.Aggregates | AggregatesByVariant:
    """Read aggregated statistics.

    Args:
        data: Experimental data or aggregated statistics.
        aggr_specs: Aggregation specifications.
        variant: Variant column name.

    Returns:
        Aggregated statistics.
    """
    if _is_aggregates_mapping(data):
        return data
    if isinstance(data, tea_tasting.aggr.Aggregates):
        if variant is not None:
            raise ValueError("The variant parameter is not supported for Aggregates.")
        return data

    table = _table(data)  # ty: ignore[invalid-argument-type]
    universal = tea_tasting.aggr.AggrSpec(
        mean_cols=(col for spec in aggr_specs.values() for col in spec.mean_cols),
        var_cols=(col for spec in aggr_specs.values() for col in spec.var_cols),
        cov_cols=(cols for spec in aggr_specs.values() for cols in spec.cov_cols),
        all_cols=(),
    )
    initial_specs = tea_tasting.aggr.AggrSpecs(
        universal,
        *(tea_tasting.aggr.AggrSpec(all_cols=key) for key in aggr_specs if key),
    )
    initial = _aggregate_table(table, initial_specs, variant)
    if variant is None:
        return _finish_ungrouped_aggregates(table, aggr_specs, initial)    # ty: ignore[invalid-argument-type]
    return _finish_grouped_aggregates(table, aggr_specs, initial, variant)  # ty: ignore[invalid-argument-type]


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


def _finish_ungrouped_aggregates(
    table: tea_tasting.backends.BaseTable,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    initial: tea_tasting.aggr.Aggregates,
) -> tea_tasting.aggr.Aggregates:
    total = initial[()].count
    result: dict[tuple[str, ...], tea_tasting.aggr.Aggregate] = {}
    recompute_keys = []
    for key, spec in aggr_specs.items():
        count = initial[key].count if key else total
        if count == total:
            result[key] = _select_aggregate(initial[()], spec, count)
        else:
            recompute_keys.append(key)

    if recompute_keys:
        recomputed = _aggregate_table(table, tea_tasting.aggr.AggrSpecs(*(
            aggr_specs[key] for key in recompute_keys
        )), variant=None)
        result.update(recomputed.aggregates)
    return tea_tasting.aggr.Aggregates(result)


def _finish_grouped_aggregates(
    table: tea_tasting.backends.BaseTable,
    aggr_specs: tea_tasting.aggr.AggrSpecs,
    initial: dict[Hashable, tea_tasting.aggr.Aggregates],
    variant: str,
) -> dict[Hashable, tea_tasting.aggr.Aggregates]:
    recompute_specs = {
        key: spec
        for key, spec in aggr_specs.items()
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
        total = initial_aggrs[()].count
        aggrs = {}
        for key, spec in aggr_specs.items():
            count = initial_aggrs[key].count if key else total
            if key not in recompute_specs:
                aggrs[key] = _select_aggregate(initial_aggrs[()], spec, count)
            elif count == 0:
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
    count: int,
) -> tea_tasting.aggr.Aggregate:
    return tea_tasting.aggr.Aggregate(
        count=count,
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
