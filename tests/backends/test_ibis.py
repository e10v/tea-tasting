from __future__ import annotations

from typing import TYPE_CHECKING

import pyarrow as pa
import pytest

import tea_tasting.aggr
import tea_tasting.backends.ibis
from tests.backends._helpers import _assert_aggr


if TYPE_CHECKING:
    import ibis


pytest_plugins = ("tests.fixtures",)


@pytest.fixture
def adapter(data_ibis: ibis.Frame) -> tea_tasting.backends.ibis.IbisTable:
    return tea_tasting.backends.ibis.IbisTable(data_ibis)


def test_ibis_table_init(data_ibis: ibis.Frame) -> None:
    import ibis  # noqa: PLC0415
    import ibis.expr.operations  # noqa: PLC0415

    adapter = tea_tasting.backends.ibis.IbisTable(data_ibis)
    assert adapter.data is data_ibis
    backend = ibis.get_backend(data_ibis)
    assert adapter.has_var is backend.has_operation(ibis.expr.operations.Variance)
    assert adapter.has_cov is backend.has_operation(ibis.expr.operations.Covariance)
    assert adapter.chunk_size == 100_000


def test_ibis_table_init_overrides(data_ibis: ibis.Frame) -> None:
    adapter = tea_tasting.backends.ibis.IbisTable(
        data_ibis,
        has_var=False,
        has_cov=True,
        chunk_size=None,
    )
    assert adapter.has_var is False
    assert adapter.has_cov is True
    assert adapter.chunk_size is None


def test_ibis_table_drop_nulls_preserves_options(data_ibis: ibis.Frame) -> None:
    adapter = tea_tasting.backends.ibis.IbisTable(
        data_ibis, has_var=False, has_cov=True, chunk_size=None,
    )
    filtered = adapter.drop_nulls("sessions", "orders")
    assert filtered is not adapter
    assert filtered.has_var is False
    assert filtered.has_cov is True
    assert filtered.chunk_size is None
    assert adapter.data is data_ibis


def test_ibis_table_select_all_without_chunks(
    data_ibis: ibis.Frame,
    data_arrow: pa.Table,
) -> None:
    adapter = tea_tasting.backends.ibis.IbisTable(data_ibis, chunk_size=None)
    assert adapter.select().equals(data_arrow)


def test_ibis_table_group_by(adapter: tea_tasting.backends.ibis.IbisTable) -> None:
    grouped = adapter.group_by("variant")
    assert isinstance(grouped, tea_tasting.backends.ibis.IbisTableGroupBy)
    assert grouped.ibis_table is adapter
    assert grouped.by == "variant"


def test_ibis_table_aggregate_fallback_is_numerically_stable() -> None:
    import ibis  # noqa: PLC0415

    data = pa.table({
        "x": pa.array(
            [1e12 + 1, 1e12 + 2, 1e12 + 3, 1e12 + 4],
            type=pa.float64(),
        ),
        "y": pa.array(
            [2e12 + 3, 2e12 + 5, 2e12 + 7, 2e12 + 9],
            type=pa.float64(),
        ),
    })
    data_ibis = ibis.connect("duckdb://").create_table("data", data)
    adapter = tea_tasting.backends.ibis.IbisTable(
        data_ibis,
        has_var=False,
        has_cov=False,
    )

    aggrs = adapter.aggregate(
        tea_tasting.aggr.AggrSpecs(tea_tasting.aggr.AggrSpec(
            mean_cols=(),
            var_cols=("x",),
            cov_cols=(("x", "y"),),
        )),
    )

    aggr = aggrs[("x", "y")]
    assert aggr.vars == pytest.approx({"x": 5 / 3})
    assert aggr.covs == pytest.approx({("x", "y"): 10 / 3})


@pytest.mark.parametrize(
    ("has_var", "has_cov"),
    [
        (True, False),
        (False, True),
    ],
)
def test_ibis_table_aggregate_mixed_fallback_with_overlapping_cols(
    data_ibis_duckdb: ibis.Frame,
    data_arrow: pa.Table,
    has_var: bool,  # noqa: FBT001
    has_cov: bool,  # noqa: FBT001
) -> None:
    adapter = tea_tasting.backends.ibis.IbisTable(
        data_ibis_duckdb,
        has_var=has_var,
        has_cov=has_cov,
    )

    spec = tea_tasting.aggr.AggrSpec(
        mean_cols=("sessions",),
        var_cols=("sessions",),
        cov_cols=(("orders", "sessions"),),
    )
    aggrs = adapter.aggregate(tea_tasting.aggr.AggrSpecs(spec))
    _assert_aggr(aggrs[spec.all_cols], data_arrow, spec)
