from __future__ import annotations

from typing import Any, Literal

import narwhals as nw
import narwhals.typing
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.compute as pc
import pytest

import tea_tasting.aggr
import tea_tasting.backends.narwhals
from tests.backends._helpers import _assert_aggr, _track_fetches


pytest_plugins = ("tests.fixtures",)


@pytest.fixture
def adapter(
    data_narwhals: narwhals.typing.IntoFrame,
) -> tea_tasting.backends.narwhals.NarwhalsFrame:
    return tea_tasting.backends.narwhals.NarwhalsFrame(data_narwhals)


def test_narwhals_frame_init(data_narwhals: narwhals.typing.IntoFrame) -> None:
    adapter = tea_tasting.backends.narwhals.NarwhalsFrame(data_narwhals)
    assert isinstance(adapter._frame, nw.LazyFrame)
    assert adapter.cov == tea_tasting.backends.narwhals.IMPLEMENTATION_COV[
        adapter._frame.implementation
    ]


@pytest.mark.parametrize("cov", ["full", "ungrouped_only", "none"])
def test_narwhals_frame_init_cov(cov: str, data_arrow: pa.Table) -> None:
    adapter = tea_tasting.backends.narwhals.NarwhalsFrame(data_arrow, cov=cov)  # ty: ignore[invalid-argument-type]
    assert adapter.cov == cov


def test_narwhals_frame_init_cov_invalid(data_arrow: pa.Table) -> None:
    with pytest.raises(ValueError, match="cov"):
        tea_tasting.backends.narwhals.NarwhalsFrame(data_arrow, cov="invalid")  # ty: ignore[invalid-argument-type]


def test_narwhals_frame_drop_nulls_preserves_options(
    data_narwhals: narwhals.typing.IntoFrame,
    data_arrow: pa.Table,
) -> None:
    frame = nw.from_native(data_narwhals).with_columns(
        nw.when(nw.col("user") >= 2).then(nw.col("sessions")).alias("sessions"),
    )
    adapter = tea_tasting.backends.narwhals.NarwhalsFrame(frame, cov="none")
    filtered = adapter.drop_nulls("sessions", "orders")

    assert filtered.cov == "none"
    result = filtered.select()
    expected = data_arrow.filter(pc.greater_equal(data_arrow["user"], 2))
    assert result.sort_by("user").to_pylist() == expected.sort_by("user").to_pylist()
    assert adapter.select().num_rows == data_arrow.num_rows


def test_narwhals_frame_select_col_unique_projects_column(
    adapter: tea_tasting.backends.narwhals.NarwhalsFrame,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_collect = nw.LazyFrame.collect

    def collect(frame: nw.LazyFrame, *args: Any, **kwargs: Any) -> nw.DataFrame:
        assert frame.collect_schema().names() == ["variant"]
        return original_collect(frame, *args, **kwargs)

    monkeypatch.setattr(nw.LazyFrame, "collect", collect)
    assert set(adapter.select_col_unique("variant")) == {0, 1}


def test_narwhals_frame_group_by(
    adapter: tea_tasting.backends.narwhals.NarwhalsFrame,
) -> None:
    grouped = adapter.group_by("variant")
    assert isinstance(grouped, tea_tasting.backends.narwhals.NarwhalsFrameGroupBy)
    assert grouped.narwhals_frame is adapter
    assert grouped.by == "variant"


@pytest.mark.parametrize("implementation", ["pandas", "polars", "pyarrow"])
@pytest.mark.parametrize("cov", ["auto", "none"])
@pytest.mark.parametrize("group_col", [None, "variant"])
def test_narwhals_frame_aggregate_float32(
    implementation: str,
    cov: Literal["auto", "none"],
    group_col: str | None,
) -> None:
    data = pa.table({
        "variant": [0, 0, 0, 1, 1, 1],
        "x": pa.array([1e8, 1, -1e8] * 2, type=pa.float32()),
        "y": pa.array([2e8, 2, -2e8] * 2, type=pa.float32()),
    })
    if implementation == "pandas":
        frame = data.to_pandas()
    elif implementation == "polars":
        frame = pl.from_arrow(data)
    else:
        frame = data
    adapter = tea_tasting.backends.narwhals.NarwhalsFrame(frame, cov=cov)  # ty: ignore[invalid-argument-type]
    specs = tea_tasting.aggr.AggrSpecs(*(
        tea_tasting.aggr.AggrSpec(
            mean_cols=("x", "y"),
            var_cols=("x", "y"),
            cov_cols=(("x", "y"),),
            all_cols=key,
        )
        for key in ((), ("x", "y"))
    ))
    results = (
        [adapter.aggregate(specs)]
        if group_col is None else adapter.group_by(group_col).aggregate(specs).values()
    )
    x = np.array([1e8, 1, -1e8] * (2 if group_col is None else 1), dtype=np.float64)
    for aggrs in results:
        for aggr in aggrs.values():
            assert aggr.count == x.size
            assert aggr.means == pytest.approx({"x": x.mean(), "y": 2 * x.mean()})
            assert aggr.vars == pytest.approx(
                {"x": x.var(ddof=1), "y": 4 * x.var(ddof=1)}, rel=1e-12,
            )
            assert aggr.covs == pytest.approx(
                {("x", "y"): np.cov(x, 2 * x, ddof=1)[0, 1]}, rel=1e-12,
            )


@pytest.mark.parametrize("cov", ["auto", "none"])
def test_narwhals_frame_aggregate_preserves_group_keys(
    cov: Literal["auto", "none"],
) -> None:
    data = pl.DataFrame({
        "variant": [2**53, 2**53, 2**53 + 1, 2**53 + 1],
        "x": [1.0, 3.0, 5.0, 7.0],
    })
    adapter = tea_tasting.backends.narwhals.NarwhalsFrame(data, cov=cov)
    specs = tea_tasting.aggr.AggrSpecs(*(
        tea_tasting.aggr.AggrSpec(
            mean_cols=("variant", "x"),
            cov_cols=(("variant", "x"),),
            all_cols=key,
        )
        for key in ((), ("variant", "x"))
    ))
    grouped = adapter.group_by("variant").aggregate(specs)
    assert set(grouped) == {2**53, 2**53 + 1}
    for group, aggrs in grouped.items():
        for aggr in aggrs.values():
            assert aggr.count == 2
            assert aggr.means["x"] == (2.0 if group == 2**53 else 6.0)
            assert aggr.covs["variant", "x"] == 0


@pytest.mark.parametrize("cov", ["none", "ungrouped_only"])
def test_narwhals_frame_aggregate_nulls(cov: str) -> None:
    data = pa.table({
        "left": [1.0, 2.0, None, 4.0, 10.0, 20.0, 30.0, None],
        "right": [2.0, 4.0, 100.0, None, 1.0, None, 3.0, 4.0],
    })
    adapter = tea_tasting.backends.narwhals.NarwhalsFrame(data, cov=cov)  # ty: ignore[invalid-argument-type]
    aggrs = adapter.aggregate(
        tea_tasting.aggr.AggrSpecs(tea_tasting.aggr.AggrSpec(
            mean_cols=(),
            var_cols=("left", "right"),
            cov_cols=(("left", "right"),),
        )),
    )

    valid_left = np.array([1.0, 2.0, 10.0, 30.0])
    valid_right = np.array([2.0, 4.0, 1.0, 3.0])
    aggr = aggrs[("left", "right")]
    assert aggr.count == 4
    assert aggr.vars == pytest.approx({
        "left": np.var(valid_left, ddof=1),
        "right": np.var(valid_right, ddof=1),
    })
    assert aggr.covs == pytest.approx({
        ("left", "right"): np.cov(valid_left, valid_right, ddof=1)[0, 1],
    })


@pytest.mark.parametrize("cov", ["none", "ungrouped_only"])
def test_narwhals_frame_group_by_aggregate_nulls(cov: str) -> None:
    data = pa.table({
        "group": [0, 0, 0, 0, 1, 1, 1, 1],
        "left": [1.0, 2.0, None, 4.0, 10.0, 20.0, 30.0, None],
        "right": [2.0, 4.0, 100.0, None, 1.0, None, 3.0, 4.0],
    })
    adapter = tea_tasting.backends.narwhals.NarwhalsFrame(data, cov=cov)  # ty: ignore[invalid-argument-type]
    aggrs_by_variant = adapter.group_by("group").aggregate(
        tea_tasting.aggr.AggrSpecs(tea_tasting.aggr.AggrSpec(
            mean_cols=(),
            var_cols=(),
            cov_cols=(("left", "right"),),
        )),
    )

    assert aggrs_by_variant[0][("left", "right")].count == 2
    assert aggrs_by_variant[0][("left", "right")].covs == pytest.approx(
        {("left", "right"): 1.0},
    )
    assert aggrs_by_variant[1][("left", "right")].count == 2
    assert aggrs_by_variant[1][("left", "right")].covs == pytest.approx(
        {("left", "right"): 20.0},
    )


def test_narwhals_frame_multiple_samples_in_one_fetch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = pa.table({
        "segment": [0, 0, 1, 1],
        "a": [1.0, 3.0, None, 7.0],
        "b": [2.0, None, 6.0, 8.0],
    })
    specs = tea_tasting.aggr.AggrSpecs(
        tea_tasting.aggr.AggrSpec(mean_cols=("a",), var_cols=("a",)),
        tea_tasting.aggr.AggrSpec(
            mean_cols=("a", "b"),
            var_cols=("a", "b"),
            cov_cols=(("a", "b"),),
        ),
    )
    adapter = tea_tasting.backends.narwhals.NarwhalsFrame(data, cov="none")
    calls = _track_fetches("narwhals_arrow", monkeypatch)
    aggrs = adapter.aggregate(specs)

    assert len(calls) == 1
    assert set(aggrs) == {("a",), ("a", "b")}
    assert aggrs[("a",)].count == 3
    assert aggrs[("a",)].means == pytest.approx({"a": 11 / 3})
    assert aggrs[("a", "b")].count == 2
    assert aggrs[("a", "b")].means == pytest.approx({"a": 4, "b": 5})
    assert aggrs[("a", "b")].vars == pytest.approx({"a": 18, "b": 18})
    assert aggrs[("a", "b")].covs == pytest.approx({("a", "b"): 18})

    grouped = adapter.group_by("segment").aggregate(specs)

    assert len(calls) == 2
    assert set(grouped) == {0, 1}
    for group, aggrs in grouped.items():
        assert set(aggrs) == set(specs)
        group_data = data.filter(pc.equal(data["segment"], group))
        for key in specs:
            _assert_aggr(aggrs[key], group_data, specs[key])
