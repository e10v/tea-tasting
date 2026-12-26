from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np
import pyarrow.compute as pc
import pytest

import tea_tasting.aggr


if TYPE_CHECKING:
    import pyarrow as pa


def _compare_aggrs(
    actual: tea_tasting.aggr.Aggregate,
    expected: tea_tasting.aggr.Aggregate,
) -> None:
    assert actual.count == expected.count
    assert actual.means == pytest.approx(expected.means, nan_ok=True)
    assert actual.vars == pytest.approx(expected.vars, nan_ok=True)
    assert actual.covs == pytest.approx(expected.covs, nan_ok=True)

def _expected_aggr(
    data: pa.Table,
    spec: tea_tasting.aggr.AggrSpec,
) -> tea_tasting.aggr.Aggregate:
    return tea_tasting.aggr.Aggregate(
        count=data.num_rows,
        means={
            col: _nan_if_null(pc.mean(data[col]).as_py())
            for col in spec.mean_cols
        },
        vars={
            col: _nan_if_null(pc.variance(data[col], ddof=1).as_py())
            for col in spec.var_cols
        },
        covs={
            (left, right): (
                np.cov(data[left], data[right], ddof=1)[0, 1]
                if data.num_rows > 1 else math.nan
            )
            for left, right in spec.cov_cols
        },
    )

def _nan_if_null(value: float | None) -> float:
    return math.nan if value is None else value
