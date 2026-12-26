from __future__ import annotations

import pytest

import tea_tasting.aggr
import tea_tasting.backends.base


def test_get_aggregates_handles_folded_aliases() -> None:
    spec = tea_tasting.aggr.AggrSpec(
        mean_cols=("x",),
        var_cols=("x",),
        cov_cols=(("x", "y"),),
    )
    aggrs = tea_tasting.backends.base._get_aggregates(
        [{
            "__COUNT__0__": 2,
            "__MEAN__0__X__": 1.5,
            "__VAR__0__X__": 0.5,
            "__COV__0__X__Y__": 0.25,
        }],
        tea_tasting.aggr.AggrSpecs(spec),
    )
    aggr = aggrs[spec.all_cols]

    assert aggr.count == 2
    assert aggr.means == {"x": 1.5}
    assert aggr.vars == {"x": 0.5}
    assert aggr.covs == {("x", "y"): 0.25}


def test_get_aggregates_handles_folded_group_column() -> None:
    spec = tea_tasting.aggr.AggrSpec(all_cols=())
    aggrs_by_variant = tea_tasting.backends.base._get_aggregates(
        [
            {"VARIANT": 0, "__COUNT__0__": 2},
            {"VARIANT": 1, "__COUNT__0__": 3},
        ],
        tea_tasting.aggr.AggrSpecs(spec),
        "variant",
    )

    assert set(aggrs_by_variant) == {0, 1}
    assert aggrs_by_variant[0][()].count == 2
    assert aggrs_by_variant[1][()].count == 3


def test_get_aggregates_fails_on_ambiguous_folded_alias() -> None:
    spec = tea_tasting.aggr.AggrSpec(mean_cols=("x",))
    with pytest.raises(KeyError, match="Ambiguous result column name"):
        tea_tasting.backends.base._get_aggregates(
        [{"__COUNT__0__": 2, "__MEAN__0__X__": 1, "__Mean__0__x__": 2}],
            tea_tasting.aggr.AggrSpecs(spec),
        )


def test_get_aggregates_converts_null_to_nan() -> None:
    spec = tea_tasting.aggr.AggrSpec(mean_cols=("x",))
    aggrs = tea_tasting.backends.base._get_aggregates(
        [{"__COUNT__0__": 0, "__MEAN__0__X__": None}],
        tea_tasting.aggr.AggrSpecs(spec),
    )
    aggr = aggrs[spec.all_cols]

    assert aggr.means["x"] != aggr.means["x"]
