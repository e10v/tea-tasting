"""Define aggregation requests and aggregated statistics."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import tea_tasting.utils


if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator


class AggrSpec(tea_tasting.utils.ReprMixin):  # noqa: D101
    mean_cols: tuple[str, ...]
    var_cols: tuple[str, ...]
    cov_cols: tuple[tuple[str, str], ...]
    all_cols: tuple[str, ...]

    def __init__(
        self,
        *,
        mean_cols: Iterable[str] = (),
        var_cols: Iterable[str] = (),
        cov_cols: Iterable[tuple[str, str]] = (),
        all_cols: Iterable[str] | None = None,
    ) -> None:
        """Specify moments and the complete-case sample used to calculate them.

        Args:
            mean_cols: Columns for which to calculate sample means.
            var_cols: Columns for which to calculate sample variances.
            cov_cols: Column pairs for which to calculate sample covariances.
            all_cols: Columns that must all be non-null. If omitted, infer them
                from the requested moments.
        """
        self.mean_cols = _validate_cols(mean_cols, "mean_cols")
        self.var_cols = _validate_cols(var_cols, "var_cols")
        self.cov_cols = tuple(sorted({
            _sorted_tuple(
                tea_tasting.utils.check_scalar(left, "cov_cols", typ=str),
                tea_tasting.utils.check_scalar(right, "cov_cols", typ=str),
            )
            for left, right in cov_cols
        }))
        if all_cols is None:
            all_cols = (
                *self.mean_cols,
                *self.var_cols,
                *(col for pair in self.cov_cols for col in pair),
            )
        self.all_cols = _validate_cols(all_cols, "all_cols")


class AggrSpecs(Mapping[tuple[str, ...], AggrSpec], tea_tasting.utils.ReprMixin):  # noqa: D101
    def __init__(self, *aggr_specs: AggrSpec) -> None:
        """Merge aggregation requests that use the same complete-case sample.

        Args:
            *aggr_specs: Individual aggregation specifications.
        """
        self.aggr_specs = aggr_specs
        grouped: dict[
            tuple[str, ...],
            tuple[set[str], set[str], set[tuple[str, str]]],
        ] = {}

        for aggr_spec in self.aggr_specs:
            mean_cols, var_cols, cov_cols = grouped.setdefault(
                aggr_spec.all_cols,
                (set(), set(), set()),
            )
            mean_cols.update(aggr_spec.mean_cols)
            var_cols.update(aggr_spec.var_cols)
            cov_cols.update(aggr_spec.cov_cols)

        self._data = {
            all_cols: AggrSpec(
                mean_cols=mean_cols,
                var_cols=var_cols,
                cov_cols=cov_cols,
                all_cols=all_cols,
            )
            for all_cols, (mean_cols, var_cols, cov_cols) in grouped.items()
        }

    def __getitem__(self, key: tuple[str, ...]) -> AggrSpec:
        """Return the aggregation request for a complete-case sample.

        Args:
            key: Complete-case sample columns.

        Returns:
            Aggregation request for the sample.
        """
        return self._data[key]

    def __iter__(self) -> Iterator[tuple[str, ...]]:
        """Iterate over complete-case sample keys."""
        return iter(self._data)

    def __len__(self) -> int:
        """Return the number of complete-case samples."""
        return len(self._data)

    def __or__(self, other: AggrSpecs) -> AggrSpecs:
        """Merge two aggregation specifications.

        Args:
            other: Aggregation specification to merge.

        Returns:
            Merged aggregation specification.
        """
        return AggrSpecs(*self.values(), *other.values())


class Aggregate(tea_tasting.utils.ReprMixin):  # noqa: D101
    def __init__(
        self,
        *,
        count: int,
        means: Mapping[str, float | int] | None = None,
        vars: Mapping[str, float | int] | None = None,  # noqa: A002
        covs: Mapping[tuple[str, str], float | int] | None = None,
    ) -> None:
        """Store statistics calculated from one consistent sample.

        Args:
            count: Nonnegative sample size.
            means: Sample means by column.
            vars: Sample variances by column.
            covs: Sample covariances by normalized column pair.
        """
        self.count = tea_tasting.utils.check_scalar(count, "count", typ=int, ge=0)
        self.means = {} if means is None else dict(means)
        self.vars = {} if vars is None else dict(vars)
        self.covs = (
            {}
            if covs is None
            else {_sorted_tuple(*key): value for key, value in covs.items()}
        )

    def with_zero_div(self) -> Aggregate:
        """Return statistics that do not raise on numeric division by zero."""
        return Aggregate(
            count=tea_tasting.utils.Int(self.count),
            means={k: tea_tasting.utils.numeric(v) for k, v in self.means.items()},
            vars={k: tea_tasting.utils.numeric(v) for k, v in self.vars.items()},
            covs={k: tea_tasting.utils.numeric(v) for k, v in self.covs.items()},
        )

    def mean(self, name: str | None) -> float | int:
        """Return a sample mean, treating `None` as the constant one.

        Args:
            name: Column name, or `None` for the constant one.

        Returns:
            Sample mean.
        """
        return 1 if name is None else self.means[name]

    def var(self, name: str | None) -> float | int:
        """Return a sample variance, treating `None` as a constant.

        Args:
            name: Column name, or `None` for a constant.

        Returns:
            Sample variance.
        """
        return 0 if name is None else self.vars[name]

    def cov(self, left: str | None, right: str | None) -> float | int:
        """Return a sample covariance, treating `None` as a constant.

        Args:
            left: First column name, or `None` for a constant.
            right: Second column name, or `None` for a constant.

        Returns:
            Sample covariance.
        """
        if left is None or right is None:
            return 0
        return self.covs[_sorted_tuple(left, right)]

    def ratio_var(self, numer: str | None, denom: str | None) -> float | int:
        """Return the delta-method sample variance of a ratio.

        Args:
            numer: Numerator column name, or `None` for the constant one.
            denom: Denominator column name, or `None` for the constant one.

        Returns:
            Delta-method sample variance.

        References:
            - [Delta method](https://en.wikipedia.org/wiki/Delta_method).
            - [Taylor expansions for the moments of functions of random variables](https://en.wikipedia.org/wiki/Taylor_expansions_for_the_moments_of_functions_of_random_variables).
        """
        numer_mean_sq = self.mean(numer) * self.mean(numer)
        denom_mean_sq = self.mean(denom) * self.mean(denom)
        return (
            self.var(numer)
            - 2 * self.cov(numer, denom) * self.mean(numer) / self.mean(denom)
            + self.var(denom) * numer_mean_sq / denom_mean_sq
        ) / denom_mean_sq

    def ratio_cov(
        self,
        left_numer: str | None,
        left_denom: str | None,
        right_numer: str | None,
        right_denom: str | None,
    ) -> float | int:
        """Return the delta-method sample covariance of two ratios.

        Args:
            left_numer: First ratio's numerator column name.
            left_denom: First ratio's denominator column name.
            right_numer: Second ratio's numerator column name.
            right_denom: Second ratio's denominator column name.

        Returns:
            Delta-method sample covariance.

        References:
            - [Delta method](https://en.wikipedia.org/wiki/Delta_method).
            - [Taylor expansions for the moments of functions of random variables](https://en.wikipedia.org/wiki/Taylor_expansions_for_the_moments_of_functions_of_random_variables).
        """
        left_ratio = self.mean(left_numer) / self.mean(left_denom)
        right_ratio = self.mean(right_numer) / self.mean(right_denom)
        return (
            self.cov(left_numer, right_numer)
            - self.cov(left_numer, right_denom) * right_ratio
            - self.cov(left_denom, right_numer) * left_ratio
            + self.cov(left_denom, right_denom) * left_ratio * right_ratio
        ) / self.mean(left_denom) / self.mean(right_denom)

    def __add__(self, other: Aggregate) -> Aggregate:
        """Combine statistics from independent parts of the same sample.

        Args:
            other: Statistics from the other part of the sample.

        Returns:
            Combined statistics.
        """
        return Aggregate(
            count=self.count + other.count,
            means={col: _add_mean(self, other, col) for col in self.means},
            vars={col: _add_var(self, other, col) for col in self.vars},
            covs={cols: _add_cov(self, other, cols) for cols in self.covs},
        )


class Aggregates(Mapping[tuple[str, ...], Aggregate], tea_tasting.utils.ReprMixin):  # noqa: D101
    def __init__(
        self,
        aggregates: Mapping[tuple[str, ...], Aggregate] | None = None,
    ) -> None:
        """Store aggregated samples by their complete-case columns.

        Args:
            aggregates: Aggregated samples keyed by required non-null columns.
        """
        self.aggregates = {} if aggregates is None else dict(aggregates)

    def __getitem__(self, key: tuple[str, ...]) -> Aggregate:
        """Return one complete-case sample.

        Args:
            key: Complete-case sample columns.

        Returns:
            Aggregated statistics for the sample.
        """
        return self.aggregates[key]

    def __iter__(self) -> Iterator[tuple[str, ...]]:
        """Iterate over complete-case sample keys."""
        return iter(self.aggregates)

    def __len__(self) -> int:
        """Return the number of complete-case samples."""
        return len(self.aggregates)


def _add_mean(left: Aggregate, right: Aggregate, col: str) -> float | int:
    total = left.count + right.count
    return (left.count*left.mean(col) + right.count*right.mean(col)) / total


def _add_var(left: Aggregate, right: Aggregate, col: str) -> float | int:
    total = left.count + right.count
    diff = left.mean(col) - right.mean(col)
    return (
        left.var(col) * (left.count - 1)
        + right.var(col) * (right.count - 1)
        + diff * diff * left.count * right.count / total
    ) / (total - 1)


def _add_cov(
    left: Aggregate,
    right: Aggregate,
    cols: tuple[str, str],
) -> float | int:
    total = left.count + right.count
    left_diff = left.mean(cols[0]) - right.mean(cols[0])
    right_diff = left.mean(cols[1]) - right.mean(cols[1])
    return (
        left.cov(*cols) * (left.count - 1)
        + right.cov(*cols) * (right.count - 1)
        + left_diff * right_diff * left.count * right.count / total
    ) / (total - 1)


def _validate_cols(cols: Iterable[str], name: str) -> tuple[str, ...]:
    return tuple(sorted({
        tea_tasting.utils.check_scalar(col, name, typ=str)
        for col in cols
    }))


def _sorted_tuple(left: str, right: str) -> tuple[str, str]:
    return (right, left) if right < left else (left, right)
