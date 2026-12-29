"""Shared collection types."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator


class ReadOnlyMapping[K, V](Mapping[K, V]):  # noqa: D101
    def __init__(
        self,
        data: Mapping[K, V] | Iterable[tuple[K, V]] | None = None,
        /,
        **kwargs: V,
    ) -> None:
        """Create a read-only mapping from a shallow copy of the input.

        Changes to the original mapping don't affect the stored entries.
        Mutable values remain shared.

        Args:
            data: Mapping or iterable of key-value pairs. If `None`, start with
                an empty mapping.
            **kwargs: Additional items. Keyword arguments override matching
                keys in `data`.
        """
        self._data: dict[K, V] = dict(() if data is None else data, **kwargs)

    def __getitem__(self, key: K) -> V:
        """Return the value for `key`.

        Raises:
            KeyError: If the key is missing.
        """
        return self._data[key]

    def __iter__(self) -> Iterator[K]:
        """Iterate over the keys in insertion order."""
        return iter(self._data)

    def __len__(self) -> int:
        """Return the number of items in the mapping."""
        return len(self._data)
