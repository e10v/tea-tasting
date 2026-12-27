"""Display and representation helpers."""

from __future__ import annotations

import abc
import functools
import inspect
import locale
import math
from typing import TYPE_CHECKING, Self
import xml.etree.ElementTree as ET

import pyarrow as pa

from tea_tasting.utils.checks import check_scalar


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import Any, Literal, TypeVar

    import pandas as pd
    import polars as pl


    DictsReprMixinT = TypeVar("DictsReprMixinT", bound="DictsReprMixin")


def format_num(
    val: float | None,
    sig: int = 3,
    *,
    pct: bool = False,
    nan: str = "-",
    inf: str = "∞",
    fixed_point_range: tuple[float | None, float | None] = (0.001, 10_000_000),
    thousands_sep: str | None = None,
    decimal_point: str | None = None,
) -> str:
    """Format a number according to specified formatting rules.

    Args:
        val: Number to format.
        sig: Number of significant digits.
        pct: If `True`, format as a percentage.
        nan: Replacement for `None` and `nan` values.
        inf: Replacement for infinite values.
        fixed_point_range: The range within which the number is formatted
            as fixed point.
            Number outside of the range is formatted as exponential.
            `None` means no boundary.
        thousands_sep: Thousands separator. If `None`, the value from locales is used.
        decimal_point: Decimal point symbol. If `None`, the value from locales is used.

    Returns:
        Formatted number.
    """
    if val is None or math.isnan(val):
        return nan

    if math.isinf(val):
        return inf if val > 0 else "-" + inf

    if pct:
        val = val * 100

    if (
        (fixed_point_range[0] is not None and abs(val) < fixed_point_range[0]) or
        (fixed_point_range[1] is not None and abs(val) >= fixed_point_range[1])
    ):
        precision = max(0, sig - 1)
        typ = "e" if val != 0 else "f"
    else:
        precision = max(0, sig - 1 - math.floor(math.log10(abs(val))))
        val = round(val, precision)
        # Repeat in order to format 99.999 as "100", not "100.0".
        precision = max(0, sig - 1 - math.floor(math.log10(abs(val))))
        typ = "f"

    result = format(val, f"_.{precision}{typ}")

    if thousands_sep is None:
        thousands_sep = locale.localeconv().get("thousands_sep", "_")
    if thousands_sep != "_":
        result = result.replace("_", thousands_sep)

    if decimal_point is None:
        decimal_point = locale.localeconv().get("decimal_point", ".")
    if decimal_point != ".":
        result = result.replace(".", decimal_point)

    if pct:
        return result + "%"

    return result


def get_and_format_num(data: dict[str, object], key: str) -> str:
    """Get and format dictionary value.

    Formatting rules:

    - If a name starts with `"rel_"` or equals to `"power"` consider it
        a percentage value. Round percentage values to 2 significant digits,
        multiply by `100` and add `"%"`.
    - Round other values to 3 significant values.
    - If value is less than `0.001` or is greater than or equal to `10_000_000`,
        format it in exponential presentation.
    - If a name ends with `"_ci"`, consider it a confidence interval.
        Look up for attributes `"{name}_lower"` and `"{name}_upper"`,
        and format the interval as `"[{lower_bound}, {upper_bound}]"`.

    Args:
        data: Dictionary.
        key: Key.

    Returns:
        Formatted value.
    """
    if key.endswith("_ci"):
        ci_lower = get_and_format_num(data, key + "_lower")
        ci_upper = get_and_format_num(data, key + "_upper")
        return f"[{ci_lower}, {ci_upper}]"

    val = data.get(key)
    if not isinstance(val, float | int | None):
        return str(val)

    sig, pct = (2, True) if key.startswith("rel_") or key == "power" else (3, False)
    return format_num(val, sig=sig, pct=pct)


def _cache_method[DictsReprMixinT: "DictsReprMixin", R](
    method: Callable[[DictsReprMixinT], R],
) -> Callable[[DictsReprMixinT], R]:
    def cached_method(self: DictsReprMixinT) -> R:
        if self._cache is None:
            self._cache = {}
        name = method.__name__  # ty:ignore[missing-attribute]
        if name not in self._cache:
            self._cache[name] = method(self)
        return self._cache[name]  # ty:ignore[invalid-explicit-return]
    return functools.update_wrapper(cached_method, method)

class DictsReprMixin(abc.ABC):
    """Representation and conversion of a sequence of dictionaries.

    Default formatting rules:

    - If a name starts with `"rel_"` or equals to `"power"` consider it
        a percentage value. Round percentage values to 2 significant digits,
        multiply by `100` and add `"%"`.
    - Round other values to 3 significant values.
    - If value is less than `0.001` or is greater than or equal to `10_000_000`,
        format it in exponential presentation.
    - If a name ends with `"_ci"`, consider it a confidence interval.
        Look up for attributes `"{name}_lower"` and `"{name}_upper"`,
        and format the interval as `"[{lower_bound}, {upper_bound}]"`.
    """
    default_keys: Sequence[str]
    default_text_keys: Sequence[str] = ()
    default_max_rows: int = 0
    default_align: Literal["auto", "left", "right"] = "auto"
    _cache: dict[str, object] | None = None

    @abc.abstractmethod
    def to_dicts(self) -> Sequence[dict[str, object]]:
        """Convert the object to a sequence of dictionaries."""

    @_cache_method
    def to_arrow(self) -> pa.Table:
        """Convert the object to a PyArrow Table."""
        rows = self.to_dicts()
        # Table.from_pylist infers columns from the first metric only.
        keys = dict.fromkeys(key for row in rows for key in row)
        return pa.table({key: pa.array(row.get(key) for row in rows) for key in keys})

    @_cache_method
    def to_pandas(self) -> pd.DataFrame:
        """Convert the object to a Pandas DataFrame."""
        import pandas as pd  # noqa: PLC0415
        return pd.DataFrame.from_records(self.to_dicts())

    @_cache_method
    def to_polars(self) -> pl.DataFrame:
        """Convert the object to a Polars DataFrame."""
        import polars as pl  # noqa: PLC0415
        return pl.from_dicts(self.to_dicts())


    def to_pretty_dicts(
        self,
        keys: Sequence[str] | None = None,
        formatter: Callable[[dict[str, object], str], str] = get_and_format_num,
        *,
        max_rows: int | None = None,
    ) -> list[dict[str, str]]:
        """Convert the object to a list of dictionaries with formatted values.

        Default formatting rules:

        - If a name starts with `"rel_"` or equals to `"power"` consider it
            a percentage value. Round percentage values to 2 significant digits,
            multiply by `100` and add `"%"`.
        - Round other values to 3 significant values.
        - If value is less than `0.001` or is greater than or equal to `10_000_000`,
            format it in exponential presentation.
        - If a name ends with `"_ci"`, consider it a confidence interval.
            Look up for attributes `"{name}_lower"` and `"{name}_upper"`,
            and format the interval as `"[{lower_bound}, {upper_bound}]"`.

        Args:
            keys: Keys to convert. If a key is not defined in the dictionary
                it's assumed to be `None`.
            formatter: Custom formatter function. It should accept a dictionary
                of metric result attributes and an attribute name, and return
                a formatted attribute value.
            max_rows: Maximum number of rows to convert.
                If `None`, the default value will be used.
                If `0` or less, all rows will be converted.

        Returns:
            List of dictionaries with formatted values.
        """
        pretty_dicts, _, _ = self._to_pretty_dicts(
            keys,
            formatter,
            max_rows=max_rows,
            escape_markdown=False,
        )
        return pretty_dicts


    def to_string(
        self,
        keys: Sequence[str] | None = None,
        formatter: Callable[[dict[str, object], str], str] = get_and_format_num,
        *,
        max_rows: int | None = None,
        align: Literal["auto", "left", "right"] | None = None,
        table_format: Literal["plain", "markdown"] = "plain",
    ) -> str:
        """Convert the object to a string.

        Default formatting rules:

        - If a name starts with `"rel_"` or equals to `"power"` consider it
            a percentage value. Round percentage values to 2 significant digits,
            multiply by `100` and add `"%"`.
        - Round other values to 3 significant values.
        - If value is less than `0.001` or is greater than or equal to `10_000_000`,
            format it in exponential presentation.
        - If a name ends with `"_ci"`, consider it a confidence interval.
            Look up for attributes `"{name}_lower"` and `"{name}_upper"`,
            and format the interval as `"[{lower_bound}, {upper_bound}]"`.

        Args:
            keys: Keys to convert. If a key is not defined in the dictionary
                it's assumed to be `None`.
            formatter: Custom formatter function. It should accept a dictionary
                of metric result attributes and an attribute name, and return
                a formatted attribute value.
            max_rows: Maximum number of rows to convert.
                If `None`, the default value will be used.
                If `0` or less, all rows will be converted.
            align: Column alignment mode:

                - `"auto"`: left-align keys in `default_text_keys`,
                  right-align all other keys.
                - `"left"`: left-align all columns.
                - `"right"`: right-align all columns.

                If `None`, the default value will be used.
            table_format: Output table format:

                - `"plain"`: plain text table.
                - `"markdown"`: Markdown table.

        Returns:
            A table with results rendered as string.
        """
        if keys is None:
            keys = self.default_keys
        if max_rows is None:
            max_rows = self.default_max_rows
        align = (
            self.default_align
            if align is None
            else check_scalar(align, "align", typ=str, in_={"auto", "left", "right"})
        )
        table_format = check_scalar(
            table_format,
            "table_format",
            typ=str,
            in_={"plain", "markdown"},
        )

        left_aligned_keys: set[str]
        if align == "auto":
            left_aligned_keys = set(self.default_text_keys)
        elif align == "left":
            left_aligned_keys = set(keys)
        else:
            left_aligned_keys = set()

        def justify(key: str, val: str, fillchar: str = " ") -> str:
            if key in left_aligned_keys:
                return val.ljust(widths[key], fillchar)
            return val.rjust(widths[key], fillchar)

        pretty_dicts, widths, key_labels = self._to_pretty_dicts(
            keys,
            formatter,
            max_rows=max_rows,
            escape_markdown=table_format == "markdown",
        )
        if table_format == "plain":
            rows = [" ".join(justify(key, key) for key in keys).rstrip()]
            rows.extend(
                " ".join(justify(key, pretty_dict[key]) for key in keys).rstrip()
                for pretty_dict in pretty_dicts
            )
            return "\n".join(rows)

        rows = [
            f"| {' | '.join(justify(key, key_labels[key]) for key in keys)} |",
            f"| {' | '.join(justify(key, ':', '-') for key in keys)} |",
        ]
        rows.extend(
            f"| {' | '.join(justify(key, pretty_dict[key]) for key in keys)} |"
            for pretty_dict in pretty_dicts
        )
        return "\n".join(rows)


    def to_markdown(
        self,
        keys: Sequence[str] | None = None,
        formatter: Callable[[dict[str, object], str], str] = get_and_format_num,
        *,
        max_rows: int | None = None,
        align: Literal["auto", "left", "right"] | None = None,
    ) -> str:
        """Convert the object to a Markdown table.

        This is a convenience wrapper around `to_string(table_format="markdown")`.

        Args:
            keys: Keys to convert. If a key is not defined in the dictionary
                it's assumed to be `None`.
            formatter: Custom formatter function. It should accept a dictionary
                of metric result attributes and an attribute name, and return
                a formatted attribute value.
            max_rows: Maximum number of rows to convert.
                If `None`, the default value will be used.
                If `0` or less, all rows will be converted.
            align: Column alignment mode:

                - `"auto"`: left-align keys in `default_text_keys`,
                  right-align all other keys.
                - `"left"`: left-align all columns.
                - `"right"`: right-align all columns.

                If `None`, the default value will be used.

        Returns:
            A table with results rendered as Markdown.
        """
        return self.to_string(
            keys,
            formatter,
            max_rows=max_rows,
            align=align,
            table_format="markdown",
        )


    def to_html(
        self,
        keys: Sequence[str] | None = None,
        formatter: Callable[[dict[str, object], str], str] = get_and_format_num,
        *,
        max_rows: int | None = None,
        align: Literal["auto", "left", "right"] | None = None,
        indent: str | None = None,
    ) -> str:
        """Convert the object to HTML.

        Default formatting rules:

        - If a name starts with `"rel_"` or equals to `"power"` consider it
            a percentage value. Round percentage values to 2 significant digits,
            multiply by `100` and add `"%"`.
        - Round other values to 3 significant values.
        - If value is less than `0.001` or is greater than or equal to `10_000_000`,
            format it in exponential presentation.
        - If a name ends with `"_ci"`, consider it a confidence interval.
            Look up for attributes `"{name}_lower"` and `"{name}_upper"`,
            and format the interval as `"[{lower_bound}, {upper_bound}]"`.

        Args:
            keys: Keys to convert. If a key is not defined in the dictionary
                it's assumed to be `None`.
            formatter: Custom formatter function. It should accept a dictionary
                of metric result attributes and an attribute name, and return
                a formatted attribute value.
            max_rows: Maximum number of rows to convert.
                If `None`, the default value will be used.
                If `0` or less, all rows will be converted.
            align: Column alignment mode:

                - `"auto"`: left-align keys in `default_text_keys`,
                  right-align all other keys.
                - `"left"`: left-align all columns.
                - `"right"`: right-align all columns.

                If `None`, the default value will be used.
            indent: Whitespace to insert for each indentation level. If `None`,
                do not indent.

        Returns:
            A table with results rendered as HTML.
        """
        if keys is None:
            keys = self.default_keys
        if max_rows is None:
            max_rows = self.default_max_rows
        align = (
            self.default_align
            if align is None
            else check_scalar(align, "align", typ=str, in_={"auto", "left", "right"})
        )

        def get_cell_attrs(key: str) -> dict[str, str]:
            if align == "auto" and key in self.default_text_keys:
                return {"style": "text-align: left;"}
            return {}

        table = ET.Element(
            "table",
            {
                "class": "dataframe",
                "style": f"text-align: {'left' if align == 'left' else 'right'};",
            },
        )
        thead = ET.SubElement(table, "thead")
        thead_tr = ET.SubElement(thead, "tr")
        for key in keys:
            th = ET.SubElement(thead_tr, "th", get_cell_attrs(key))
            th.text = key
        tbody = ET.SubElement(table, "tbody")
        for pretty_dict in self.to_pretty_dicts(keys, formatter, max_rows=max_rows):
            tr = ET.SubElement(tbody, "tr")
            for key in keys:
                td = ET.SubElement(tr, "td", get_cell_attrs(key))
                td.text = pretty_dict[key]
        if indent is not None:
            ET.indent(table, space=indent)
        return ET.tostring(table, encoding="unicode", method="html")


    def with_defaults(
        self,
        *,
        keys: Sequence[str] | None = None,
        max_rows: int | None = None,
        align: Literal["auto", "left", "right"] | None = None,
    ) -> Self:
        """Copies the object and sets the new default parameters.

        Args:
            keys: New default `keys` for the methods `to_pretty_dicts`, `to_string`,
                `to_markdown`, and `to_html`.
            max_rows: New default `max_rows` for the methods `to_pretty_dicts`,
                `to_string`, `to_markdown`, and `to_html`.
            align: New default `align` for the methods `to_string`, `to_markdown`,
                and `to_html`.

        Returns:
            A copy of the object with the new default parameters.
        """
        new_instance = self.__class__.__new__(self.__class__)
        new_instance.__dict__.update(self.__dict__)
        new_instance._cache = None
        if keys is not None:
            new_instance.default_keys = keys
        if max_rows is not None:
            new_instance.default_max_rows = max_rows
        if align is not None:
            new_instance.default_align = check_scalar(
                align,
                "align",
                typ=str,
                in_={"auto", "left", "right"},
            )
        return new_instance


    def with_keys(self, keys: Sequence[str]) -> Self:
        """Copies the object and sets the new default `keys`.

        Args:
            keys: New default `keys` for the methods `to_pretty_dicts`, `to_string`,
                `to_markdown`, and `to_html`.

        Returns:
            A copy of the object with the new default `keys`.
        """
        return self.with_defaults(keys=keys)


    def with_max_rows(self, max_rows: int) -> Self:
        """Copies the object and sets the new default `max_rows`.

        Args:
            max_rows: New default `max_rows` for the methods `to_pretty_dicts`,
                `to_string`, `to_markdown`, and `to_html`.

        Returns:
            A copy of the object with the new default `max_rows`.
        """
        return self.with_defaults(max_rows=max_rows)


    def _to_pretty_dicts(
        self,
        keys: Sequence[str] | None = None,
        formatter: Callable[[dict[str, object], str], str] = get_and_format_num,
        *,
        max_rows: int | None = None,
        escape_markdown: bool,
    ) -> tuple[list[dict[str, str]], dict[str, int], dict[str, str]]:
        if keys is None:
            keys = self.default_keys
        if max_rows is None:
            max_rows = self.default_max_rows

        dicts = self.to_dicts()
        if max_rows <= 0 or len(dicts) <= max_rows:
            return _format_pretty_dicts(
                dicts,
                keys,
                formatter,
                escape_markdown=escape_markdown,
            )

        bottom = max_rows // 2
        top = max_rows - bottom
        top_dicts, widths, key_labels = _format_pretty_dicts(
            dicts[:top],
            keys,
            formatter,
            escape_markdown=escape_markdown,
        )
        ellipsis_dicts, widths, key_labels = _format_pretty_dicts(
            (dict.fromkeys(keys, "…"),),
            keys,
            lambda data, key: str(data[key]),
            escape_markdown=escape_markdown,
            key_labels=key_labels,
            widths=widths,
        )
        bottom_dicts: list[dict[str, str]] = []
        if bottom > 0:
            bottom_dicts, widths, key_labels = _format_pretty_dicts(
                dicts[-bottom:],
                keys,
                formatter,
                escape_markdown=escape_markdown,
                key_labels=key_labels,
                widths=widths,
            )
        return top_dicts + ellipsis_dicts + bottom_dicts, widths, key_labels


    def _mime_(self) -> tuple[str, str]:
        """Object representation for marimo notebooks."""
        try:
            import marimo as mo  # noqa: PLC0415

            pretty_dicts: list[dict[str, Any]] = self.to_pretty_dicts(max_rows=0)
            n_rows = len(pretty_dicts)

            text_justify_columns: dict[str, Literal["left", "center", "right"]]
            if self.default_align == "left":
                text_justify_columns = dict.fromkeys(self.default_keys, "left")
            elif self.default_align == "right":
                text_justify_columns = dict.fromkeys(self.default_keys, "right")
            else:
                text_justify_columns = {
                    key: "left" if key in self.default_text_keys else "right"
                    for key in self.default_keys
                }

            return mo.ui.table(
                pretty_dicts,
                selection=None,
                pagination=self.default_max_rows > 0 and n_rows > self.default_max_rows,
                page_size=self.default_max_rows
                    if self.default_max_rows > 0 and n_rows > self.default_max_rows
                    else None,
                text_justify_columns=text_justify_columns,
            )._mime_()
        except Exception:  # noqa: BLE001
            return "text/html", self._repr_html_()


    @_cache_method
    def _repr_html_(self) -> str:
        """Object HTML representation."""
        return self.to_html()

    @_cache_method
    def __repr__(self) -> str:
        """Object representation."""
        return self.__str__()

    @_cache_method
    def __str__(self) -> str:
        """Object string representation."""
        return self.to_string()


class ReprMixin:
    """A mixin class that provides a method for generating a string representation.

    Representation string is generated based on parameters values saved in attributes.
    """
    def __repr__(self) -> str:
        """Object representation."""
        if self.__class__.__init__ is object.__init__:
            return f"{self.__class__.__name__}()"

        parameters = tuple(
            parameter
            for parameter in inspect.signature(
                self.__class__.__init__,
            ).parameters.values()
            if parameter.name != "self"
            and parameter.kind != inspect.Parameter.VAR_KEYWORD
        )
        has_var_positional = any(
            parameter.kind == inspect.Parameter.VAR_POSITIONAL
            for parameter in parameters
        )
        values = []
        for parameter in parameters:
            value = getattr(self, parameter.name)
            if parameter.kind == inspect.Parameter.VAR_POSITIONAL:
                values.extend(repr(item) for item in value)
            elif (
                parameter.kind == inspect.Parameter.POSITIONAL_ONLY
                or (
                    has_var_positional
                    and parameter.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
                )
            ):
                values.append(repr(value))
            else:
                values.append(f"{parameter.name}={value!r}")
        return f"{self.__class__.__name__}({', '.join(values)})"


def _format_pretty_dicts(
    dicts: Sequence[dict[str, Any]],
    keys: Sequence[str],
    formatter: Callable[[dict[str, object], str], str],
    *,
    escape_markdown: bool = False,
    key_labels: dict[str, str] | None = None,
    widths: dict[str, int] | None = None,
) -> tuple[list[dict[str, str]], dict[str, int], dict[str, str]]:
    if key_labels is None:
        key_labels = {
            key: _escape_markdown(key) if escape_markdown else key
            for key in keys
        }
    if widths is None:
        min_width = 3 if escape_markdown else 0
        widths = {key: max(min_width, len(key_labels[key])) for key in keys}

    pretty_dicts: list[dict[str, str]] = []
    for data in dicts:
        pretty_dict: dict[str, str] = {}
        for key in keys:
            value = formatter(data, key)
            if escape_markdown:
                value = _escape_markdown(value)
            pretty_dict[key] = value
            widths[key] = max(widths[key], len(value))
        pretty_dicts.append(pretty_dict)

    return pretty_dicts, widths, key_labels


def _escape_markdown(text: str) -> str:
    """Escape text for Markdown table rendering."""
    return text.replace("\\", "\\\\").replace("|", "\\|").replace("\n", "<br>")
