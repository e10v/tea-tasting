"""Useful functions and classes."""

from tea_tasting.utils.checks import auto_check, check_scalar
from tea_tasting.utils.collections import _ReadOnlyMapping
from tea_tasting.utils.display import (
    DictsReprMixin,
    ReprMixin,
    _cache_method,
    format_num,
    get_and_format_num,
)
from tea_tasting.utils.num import Float, Int, Numeric, div, numeric
