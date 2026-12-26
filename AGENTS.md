# AGENTS

## Project structure

- `docs/` contains documentation built with Material for MkDocs.
- `examples/` contains marimo notebooks generated from `docs/*.md`. The notebooks are excluded from linting and type checking. Don't edit them directly.
- `src/_internal/` contains the marimo example generator and Markdown extensions.
- `src/tea_tasting/` contains the public package.
    - `src/tea_tasting/metrics/` defines built-in metrics and their base classes.
    - `src/tea_tasting/backends/` contains the data backend adapters.
        - `_executor.py` runs queries through the DB-API.
        - `base.py` defines the backend protocol and shared aggregation helpers.
        - `ibis.py` adapts Ibis tables.
        - `narwhals.py` adapts Narwhals-compatible frames.
        - `sql.py` adapts SQL data sources.
    - `src/tea_tasting/aggr.py` defines the `Aggregates` container for counts, means, variances, and covariances. It uses the delta method to estimate the variance and covariance of ratio metrics.
    - `src/tea_tasting/config.py` defines user-configurable defaults for other modules.
    - `src/tea_tasting/data.py` handles aggregation column specifications, selects backends, and reads aggregates, granular data, and variants.
    - `src/tea_tasting/datasets.py` generates simulated data.
    - `src/tea_tasting/experiment.py` defines `Experiment` (`analyze`, `solve_power`, `simulate`) and the result classes.
    - `src/tea_tasting/multiplicity.py` implements corrections for multiple testing.
    - `src/tea_tasting/utils/` contains shared utilities.
        - `checks.py` validates parameters.
        - `display.py` provides result formatting, rendering, and `repr` mixins.
        - `num.py` provides numeric wrappers and handles division by zero.
    - `src/tea_tasting/version.py` reads the package version from `src/tea_tasting/_version.txt`.
- `tests/` mirrors `src/tea_tasting/` and contains pytest unit tests.

## Code style

- Follow PEP 8 and the Google Python Style Guide. When they disagree, follow Ruff, ty, and local conventions.
- Use `uv run ruff check` instead of `pylint` and `uv run ty check` instead of `pytype`.
- Follow Ruff's isort rules. Sort imports within sections and leave two blank lines after imports.
- Tests in `tests/` should cover 100% of the code in `src/tea_tasting/`.
- Limit lines to 88 characters. Prefer single-line expressions when readable.
- Don't split expressions solely because of trailing `# noqa` or `# ty: ignore` comments if Ruff permits them.
- Prefer defining high-level operations before implementation details.
- Avoid unnecessary wrappers, intermediate variables, repeated expressions, and redundant function calls.
- Don't duplicate validation, normalization, sorting, or filtering handled elsewhere.
- Avoid materializing iterables or creating intermediate collections unnecessarily.
- Keep design, naming, and definition order consistent across similar implementations unless there's a clear reason to deviate.
- Prefer pure functions and deterministic numeric behavior.

## Blank lines

- Avoid blank lines inside function and method bodies of 10 lines or fewer, excluding docstrings.
- Leave one blank line between related functions or methods if neither body contains blank lines. Otherwise, leave two blank lines. Ignore docstrings when applying this rule.
- Always leave one blank line between overloads and before their implementation.
- Leave two blank lines between top-level class definitions.

## Type annotations

- Use accurate, narrow type annotations in all modules, including tests and internal tools.
- Use overloads when return types depend on argument types.
- Avoid adding runtime checks or duplicating logic solely to satisfy the type checker.
- Use correct annotations whenever possible. Prefer `# ty: ignore[<rule>]` over `cast` or overly complex fixes.

## Test organization and design

- In test modules, define supporting classes, fixtures, tests, and private helpers in that order.
- Order fixtures by dependency. Arrange tests in the same order as the code they cover.
- Name tests after the class or function being tested, followed by the behavior or scenario.
- Test required behavior without relying on incidental implementation details.
- Avoid redundant tests and assertions.
- Use fixtures to avoid duplicating setup or calculations for expected results.
- Avoid unnecessarily large parameter matrices.
- Avoid query assertions that depend on internal aliases.
- Avoid unnecessary data conversions and simulation iterations.

## Documentation style

- For guides and docstrings, follow the Microsoft Writing Style Guide and the Google developer documentation style guide.
- Write Google-style docstrings for public classes, functions, and methods. Tests, generated examples, and internal modules (`src/_internal/*`) are exempt.
- If a class defines `__init__`, document the class in the `__init__` docstring and suppress `D101` if Ruff reports it. Otherwise, use a class docstring.
- Don't add docstrings to private functions or methods.
- Don't wrap lines in Markdown files (`*.md`) to meet a length limit.

## Python checks

After creating or updating Python modules, run these checks and fix any errors.

- Run tests with `uv run coverage run -m pytest`.
- Then check coverage with `uv run coverage report -m`.
- Run all doctests with `uv run pytest --doctest-continue-on-failure --doctest-glob=*.md --doctest-modules --ignore=examples/ --ignore=tests/ --ignore-glob=src/_*`.
- Lint the code with `uv run ruff check`.
- Check types with `uv run ty check`.

Don't run a code formatter. Lint fixes with `uv run ruff check --fix` are allowed.

## Documentation checks

After creating or updating Markdown files, run these checks and fix any errors.

- Run Markdown doctests with `uv run pytest --doctest-continue-on-failure --doctest-glob=*.md --ignore=tests/`.
- Run `uv run src/_internal/sync_readme.py --check` to verify that `docs/index.md` matches `README.md`.
- Run `uv run src/_internal/sync_examples.py --check` to verify that the examples match the guides.
- Lint Markdown files with `markdownlint-cli2 "*.md" "docs/*.md" "examples/*.md"`.

## Commits

- Don't stage, commit, or push changes unless explicitly asked.
- When asked for a commit message, follow Conventional Commits and omit the optional scope. Prefer a single concise line.

## Code review

- For each finding, assess how likely users are to encounter the issue at that stage of the analysis, given real-world data and documented use cases.
- Omit issues that users are very unlikely to encounter.
