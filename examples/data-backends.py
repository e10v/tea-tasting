# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "ibis-framework[duckdb]",
#     "marimo",
#     "polars",
#     "tea-tasting",
# ]
# [tool.marimo.display]
# cell_output = "below"
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App()


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Data backends

    ## Intro

    tea-tasting supports a wide range of data backends such as BigQuery, ClickHouse, PostgreSQL, Snowflake, Trino, and many other backends supported by [Ibis](https://github.com/ibis-project/ibis). Ibis is a DataFrame API to various data backends.

    Many statistical tests, such as t-test and z-test, require only aggregated data for analysis. For these tests, tea-tasting retrieves only aggregated statistics like mean and variance instead of downloading all detailed data.

    For example, if the raw experimental data are stored in ClickHouse, it's faster and more efficient to calculate counts, averages, variances, and covariances directly in ClickHouse rather than fetching granular data and performing aggregations in a Python environment.

    tea-tasting also accepts dataframes supported by [Narwhals](https://github.com/narwhals-dev/narwhals): cuDF, Daft, Dask, DuckDB, Modin, pandas, Polars, PyArrow, PySpark. Narwhals is a compatibility layer between dataframe libraries.

    This guide:

    - Shows how to use tea-tasting with a data backend of your choice for the analysis of an experiment.
    - Explains some internals of how tea-tasting uses Ibis to work with data backends.

    ## Demo database

    /// admonition | Note

    This guide uses [DuckDB](https://github.com/duckdb/duckdb), an in-process analytical database, and [Polars](https://github.com/pola-rs/polars) as example backends. Ibis is optional in tea-tasting, so install Ibis with the DuckDB extra and Polars in addition to tea-tasting to reproduce the examples:

    ```bash
    uv add 'ibis-framework[duckdb]' polars
    ```

    ///

    First, let's prepare a demo database:
    """)


@app.cell
def _():
    import duckdb
    import ibis
    import polars as pl
    import tea_tasting as tt

    users_data = tt.make_users_data(rng=42)
    con = ibis.duckdb.connect()
    con.create_table("users_data", users_data)
    return con, duckdb, ibis, pl, tt, users_data


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In the example above:

    - Function `tt.make_users_data` returns a PyArrow Table with example experimental data.
    - Function `ibis.duckdb.connect` creates an in-process DuckDB database.
    - Method `con.create_table` creates and populates a table in the database based on the PyArrow Table.

    See the [Ibis documentation on how to create connections](https://ibis-project.org/reference/connection) to other data backends.

    ## Querying experimental data

    The `con.create_table` method in the example above returns an Ibis Table that can already be used for experiment analysis. But let's see how to use an SQL query to create an Ibis Table:
    """)


@app.cell
def _(con):
    data = con.sql("select * from users_data")
    data
    return (data,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    It's a very simple query. In the real world, you might need to use joins, aggregations, and CTEs to get the data. You can define any SQL query supported by your data backend and use it to create an Ibis Table.

    Keep in mind that tea-tasting assumes that:

    - Data is grouped by randomization units, such as individual users.
    - There is a column indicating the variant of the A/B test (typically labeled as A, B, etc.).
    - All necessary columns for metric calculations (like the number of orders, revenue, etc.) are included in the table.

    Ibis Table is a lazy object. It doesn't fetch the data when created. You can use Ibis DataFrame API to query the table and fetch the result:
    """)


@app.cell
def _(data, ibis):
    ibis.options.interactive = True
    print(data.head(5))

    ibis.options.interactive = False


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Ibis example

    To better understand what Ibis does, let's consider the example with grouping and aggregation by variants:
    """)


@app.cell
def _(data):
    aggr_data = data.group_by("variant").aggregate(
        sessions_per_user=data.sessions.mean(),
        orders_per_session=data.orders.mean() / data.sessions.mean(),
        orders_per_user=data.orders.mean(),
        revenue_per_user=data.revenue.mean(),
    )
    aggr_data
    return (aggr_data,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    `aggr_data` is another Ibis Table defined as a query over the previously defined `data`. Let's fetch the result:
    """)


@app.cell
def _(aggr_data, ibis):
    ibis.options.interactive = True
    print(aggr_data)

    ibis.options.interactive = False


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Internally, Ibis compiles a Table to an SQL query supported by the backend:
    """)


@app.cell
def _(aggr_data):
    print(aggr_data.compile(pretty=True))


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    See [Ibis documentation](https://ibis-project.org/tutorials/getting_started) for more details.

    ## Experiment analysis

    The example above shows how to query metric averages. But for statistical inference, this is not enough. For example, t-test and z-test also require the number of rows and variances. Additionally, analysis of ratio metrics and variance reduction with CUPED require covariances.

    Querying all the required statistics manually can be a daunting and error-prone task. But don't worry—tea-tasting does this work for you. You just need to specify the metrics:
    """)


@app.cell
def _(data, tt):
    experiment = tt.Experiment(
        sessions_per_user=tt.Mean("sessions"),
        orders_per_session=tt.RatioOfMeans("orders", "sessions"),
        orders_per_user=tt.Mean("orders"),
        revenue_per_user=tt.Mean("revenue"),
    )
    result = experiment.analyze(data)
    result
    return (experiment,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In the example above, tea-tasting fetches all the required statistics with a single query and then uses them to analyze the experiment.

    Some statistical methods, like bootstrap, require granular data for analysis. In this case, tea-tasting fetches the detailed data as well.

    ## Null values in aggregation queries

    By default, each metric based on aggregated statistics uses only rows with non-null values in all the columns it requires. For example, a user with a known number of orders and a missing number of sessions contributes to `orders_per_user` but not to `orders_per_session`.

    Use `aggr_nulls` in `Experiment.analyze` or `Experiment.solve_power` to control how tea-tasting queries these statistics.

    - `"auto"` (default) uses one query when all metrics require the same set of columns. For different sets of columns, the first query computes shared statistics and counts complete rows for each set. If any counts differ from the total row count, a second query recomputes statistics for the affected sets only.
    - `"complete_cases"` excludes incomplete rows separately for each set of columns in a single query. Choose this option if you expect nulls or want to avoid a second query.
    - `"assume_no_nulls"` computes shared statistics in a single query without checking for nulls. Use this option only if you know that all required values are present. Otherwise, counts and statistics can refer to different rows and give incorrect results.

    For example, to handle nulls in one aggregation query, use `"complete_cases"`.
    """)


@app.cell
def _(data, experiment):
    result_complete = experiment.analyze(data, aggr_nulls="complete_cases")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    You can change the default with [`tt.set_config`](https://tea-tasting.e10v.me/api/config/#tea_tasting.config.set_config) or [`tt.config_context`](https://tea-tasting.e10v.me/api/config/#tea_tasting.config.config_context). The setting applies when tea-tasting reads aggregated statistics, including when you analyze a metric directly. It has no effect on granular data or precomputed statistics.

    ## Example with CUPED

    An example of a slightly more complicated analysis using variance reduction with CUPED:
    """)


@app.cell
def _(con, tt):
    users_data_cuped = tt.make_users_data(rng=42, covariates=True)
    con.create_table("users_data_cuped", users_data_cuped)

    data_cuped = con.sql("select * from users_data_cuped")
    experiment_cuped = tt.Experiment(
        sessions_per_user=tt.Mean("sessions", "sessions_covariate"),
        orders_per_session=tt.RatioOfMeans(
            numer="orders",
            denom="sessions",
            numer_covariate="orders_covariate",
            denom_covariate="sessions_covariate",
        ),
        orders_per_user=tt.Mean("orders", "orders_covariate"),
        revenue_per_user=tt.Mean("revenue", "revenue_covariate"),
    )
    result_cuped = experiment_cuped.analyze(data_cuped)
    result_cuped


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Polars example

    Here’s an example of how to analyze data using a Polars DataFrame:
    """)


@app.cell
def _(experiment, pl, users_data):
    data_polars = pl.DataFrame(users_data)
    experiment.analyze(data_polars)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## DuckDB relation example

    Here’s an example of how to analyze data using a DuckDB relation directly:
    """)


@app.cell
def _(duckdb, experiment, users_data):
    data_duckdb = duckdb.from_arrow(users_data)
    experiment.analyze(data_duckdb)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
 
    """)


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
