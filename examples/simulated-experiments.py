# /// script
# requires-python = ">=3.12"
# dependencies = [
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
    # Simulated experiments

    ## Intro

    In tea-tasting, you can run multiple simulated A/A or A/B tests. You can let tea-tasting split the data into control and treatment groups or supply a function that generates the groups for each simulation. In an A/A test, both groups receive the same treatment.

    A/A tests are useful for identifying potential issues before conducting the actual A/B test. Treatment simulations are great for power analysis—especially when you need a specific uplift distribution or when an analytical formula doesn’t exist.

    /// admonition | Note

    This guide uses [Polars](https://github.com/pola-rs/polars) and [marimo](https://github.com/marimo-team/marimo). Install these packages in addition to tea-tasting to reproduce the examples:

    ```bash
    uv add polars marimo
    ```

    ///

    ## Running A/A tests

    First, let's prepare the data without any uplift and drop the `"variant"` column.
    """)


@app.cell
def _():
    import polars as pl
    import tea_tasting as tt

    data = (
        tt.make_users_data(rng=42, orders_uplift=0, revenue_uplift=0)
        .drop_columns("variant")
    )
    data
    return data, pl, tt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    To run A/A tests, first define the metrics for the experiment, then call the [`simulate`](https://tea-tasting.e10v.me/api/experiment/#tea_tasting.experiment.Experiment.simulate) method, providing the data and the number of simulations as arguments.
    """)


@app.cell
def _(data, tt):
    experiment = tt.Experiment(
        sessions_per_user=tt.Mean("sessions"),
        orders_per_session=tt.RatioOfMeans("orders", "sessions"),
        orders_per_user=tt.Mean("orders"),
        revenue_per_user=tt.Mean("revenue"),
        n_users=tt.SampleRatio(),
    )
    results = experiment.simulate(data, 100, rng=42)
    results_data = results.to_polars()
    results_data.select(
        "metric",
        "control",
        "treatment",
        "rel_effect_size",
        "rel_effect_size_ci_lower",
        "rel_effect_size_ci_upper",
        "pvalue",
    )
    return experiment, results_data


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    When you pass a table from a [supported data backend](https://tea-tasting.e10v.me/data-backends/) to `simulate`, tea-tasting converts it to a PyArrow Table and randomly assigns rows to variants for each simulation. It ignores any existing variant column. You can't pass precomputed aggregates directly because they don't contain the individual rows needed for a new split.

    The method returns an instance of the [`SimulationResults`](https://tea-tasting.e10v.me/api/experiment/#tea_tasting.experiment.SimulationResults) class, which contains the results of all simulations for all metrics. The resulting object provides serialization methods similar to those of experiment results, including `to_dicts`, `to_arrow`, `to_pandas`, `to_polars`, `to_pretty_dicts`, `to_string`, `to_markdown`, `to_html`.

    For instance, we can now calculate the proportion of rejected null hypotheses, using various significance levels (`alpha`). In A/A tests, it estimates the type I error rate.
    """)


@app.cell
def _(pl, results_data):
    def null_rejected(
        results_data: pl.DataFrame,
        alphas: tuple[float, ...] = (0.01, 0.02, 0.05),
    ) -> pl.DataFrame:
        return results_data.group_by("metric", maintain_order=True).agg(
            pl.col("pvalue").le(alpha).mean().alias(f"null_rejected_{alpha}")
            for alpha in alphas
        )

    null_rejected(results_data)
    return (null_rejected,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    100 simulations, as in the example above, produce a very rough estimate. In practice, a larger number of simulations, such as the default `10_000`, is recommended.

    ## Simulating experiments with treatment

    To simulate experiments with treatment, define a treatment function that takes data in the form of a PyArrow Table and returns a PyArrow Table with the modified data:
    """)


@app.cell
def _(data, experiment, null_rejected):
    import pyarrow as pa
    import pyarrow.compute as pc

    def treat(data: pa.Table) -> pa.Table:
        return (
            data.drop_columns(["orders", "revenue"])
            .append_column("orders", pc.multiply(data["orders"], pa.scalar(1.1)))
            .append_column("revenue", pc.multiply(data["revenue"], pa.scalar(1.1)))
        )

    results_treat = experiment.simulate(data, 100, rng=42, treat=treat)
    null_rejected(results_treat.to_polars())
    return (treat,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In the example above, we've defined a function that increases the number of orders and the revenue by 10%. For these metrics, the proportion of rejected null hypotheses is an estimate of statistical power.

    ## Using a function instead of static data

    To generate data for each simulation, pass a function that accepts a `numpy.random.Generator` as a keyword argument named `rng`. If the function returns a table with a variant column, tea-tasting uses that split. If the table has no variant column, tea-tasting randomly assigns rows to variants using `ratio`.

    If all metrics use aggregated statistics, the function can also return a mapping from variant IDs to [`Aggregates`](https://tea-tasting.e10v.me/api/aggr/#tea_tasting.aggr.Aggregates). In this case, keep the defaults `ratio=1` and `treat=None`. The function supplies the split and any treatment effect.

    As an example, let's use the `make_users_data` function.
    """)


@app.cell
def _(experiment, null_rejected, tt):
    results_data_gen = experiment.simulate(tt.make_users_data, 100, rng=42)
    null_rejected(results_data_gen.to_polars())


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    On each iteration, tea-tasting calls `make_users_data` with a new random number generator and uses the returned data for the analysis of the experiment. The data returned by `make_users_data` already contains the `"variant"` column, so tea-tasting reuses that split. By default, `make_users_data` also adds the treatment uplift, and you can see it in the proportion of rejected null hypotheses.

    ## Tracking progress

    To track the progress of simulations with [`tqdm`](https://github.com/tqdm/tqdm) or [`marimo.status.progress_bar`](https://docs.marimo.io/api/status/#progress-bar), use the `progress` parameter.
    """)


@app.cell
def _(data, experiment, mo):
    results_progress = experiment.simulate(
        data,
        100,
        rng=42,
        progress=mo.status.progress_bar,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Parallel execution

    /// admonition | Note

    The code below won't work in the [marimo online playground](https://docs.marimo.io/guides/publishing/playground/) as it relies on the `multiprocessing` module which is currently [not supported](https://docs.marimo.io/guides/wasm/#limitations) by WASM notebooks. [WASM notebooks](https://docs.marimo.io/guides/wasm/) are the marimo notebooks that run entirely in the browser.

    The code also won't work on Windows because it uses the `"fork"` multiprocessing start method, which is only available on POSIX systems. This start method lets worker processes inherit functions defined in the current notebook session. Windows uses the `"spawn"` start method, where worker processes must import those functions from a Python module.

    ///

    To speed up simulations and run them in parallel, use the `map_` parameter with an alternative mapping function.
    """)


@app.cell
def _(data, experiment, mo, treat):
    import concurrent.futures
    import multiprocessing as mp

    ctx = mp.get_context("fork")
    with concurrent.futures.ProcessPoolExecutor(mp_context=ctx) as executor:
        results_parallel = experiment.simulate(
            data,
            100,
            rng=42,
            treat=treat,
            batch_size=10,
            map_=executor.map,
            progress=mo.status.progress_bar,
        )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    As an alternative to [`concurrent.futures.ProcessPoolExecutor`](https://docs.python.org/3/library/concurrent.futures.html#processpoolexecutor), you can use the `map`, `imap`, or `imap_unordered` methods of [`multiprocessing.pool.Pool`](https://docs.python.org/3/library/multiprocessing.html#module-multiprocessing.pool).

    For cross-platform multiprocessing, put the simulation code in a Python module or script, define the treatment function and any data generator at the top level of that module, and start the process pool inside an `if __name__ == "__main__":` block. This makes the functions importable by worker processes that use the `"spawn"` or `"forkserver"` start methods.

    Other options for parallel execution include:

    - [`concurrent.futures.ThreadPoolExecutor`](https://docs.python.org/3/library/concurrent.futures.html#threadpoolexecutor): avoids multiprocessing importability issues because threads run in the same process. Speedups depend on how much work releases the global interpreter lock (GIL).
    - [`concurrent.futures.InterpreterPoolExecutor`](https://docs.python.org/3/library/concurrent.futures.html#interpreterpoolexecutor): available in Python 3.14 or later and can run Python code on multiple cores. It still serializes callables and arguments.
    - [`joblib`](https://joblib.readthedocs.io/): provides process-based parallelism with serialization that can work better for interactive workflows.
    - Distributed engines such as [Dask](https://distributed.dask.org/en/stable/api.html#distributed.Client.map) or [Ray](https://docs.ray.io/en/latest/ray-core/api/doc/ray.util.ActorPool.map.html#ray.util.ActorPool.map): useful when simulations need to run across many workers or machines.
    """)


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


if __name__ == "__main__":
    app.run()
