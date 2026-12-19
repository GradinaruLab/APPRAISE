"""Planning estimates for submitting an existing protein panel from Colab."""

import math

from . import japanfold

# Single-assignment CU/hour measurements. Google displays the current account rate in Resources.
# https://github.com/jouyang4/AgenticColab#readme
GPU_OPTIONS = (
    ("T4", "15 GiB · small complexes", 1.07),
    ("L4", "22.5 GiB · more memory", 1.54),
    ("A100", "40 GiB · longer complexes", 5.30),
)


def estimates(
    binders,
    receptor,
    repeats,
    *,
    backend,
    parallel,
    cap,
    hosted_model="esmfold2-fast",
    quote_client=None,
    quote_hosted=True,
    self_pairs=False,
    acceleration=None,
):
    lengths = sorted((len(sequence.replace(":", "")) for sequence in binders.values()), reverse=True)
    n = len(lengths)
    if not n or not 1 <= repeats <= 5:
        raise ValueError("Supply at least one binder and one to five predictions per chain order.")
    jobs = n * n if self_pairs else max(1, n * (n - 1))
    count = jobs * repeats
    maximum = len(receptor.replace(":", "")) + (2 * lengths[0] if self_pairs else sum(lengths[:2]))
    allowed, micros = japanfold.limits(parallel, cap)
    quote = None
    problem = None
    if quote_hosted:
        try:
            quote = japanfold.quote(
                quote_client or japanfold.Client(), hosted_model, maximum, count, allowed, micros
            )
        except japanfold.JapanFoldIssue as exc:
            problem = str(exc)
    # Budget all GPUs at measured T4 speed until a run supplies its own timing.
    # Longer inputs use an explicit quadratic planning allowance above the 554-residue benchmark.
    length_factor = max(1.0, (maximum / 554) ** 2)
    # The CUDA estimate allows about a minute per cached prediction plus scoring.
    # Keep the setup allowance for compilation and first-use weight downloads.
    baseline = 5.0
    if backend == "esmfold2-fast":
        baseline = 1.1 if acceleration == "cuda" else 5.7
    minutes = baseline * length_factor
    local_hours = ((10 + count * minutes * 0.75) / 60, (30 + count * minutes * 1.5) / 60)
    gpus = [
        dict(
            gpu=gpu,
            use=use,
            cu_per_hour=rate,
            hours=local_hours,
            compute_units=tuple(hours * rate for hours in local_hours),
        )
        for gpu, use, rate in GPU_OPTIONS
    ]
    hosted_hours = None
    effective = None
    if quote and quote["estimated_total_usd"] is not None:
        reserve = quote["reserve_micros_per_job"]
        effective = min(count, allowed, micros // max(1, reserve))
        lanes = effective or min(count, allowed)
        seconds = quote["estimated_total_usd"] / count / quote["rate_usd_per_processor_hour"] * 3600
        waves = math.ceil(count / lanes)
        hosted_hours = (
            (waves * (seconds + 5) + 3 * count) / 3600,
            (waves * (2 * seconds + 20) + 8 * count) / 3600,
        )
    return dict(
        binders=n,
        jobs=jobs,
        predictions=count,
        measurements=count * (2 if self_pairs else min(2, n)),
        comparisons=n * (n - 1) // 2,
        max_residues=maximum,
        gpus=gpus,
        hosted_quote=quote,
        quote_error=problem,
        hosted_hours=hosted_hours,
        effective_parallel=effective,
        local_hours=local_hours,
    )


def duration(hours):
    if hours is None:
        return "Unavailable"

    def format_time(h):
        if h < 1:
            return f"{max(1, math.ceil(h * 60))} min"
        return f"{h:.1f} h" if h < 48 else f"{h / 24:.1f} days"

    return "–".join(format_time(h) for h in hours)
