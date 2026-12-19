"""Command-line interface to the shared APPRAISE runner."""

import argparse
import json
import subprocess
import sys
from contextlib import redirect_stdout

from .japanfold import JapanFoldIssue, MODEL_NAMES
from .runner import RunConfig, preflight, resume, run


def _japanfold_limits(parser, default_parallel=None):
    parser.add_argument("--japanfold-max-parallel-jobs", type=int, default=default_parallel)
    parser.add_argument("--japanfold-max-spend-usd", help="JapanFold spending cap for this run, in USD")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m appraise")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "score"):
        cmd = commands.add_parser(name, help="Model pairwise competitions" if name == "run" else "Score saved evidence on CPU")
        examples = ["b2ar-two", "b2ar-six", "b2ar-panel"] if name == "run" else ["b2ar-saved", "b2ar-reference"]
        cmd.add_argument("--example", default=examples[0], choices=[*examples, "custom"])
        cmd.add_argument("--output", required=True, dest="output_dir")
        cmd.add_argument("--predictions-per-input", default=5, type=int)
        cmd.add_argument("--candidates-csv")
        cmd.add_argument("--receptor-csv")
        cmd.add_argument("--receptor-name", help="Select a row by name when the receptor CSV has several rows")
        cmd.add_argument("--preview", action="store_true", help="Validate settings and count jobs without starting a run")
        if name == "run":
            cmd.add_argument("--engine", default="auto", choices=["auto", "colabfold", "esmfold2-fast", "japanfold"])
            cmd.add_argument("--acceleration", choices=["auto", "fast", "standard"], default="auto",
                             help="Local GPU implementation. Auto uses fused kernels for ColabFold. "
                                  "Fast opts ESMFold2-Fast into experimental native CUDA.")
            cmd.add_argument("--seed", type=int, help="Starting seed for fresh predictions (default: 42)")
            cmd.add_argument("--japanfold-model", choices=MODEL_NAMES, default="esmfold2-fast")
            _japanfold_limits(cmd, default_parallel=1)
        else:
            cmd.add_argument("--structures", dest="structures_dir")
            cmd.add_argument("--confidence", choices=["plddt-100"], help="Declare model pLDDT in the B-factor field")
            cmd.add_argument("--model-source", help="Name the engine that produced the saved predictions")
            cmd.add_argument("--structure-chains", help="Physical chain IDs grouped by binder(s), then receptor")
    resume_command = commands.add_parser("resume", help="Verify and resume a run")
    resume_command.add_argument("--run-dir", required=True)
    _japanfold_limits(resume_command)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    preview = args.pop("preview", False)
    if command == "score" and args["example"] == "custom":
        args["engine"] = "structures"
    if preview:
        try:
            result = preflight(RunConfig(**args))
        except JapanFoldIssue as exc:
            print(json.dumps({"status": exc.status, "failure_code": exc.code, "error": str(exc), "next_action": exc.action}))
            return 3 if exc.status == "blocked" else 1
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            print(json.dumps({"status": "failed", "failure_code": "configuration_error", "error": str(exc)}))
            return 1
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0

    def progress(event):
        stage = event["stage"]
        if stage == "preflight":
            print(f"{event['selected_engine']} · {event['selection_reason']}", file=sys.stderr, flush=True)
        hosted = event.get("japanfold")
        if hosted and stage.startswith("japanfold_"):
            quote = hosted["quote"]
            if stage == "japanfold_preflight" and quote:
                estimate = quote["estimated_total_usd"]
                if estimate is not None:
                    print(f"Estimated JapanFold charge USD {estimate:.6f} from recent provider usage. "
                          "JapanFold bills actual processor time.", file=sys.stderr, flush=True)
            print(f"JapanFold {hosted['ready']}/{hosted['predictions']} ready · "
                  f"{hosted['running']} running · {hosted['queued']} queued · "
                  f"{hosted['active']}/{hosted['parallel_limit']} outstanding · "
                  f"USD {hosted['settled_micros'] / 1_000_000:.6f} settled + "
                  f"{hosted['reserved_micros'] / 1_000_000:.6f} reserved "
                  f"of {hosted['cap_micros'] / 1_000_000:.6f} cap · {event['elapsed_seconds']:.0f}s",
                  file=sys.stderr, flush=True)
            if hosted["over_cap"] or hosted["over_reserve"]:
                print("JapanFold reported a charge above the cap or reservation. Further submissions are blocked.",
                      file=sys.stderr, flush=True)
            return
        print(f"{event['stage']} {event.get('active_input') or ''} "
              f"{event['completed_predictions']}/{event['expected_predictions']} · {event['elapsed_seconds']:.0f}s",
              file=sys.stderr, flush=True)
    # Setup libraries can print diagnostics before returning a result.
    with redirect_stdout(sys.stderr):
        if command == "resume":
            result = resume(args.pop("run_dir"), progress=progress, **args)
        else:
            result = run(RunConfig(**args), progress=progress)
    print(json.dumps(result, indent=2, allow_nan=False))
    return {"complete": 0, "failed": 1, "blocked": 3, "interrupted": 130}[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
