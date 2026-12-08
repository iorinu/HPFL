"""matched unseen比較runnerのCLI。"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

from pathlib import Path

from experiments.matched_unseen.bundle import check_bundle, prepare_bundle
from experiments.matched_unseen.training import train_run
from experiments.matched_unseen.verification import verify_run


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="matched-unseen")
    commands = root.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--kind", choices=("real", "synthetic"), required=True)
    prepare.add_argument("--output", required=True)
    prepare.add_argument("--seed", type=int, default=0)
    prepare.add_argument("--rounds", type=int, default=200)
    prepare.add_argument("--data-root")
    check = commands.add_parser("check")
    check.add_argument("--bundle", required=True)
    check.add_argument("--bundle-hash", required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--bundle", required=True)
    verify.add_argument("--bundle-hash", required=True)
    verify.add_argument("--run", required=True)
    verify.add_argument("--device", default="cuda")
    for name in ("train", "pilot"):
        train = commands.add_parser(name)
        train.add_argument("--bundle", required=True)
        train.add_argument("--bundle-hash", required=True)
        train.add_argument("--output", required=True)
        train.add_argument("--method", choices=("fedrod", "hpfl"), required=True)
        train.add_argument("--device", default="cuda")
        train.add_argument("--max-wall-seconds", type=float)
    smoke = commands.add_parser("smoke")
    smoke.add_argument("--output", required=True)
    smoke.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    smoke.add_argument("--rounds", type=int, default=1)
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "prepare":
            kwargs = {"kind": args.kind, "seed": args.seed, "rounds": args.rounds}
            if args.data_root:
                kwargs["data_root"] = args.data_root
            result = prepare_bundle(args.output, **kwargs)
        elif args.command == "check":
            result = check_bundle(args.bundle, args.bundle_hash)
        elif args.command == "verify":
            result = verify_run(args.bundle, args.run, device=args.device,
                                expected_bundle_hash=args.bundle_hash)
        elif args.command in {"train", "pilot"}:
            result = train_run(args.bundle, args.output, method=args.method, device=args.device,
                               max_wall_seconds=args.max_wall_seconds,
                               pilot=args.command == "pilot", expected_bundle_hash=args.bundle_hash)
        else:
            if args.rounds <= 0:
                raise ValueError("smoke rounds must be positive")
            root = Path(args.output)
            root.mkdir(parents=True, exist_ok=False)
            bundle_dir = root / "bundle"
            bundle_value = prepare_bundle(bundle_dir, kind="synthetic", rounds=args.rounds)
            results = {}
            for method in ("fedrod", "hpfl"):
                run_dir = root / method
                results[method] = train_run(bundle_dir, run_dir, method=method, device=args.device,
                                            rounds=args.rounds, expected_bundle_hash=bundle_value["bundle_hash"])
                check = subprocess.run(
                    [sys.executable, "-m", "experiments.matched_unseen.cli", "verify",
                     "--bundle", str(bundle_dir), "--bundle-hash", bundle_value["bundle_hash"],
                     "--run", str(run_dir), "--device", args.device],
                    check=True, capture_output=True, text=True,
                )
                results[method]["verification"] = json.loads(check.stdout)
            result = {"bundle_hash": bundle_value["bundle_hash"], "runs": results}
        if args.command in {"prepare", "check"}:
            result = {key: result[key] for key in ("bundle_hash", "dataset_kind", "config")}
        print(json.dumps(result, sort_keys=True))
        return 0
    except Exception as error:
        print(f"{type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
