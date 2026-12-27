"""Run binary branching and the D4/D6 evaluation. Resume at complete seeds."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from metrics import assess, result_files
from model import DEFAULT, VARIANTS, Variant, predictions
from train import verify
from utils import (
    SEEDS,
    Endpoints,
    N,
    add_mmd,
    prediction_dir,
    protocol_digest,
    run_root,
    setup,
    sha,
    write_json,
)


def fingerprint(d, folder, variant):
    files = [
        d.data / "directions.npz",
        folder / ("latent.pt" if variant.use_z else "E.pt"),
    ]
    return dict(
        seed=d.seed,
        method=variant.name,
        inputs=d.signatures(),
        sha256={"config.json": protocol_digest(d.mmd), **{f.name: sha(f) for f in files}},
        name="5x256",
        training=sha(folder / "trained.json"),
        N=N,
        use_z=variant.use_z,
        protocol=2,
    )


@torch.no_grad()
def run(args, seed, variant):
    d = Endpoints(args.data, seed, args.mmd)
    folder = args.checkpoints / f"seed{seed}"
    verify(d, folder)
    out = args.out / variant.name / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    mark = out / "complete.json"
    key = fingerprint(d, folder, variant)
    views = ("tips_4.npz", "tips_6.npz")
    if mark.is_file() and not args.redo:
        old = json.loads(mark.read_text())
        if (
            old["signature"] != key
            or set(old["results"]) != result_files(variant)
            or any(not (out / p).exists() or sha(out / p) != h for p, h in old["results"].items())
        ):
            raise ValueError(f"Inputs or results changed. Select a new --out or --redo for {out}.")
        if args.save_snapshots:
            saved = old.get("snapshots", {})
            if any(name not in saved or sha(out / name) != saved[name] for name in views):
                raise ValueError("Missing or changed snapshots. Choose a fresh --out to replay.")
        print("Verified cache", variant.name, seed, flush=True)
        return
    if not args.save_snapshots and any((out / name).exists() for name in views):
        raise ValueError("Found previous tip coordinates. Choose a new --out or --save-snapshots.")
    saved = {}
    start = time.monotonic()
    for day, x, row, rep in predictions(d, folder, args.device, out, variant):
        if args.save_snapshots:
            # Rows index D2 in data/processed.npz after filtering day == 2.
            # Each (row, rep) identifies a family. x uses the data's original 50 PCs.
            path = out / f"tips_{day}.npz"
            np.savez(path, x=x, row=row, rep=rep)
            saved[path.name] = sha(path)
        summary = assess(d, day, x, row, rep, args.device, out, variant)
        print(
            variant.name,
            seed,
            day,
            *(f"{summary[k]:.6f}" for k in ("sw2", "w2", "js", "tv", "clone_count")),
            flush=True,
        )
        del x, row, rep
    finalize(out, key, variant, time.monotonic() - start, saved)
    if args.device == "cuda":
        torch.cuda.empty_cache()
    print("Complete", variant.name, seed, round(time.monotonic() - start, 1), flush=True)


def finalize(out, key, variant, seconds, snapshots=None):
    """Join the two daily views and seal the cache only after both are complete."""
    for kind, size in (("scores", 2), ("clones", 844)):
        tables = [
            pd.read_csv(out / f"{kind}_{day}.csv", float_precision="round_trip") for day in (4, 6)
        ]
        joined = pd.concat(tables, ignore_index=True)
        assert len(joined) == size
        joined["method"] = variant.name
        joined.to_csv(out / f"{kind}.csv", index=False)
    hashes = {p: sha(out / p) for p in sorted(result_files(variant))}
    manifest = dict(signature=key, results=hashes, seconds=seconds)
    if snapshots:
        manifest["snapshots"] = snapshots
    write_json(out / "complete.json", manifest)


def add_variants(parser):
    choices = parser.add_mutually_exclusive_group()
    choices.add_argument("--all", action="store_true", help="Run both z settings.")
    choices.add_argument(
        "--z",
        action=argparse.BooleanOptionalAction,
        help=f"Use the destination condition (default {DEFAULT.use_z}).",
    )


def selected_variants(args):
    if args.all:
        return list(VARIANTS)
    return [DEFAULT if args.z is None else Variant(args.z)]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_mmd(parser)
    add_variants(parser)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--redo", action="store_true")
    parser.add_argument(
        "--save-snapshots",
        action="store_true",
        help="Also save tips_4.npz and tips_6.npz for plotting (1.2 GiB per seed/condition). "
        "Use a fresh --out when replaying the bundled runs.",
    )
    args = parser.parse_args(argv)
    root = run_root(args.mmd)
    args.data = args.data or root / "data"
    args.checkpoints = args.checkpoints or root / "checkpoints"
    if args.redo and args.out is None and args.mmd == 4:
        parser.error("Use --out with --redo to keep the packaged results intact.")
    args.out = args.out or prediction_dir(args.mmd)
    args.variants = selected_variants(args)
    return args


def main():
    args = parse_args()
    setup(args.device)
    for variant in args.variants:
        for seed in args.seeds:
            run(args, seed, variant)


if __name__ == "__main__":
    main()
