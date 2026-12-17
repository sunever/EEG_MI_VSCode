"""Train mirror Fusion and the independent bilateral branch on the released folds."""

import os
import argparse
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

# CPU workers only. Set thread limits before importing numpy / torch.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "4"
os.environ["NUMEXPR_NUM_THREADS"] = "4"

import numpy as np
import pandas as pd
import torch
import compare as cp
import bilateral
from fivefold_score import summarize, confusion_counts


def split_for(store, data, fold, cfg):
    split = cp.split_subjects(store, data, fold, cfg["split_seed"], cfg["smoke"])
    groups = [set(store.subjects[idx]) for idx in split]
    if sum(map(len, groups)) != len(set.union(*groups)):
        raise ValueError("Overlapping subjects")
    return split


def train(job):
    cache, data, order, cfg, seed, fold, dest, with_baseline = job
    torch.set_num_threads(4)
    store = cp.Store(cache)
    split = split_for(store, data, fold, cfg)
    views = cp.Views(store, store.scaler(split[0]), order, torch.device("cpu"))
    for tag in ["fusion", "fusion_mirror"] if with_baseline else ["fusion_mirror"]:
        cp.run_model(tag, cfg, views, split, seed, dest / tag)
    return (seed, fold)


def signal(store, data, names, cfg, folds, out):
    # One deterministic side classifier per fold, shared by all neural seeds.
    splits = {f: split_for(store, data, f, cfg) for f in folds}
    ids = np.unique(np.concatenate([idx for split in splits.values() for idx in split]))
    y, people = store.labels[ids], store.subjects[ids]
    vectors = bilateral.features(store, names, ids)
    tables = []
    fits = []
    for fold, split in splits.items():
        train, valid, test = [np.searchsorted(ids, idx) for idx in split]
        df = store.table.iloc[ids[test]][["sample_id", "subject", "label"]].copy()
        df["fold"] = fold
        for key, z in vectors.items():
            p, c, loss = bilateral.fit_predict(z, train, valid, test, y, people)
            df[key] = p[len(valid) :]
            fits.append((fold, key, c, loss))
        tables.append(df)
    pd.DataFrame(fits, columns=["fold", "feature", "C", "validation_loss"]).to_csv(
        out / "fits.csv", index=False
    )
    pending = out / "side.tmp"
    pd.concat(tables).to_csv(pending, index=False)
    pending.replace(out / "side.csv")


def merge_predictions(network, baseline, side):
    ids = ["sample_id", "subject", "label"]
    result = network[ids + ["direct", "reflected_right", "vote"]].rename(
        columns={"vote": "mirror"}
    )
    for table, cols in [
        (baseline, ["p_right"]),
        (side, ["time_log", "whole", "early"]),
    ]:
        result = result.merge(table[ids + cols], on=ids, validate="one_to_one")
        if len(result) != len(network) or len(result) != len(table):
            raise ValueError("Mismatched test trials")
    np.testing.assert_allclose(
        result.mirror, (result.direct + result.reflected_right) / 2, atol=1e-6
    )
    result["fusion_side"] = (result.p_right + result.time_log) / 2
    result["mirror_side"] = (result.mirror + result.time_log) / 2
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=cp.UPSTREAM / "dataset")
    ap.add_argument("--cache", type=Path, default=cp.ROOT / "cache")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--workers", type=int, choices=range(1, 5), default=1)
    ap.add_argument(
        "--baseline",
        type=Path,
        help="EEGMI_Full_Results.zip. Otherwise retrain Fusion.",
    )
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="First fold only, tiny split, one training step",
    )
    ap.add_argument(
        "--side-only",
        action="store_true",
        help="Extract and score the three signal features only",
    )
    args = ap.parse_args()
    if args.smoke and args.baseline:
        ap.error("Smoke tests use a smaller subject split. Omit --baseline.")
    cfg = json.loads((cp.UPSTREAM / "configs/full.json").read_text())
    if args.smoke:
        cfg.update(
            smoke=True,
            epochs=1,
            steps_per_epoch=1,
            learning_rates=[0.001],
            folds=[1],
            seeds=[2026],
        )
    out = args.out or cp.ROOT / "outputs" / (
        "fivefold_smoke" if args.smoke else "fivefold"
    )
    cache = cp.prepare(args.data_dir, args.cache)
    store = cp.Store(cache)
    names = json.loads((args.data_dir / "manifest.json").read_text())["channels"]
    order = cp.mirror_order(names)
    out.mkdir(exist_ok=True, parents=True)
    manifest = dict(
        config=cfg,
        source=cp.exp.source_digest(),
        data=json.loads((cache / "ready.json").read_text()),
        torch=torch.__version__,
        scripts={
            Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest()
            for f in [__file__, cp.__file__, bilateral.__file__]
        },
    )
    signature = json.dumps(manifest, sort_keys=True, indent=2)
    record = out / "config.json"
    if record.exists() and record.read_text() != signature:
        ap.error("Configuration or source changed. Choose a new --out.")
    record.write_text(signature)
    if not (out / "side.csv").exists():
        signal(store, args.data_dir, names, cfg, cfg["folds"], out)
    side = pd.read_csv(out / "side.csv")
    print(
        "Side-only BA",
        side.groupby(["subject", "label"])[["whole", "early", "time_log"]]
        .apply(lambda g: g.ge(0.5).eq(g.name[1]).mean())
        .mean()
        .to_dict(),
        flush=True,
    )
    if args.side_only:
        return
    if args.baseline:
        with ZipFile(args.baseline) as z:
            baseline = pd.read_csv(z.open("predictions.csv")).query("model=='fusion'")
    jobs = [
        (
            cache,
            args.data_dir,
            order,
            cfg,
            s,
            f,
            out / str(s) / str(f),
            not args.baseline,
        )
        for s in cfg["seeds"]
        for f in cfg["folds"]
    ]
    frames = []
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for seed, fold in pool.map(train, jobs):
            dest = out / str(seed) / str(fold)
            m = pd.read_csv(dest / "fusion_mirror/predictions.csv")
            if args.baseline:
                base = baseline[(baseline.seed == seed) & (baseline.fold == fold)]
            else:
                base = pd.read_csv(dest / "fusion/predictions.csv")
                base["p_right"] = base.direct
            frame = merge_predictions(m, base, side[side.fold == fold])
            frames.append(frame.assign(seed=seed, fold=fold))
    predictions = pd.concat(frames, ignore_index=True)
    predictions.to_csv(out / "predictions.csv", index=False)
    counts = confusion_counts(predictions)
    counts.to_csv(out / "counts.csv", index=False)
    if not args.smoke:
        summarize(counts, out)
    else:
        print("Smoke test completed. These scores are not experimental results.")


if __name__ == "__main__":
    main()
