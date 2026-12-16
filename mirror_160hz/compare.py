"""Run the 160 Hz reflection pilot against the pinned teammate implementation."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import cross_entropy

try:
    from upstream.eegmi import experiment as exp
    from upstream.eegmi.data import Store, prepare, split_subjects
    from upstream.eegmi.models import METHODS, make_model
except ModuleNotFoundError as error:
    if error.name and error.name.split(".")[0] == "upstream":
        raise SystemExit("Run python prepare.py inside mirror_160hz first.") from error
    raise

ROOT = Path(__file__).resolve().parent
UPSTREAM = ROOT / "upstream"

# (base architecture, random training reflection, independent config override)
PLAN = {
    "fusion": ("fusion", False, {}),
    "fusion_mirror": ("fusion", True, {}),
    "wide_matched": ("wide_matched", False, {}),
    "wide_matched_mirror": ("wide_matched", True, {}),
    "wide": ("wide", False, {}),
    "weighted": ("weighted", False, {}),
    "fusion_sma20": ("fusion", False, {"sma_start_epoch": 20}),
    "fusion_d8": ("fusion", False, {"domains": 8, "per_class": 4}),
}
VOTE = {"fusion", "fusion_mirror", "wide_matched", "wide_matched_mirror"}


def mirror_order(channels):
    def partner(channel):
        if channel.endswith("z"):
            return channel
        match = re.fullmatch(r"([A-Za-z]+)(\d+)", channel)
        if not match:
            raise ValueError(f"Unknown electrode {channel}")
        n = int(match[2])
        return match[1] + str(n + 1 if n % 2 else n - 1)

    order = np.array([channels.index(partner(c)) for c in channels])
    np.testing.assert_array_equal(order[order], np.arange(len(channels)))
    return order


class Views:
    """Swap raw channels before applying the training statistics at the destination."""

    def __init__(self, store, stats, order, device):
        self.store = store
        self.stats = stats
        self.order = order
        self.device = device
        self.cache = {}

    def get(self, indices, bands, mirrored=False):
        key = (bands, mirrored)
        if key not in self.cache:
            x = torch.empty(
                (len(self.store.labels), len(bands), 64, 640),
                dtype=torch.float32,
                device=self.device,
            )
            for chunk in np.array_split(np.arange(len(x)), 80):
                parts = []
                for band in bands:
                    raw = self.store.x[band][chunk]
                    if mirrored:
                        raw = raw[:, self.order, :]
                    mean, std = self.stats[band]
                    parts.append((raw - mean[:, None]) / std[:, None])
                x[chunk] = torch.from_numpy(np.stack(parts, 1)).to(self.device)
            self.cache[key] = x
        return self.cache[key][indices]


@torch.inference_mode()
def logits(model, views, indices, bands, mirrored=False):
    model.eval()
    return torch.cat(
        [
            model(views.get(indices[i : i + 64], bands, mirrored))[0]
            for i in range(0, len(indices), 64)
        ]
    )


def fit(name, augment, config, views, split, seed, lr):
    store = views.store
    rng = np.random.default_rng(seed + 10000)
    validation = []
    original_objective = exp.objective
    mask = None

    def batch(indices, bands, stats, device):
        nonlocal mask
        x = views.get(indices, bands)
        if not augment:
            return x
        mask = torch.as_tensor(rng.random(len(indices)) < 0.5, device=device)
        return torch.where(
            mask[:, None, None, None], views.get(indices, bands, True), x
        )

    def objective(model, x, labels, *args):
        if augment:
            labels = labels ^ mask.long()
        return original_objective(model, x, labels, *args)

    def validate(model, store, indices, bands, stats, device):
        np.testing.assert_array_equal(indices, split[1])
        z = logits(model, views, indices, bands)
        y = torch.as_tensor(store.labels[indices], device=device)
        prob = z.softmax(1)[:, 1].cpu().numpy()
        correct = int(((prob >= 0.5) == store.labels[indices]).sum())
        validation.append((cross_entropy(z, y).item(), correct, correct / len(indices)))
        return prob

    # Keep the upstream optimizer, SMA, early stopping and BA selection unchanged.
    with (
        patch.object(store, "batch", batch),
        patch.object(exp, "objective", objective),
        patch.object(exp, "probabilities", validate),
    ):
        result = exp.fit_one(
            name, config, store, split, views.stats, seed, lr, views.device
        )
    history = pd.DataFrame(result.pop("history"))
    history[["validation_loss", "correct", "validation_accuracy"]] = validation
    history["correct"] = history.correct.astype(int)
    history["n"] = len(split[1])
    result["stop"] = len(history)
    return result, history


def run_model(tag, cfg, views, split, seed, dest):
    name, augment, override = PLAN[tag]
    config = {**cfg, **override}
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "complete.json").exists():
        return
    candidates = []
    for lr in config["learning_rates"]:
        path = dest / str(lr)
        if not path.exists():
            result, history = fit(name, augment, config, views, split, seed, lr)
            with TemporaryDirectory(dir=dest) as folder:
                tmp = Path(folder)
                history.to_csv(tmp / "history.csv", index=False)
                torch.save(result.pop("model_state"), tmp / "weights.pt")
                (tmp / "fit.json").write_text(json.dumps(result))
                tmp.rename(path)
        candidates.append(json.loads((path / "fit.json").read_text()))

    best = max(candidates, key=lambda row: row["validation_ba"])
    model = make_model(name, cfg["width"]).to(views.device)
    weights = dest / str(best["learning_rate"]) / "weights.pt"
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    test = split[2]
    rows = views.store.table.iloc[test].copy()
    bands = METHODS[name]
    rows["direct"] = logits(model, views, test, bands).softmax(1)[:, 1].cpu().numpy()
    if tag in VOTE:
        rows["reflected_right"] = (
            logits(model, views, test, bands, True).softmax(1)[:, 0].cpu().numpy()
        )
        rows["vote"] = (rows.direct + rows.reflected_right) / 2
    scores = {
        k: exp.subjects_ba(
            rows.label.to_numpy(), rows[k].to_numpy() >= 0.5, rows.subject.to_numpy()
        )
        for k in ("direct", "vote")
        if k in rows
    }
    rows.to_csv(dest / "predictions.csv", index=False)
    detail = dict(tag=tag, best=best, candidates=candidates, test_ba=scores)
    temp = dest / "complete.tmp"
    temp.write_text(json.dumps(detail, indent=2))
    temp.replace(dest / "complete.json")
    print(tag, scores, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=UPSTREAM / "dataset")
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--fold", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="One update per model, no scientific interpretation",
    )
    args = parser.parse_args()
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    cfg = json.loads((UPSTREAM / "configs/full.json").read_text())
    if args.smoke:
        cfg.update(epochs=1, steps_per_epoch=1, learning_rates=[0.001])
    cache = prepare(args.data_dir, args.cache)
    store = Store(cache)
    split = split_subjects(store, args.data_dir, args.fold, cfg["split_seed"])
    participants = [np.unique(store.subjects[ids]).tolist() for ids in split]
    assert len(set.union(*map(set, participants))) == sum(map(len, participants)) == 106
    channels = json.loads((args.data_dir / "manifest.json").read_text())["channels"]
    order = mirror_order(channels)
    assert len(order) == 64 and np.count_nonzero(order != np.arange(64)) == 54
    metadata = dict(
        fold=args.fold,
        seed=args.seed,
        subjects=participants,
        plan=PLAN,
        n_trials=list(map(len, split)),
        channels=channels,
        permutation=order.tolist(),
        config=cfg,
        smoke=args.smoke,
        device=args.device,
        torch_version=torch.__version__,
        data_sha256=json.loads((cache / "ready.json").read_text()),
        upstream_sha256=exp.source_digest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    out = args.out or ROOT / "outputs" / (
        "smoke" if args.smoke else f"fold{args.fold}_seed{args.seed}"
    )
    results = out / "results"
    results.mkdir(parents=True, exist_ok=True)
    record = results / "config.json"
    if record.exists() and json.loads(record.read_text()) != json.loads(
        json.dumps(metadata)
    ):
        parser.error(
            "Output has a different split, device, source or configuration. Set --out."
        )
    record.write_text(json.dumps(metadata, indent=2))
    stats = store.scaler(split[0])
    np.savez(results / "scaler.npz", **stats)
    views = Views(store, stats, order, torch.device(args.device))
    for tag in PLAN:
        run_model(tag, cfg, views, split, args.seed, results / tag)
    from score import summarize

    summarize(out)


if __name__ == "__main__":
    main()
