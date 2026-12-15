"""Channel reflection on the original wide_matched EEGNet, at equal update budget."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from eegmi.data import CHANNELS
from eegmi.models import EEGNet, train_net
from eegmi.transfer_eval import mirror_order, save_evaluation


ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "reference_results/full"
STUDY = json.loads((REFERENCE / "study.json").read_text(encoding="utf-8"))
CACHE = ROOT / "data/cache" / STUDY["cache"]
OUT = ROOT / "outputs/channel_reflection"
MIRROR = mirror_order(CHANNELS)


def augmented_batch(data, batch, labels, scaler, device, bands, rng):
    flip = rng.random(len(batch)) < 0.5
    inputs = []
    for band in bands:
        signal = data[band][batch].copy()
        signal[flip] = signal[flip][:, MIRROR]
        mu, sd = scaler[band]
        inputs.append(torch.from_numpy((signal - mu) / sd).to(device))
    return tuple(inputs), torch.from_numpy(labels[batch] ^ flip).to(device)


@torch.inference_mode()
def reflected_right(state, signal, indices):
    net = EEGNet(1, width=state["width"])
    net.load_state_dict(state["state_dict"])
    net.eval()
    mu, sd = state["scaler"]["wide"]
    pieces = []
    for start in range(0, len(indices), 64):
        raw = torch.from_numpy(signal[indices[start:start+64]][:, MIRROR].copy())
        pieces.append(net(((raw - mu) / sd,)).softmax(-1)[:, 0].numpy())
    return np.concatenate(pieces)


def run_fold(split):
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    fold = split["fold"]
    config = STUDY["config"]
    trials = pd.read_csv(CACHE / "trials.csv")
    labels, subjects = trials.label.to_numpy(), trials.subject.to_numpy()
    train, valid, test = [np.flatnonzero(np.isin(subjects, split[key]))
                          for key in ("train", "validation", "test")]
    signal = np.load(CACHE / "wide.npy", mmap_mode="r")
    source = REFERENCE / "folds" / f"fold_{fold:02d}" / "wide_matched"
    original = pd.read_csv(source / "predictions.csv").sort_values("trial_id")
    assert np.array_equal(original.trial_id, test)
    assert np.array_equal(original.label, labels[test])
    frames = []
    with threadpool_limits(limits=1):
        trained_right, fit, state, _, _ = train_net(
            "wide_matched", {"wide": signal}, labels, subjects, train, valid, test, config,
            config["seed"] + fold, torch.device("cpu"), None, training_batch=augmented_batch)
        old_state = torch.load(source / "model.pt", map_location="cpu", weights_only=True)
        for name, right, weights in (("wide_matched", original.p_right.to_numpy(), old_state),
                                     ("reflection_train", trained_right, state)):
            averaged = (right + reflected_right(weights, signal, test)) / 2
            for model, probabilities in ((name, right), (name + "_mirror_vote", averaged)):
                rows = original[["trial_id", "subject", "label"]].copy()
                frames.append(rows.assign(fold=fold, model=model, p_right=probabilities,
                                          prediction=(probabilities > 0.5).astype(int)))
    print(f"Completed fold {fold}", flush=True)
    return pd.concat(frames), dict(fold=fold, **fit)


def main():
    if not (CACHE / "wide.npy").is_file():
        raise FileNotFoundError("Run python run.py --profile full --prepare-only first.")
    OUT.mkdir(parents=True, exist_ok=True)
    splits = STUDY["splits"]
    with ProcessPoolExecutor(max_workers=3) as workers:
        results = list(workers.map(run_fold, splits))
    frames, fits = zip(*results)
    predictions = pd.concat(frames, ignore_index=True)
    save_evaluation(predictions, fits, OUT)


if __name__ == "__main__":
    main()
