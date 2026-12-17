"""Mirror-odd log-covariance features for the 160 Hz experiment."""

import re
import numpy as np
from sklearn.linear_model import LogisticRegression

BANDS = ("mu", "beta_low", "beta_high")
C_GRID = (0.1, 1.0, 10.0, 100.0)


# 37 even directions (27 pair sums plus 10 midline), 27 odd directions.
def basis(names):
    eye = np.eye(len(names))
    left = [
        i
        for i, n in enumerate(names)
        if not n.endswith("z") and int(re.search(r"\d+$", n)[0]) % 2
    ]
    right = [
        names.index(re.sub(r"\d+$", lambda m: str(int(m[0]) + 1), names[i]))
        for i in left
    ]
    mid = [i for i, n in enumerate(names) if n.endswith("z")]
    assert len(left) == len(right) == 27 and len(mid) == 10
    q = np.vstack(
        [
            (eye[left] + eye[right]) / np.sqrt(2),
            eye[mid],
            (eye[left] - eye[right]) / np.sqrt(2),
        ]
    )
    np.testing.assert_allclose(q @ q.T, eye, atol=1e-10)
    return q


def extract(x, q):
    """One 37 x 27 feature block per trial. Reflection negates the whole block."""
    x = x.astype(np.float64)
    x -= x.mean(axis=2, keepdims=True)
    cov = x @ x.transpose(0, 2, 1) / x.shape[-1]
    m = q @ cov @ q.T
    m /= np.maximum(m.trace(axis1=1, axis2=2)[:, None, None] / 64, 1.0e-15)
    w, u = np.linalg.eigh(m)
    # Isotropic regularization after normalization of total energy.
    logm = (u * np.log(np.maximum(w, 0) + 0.01)[:, None, :]) @ u.transpose(0, 2, 1)
    return logm[:, :37, 37:].astype(np.float32)


def features(store, names, indices, chunk_size=36):
    """Return whole, early and early+late features on the same rows."""
    q = basis(names)
    whole, windows = [], []
    for band in BANDS:
        print("Extracting", band, flush=True)
        full, parts = [], []
        for start in range(0, len(indices), chunk_size):
            x = store.x[band][indices[start : start + chunk_size]]
            if x.shape[1:] != (64, 640):
                raise ValueError("Expected 64 channels and four seconds at 160 Hz")
            full.append(extract(x, q))
            parts.append(
                np.stack([extract(t, q) for t in np.split(x, 4, axis=2)], axis=1)
            )
        whole.append(np.concatenate(full))
        windows.append(np.concatenate(parts))
    z = np.stack(windows, axis=1)
    return {
        "whole": np.stack(whole, axis=1),
        "early": z[:, :, 0],
        "time_log": np.stack([z[:, :, 0], z[:, :, 1:].mean(2)], axis=2),
    }


def normalized(x):
    x = x.reshape(len(x), -1)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1.0e-10)


def fit_predict(z, train, valid, test, y, people):
    # No offset: reflecting all inputs exactly reverses the decision margin.
    z = normalized(z).astype(np.float64)

    def weights(idx):
        key = 2 * people[idx] + y[idx]
        w = 1 / np.bincount(key)[key]
        return w / w.mean()

    sw = weights(train)
    vw = weights(valid)
    best = None
    for c in C_GRID:
        clf = LogisticRegression(
            C=c, fit_intercept=False, solver="lbfgs", tol=1e-7, max_iter=400
        )
        clf.fit(z[train], y[train], sample_weight=sw)
        score = clf.decision_function(z[valid])
        loss = np.average(np.logaddexp(0, (1 - 2 * y[valid]) * score), weights=vw)
        if best is None or loss < best[0]:
            best = loss, c, clf
    loss, c, clf = best
    idx = np.r_[valid, test]
    p = clf.predict_proba(z[idx])[:, 1]
    np.testing.assert_allclose(p + clf.predict_proba(-z[idx])[:, 1], 1, atol=1.0e-10)
    return p, c, float(loss)
