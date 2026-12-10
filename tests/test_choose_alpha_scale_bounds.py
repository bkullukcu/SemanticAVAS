"""Regression: final-model alpha tuning must clip to the declared scale bounds.

The outer held-out evaluation and `predict` clip to the declared rating-scale
bounds, but `_choose_alpha` used a hard-coded 0-100 range. On a 1-5 scale this
made the tuning loss differ from the evaluation rule, so the final model could
use an alpha selected under a different criterion than the one reported.
"""
import numpy as np

import semanticavas.prediction as prediction


def _fake_ridge(x_train, y_train, x_test, alpha):
    # alpha=0.1 overshoots below the scale floor; alpha=1.0 is mildly off inside the scale.
    value = -10.0 if alpha == 0.1 else 1.5
    return np.full((len(x_test), y_train.shape[1]), value)


def test_choose_alpha_uses_declared_bounds(monkeypatch):
    monkeypatch.setattr(prediction, '_ridge_fit_predict', _fake_ridge)
    x = np.arange(8, dtype=float)[:, None]
    y = np.ones((8, 1))  # all ratings at the floor of a 1-5 scale

    # Clipped to [1, 5], alpha=0.1 predicts exactly 1 (zero error) and must win.
    assert prediction._choose_alpha(x, y, None, (0.1, 1.0), (np.array([1.]), np.array([5.]))) == 0.1


def test_choose_alpha_default_bounds_are_unchanged(monkeypatch):
    monkeypatch.setattr(prediction, '_ridge_fit_predict', _fake_ridge)
    x = np.arange(8, dtype=float)[:, None]
    y = np.ones((8, 1))

    # Default 0-100 behaviour: -10 clips to 0 (error 1) and 1.5 has error 0.5.
    assert prediction._choose_alpha(x, y, None, (0.1, 1.0)) == 1.0
