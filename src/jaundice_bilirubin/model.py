"""From-scratch NumPy models: MLP regressor/classifier and linear baselines.

The MLP is a plain fully-connected network (ReLU hidden layers) trained with
mini-batch Adam, weight decay and early stopping on a validation split.
Everything — forward pass, backpropagation, optimiser — is hand-written
NumPy; there is no autograd framework anywhere in this project.
"""

from __future__ import annotations

import numpy as np


class StandardScaler:
    """Per-column mean/std standardisation fitted on training data only."""

    def fit(self, x: np.ndarray) -> "StandardScaler":
        self.mean_ = x.mean(axis=0)
        self.std_ = x.std(axis=0)
        self.std_[self.std_ < 1e-8] = 1.0
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean_) / self.std_

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)


class MLP:
    """Fully-connected ReLU network for regression or classification.

    Parameters
    ----------
    input_dim, hidden_dims, output_dim:
        Layer widths.  ``output_dim=1`` for regression, ``>1`` for softmax
        classification.
    task: ``"regression"`` (MSE loss) or ``"classification"`` (cross-entropy).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (64, 32),
        output_dim: int = 1,
        task: str = "regression",
        seed: int = 0,
        weight_decay: float = 1e-4,
    ) -> None:
        if task not in ("regression", "classification"):
            raise ValueError(f"unknown task {task!r}")
        self.task = task
        self.weight_decay = weight_decay
        rng = np.random.default_rng(seed)
        dims = [input_dim, *hidden_dims, output_dim]
        self.weights: list[np.ndarray] = []
        self.biases: list[np.ndarray] = []
        for fan_in, fan_out in zip(dims[:-1], dims[1:]):
            # He initialisation for ReLU layers.
            self.weights.append(rng.normal(0.0, np.sqrt(2.0 / fan_in), size=(fan_in, fan_out)))
            self.biases.append(np.zeros(fan_out))
        self.history: dict[str, list[float]] = {"train_loss": [], "val_metric": []}

    # ------------------------------------------------------------------ #
    # Forward / backward
    # ------------------------------------------------------------------ #
    def _forward(self, x: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        activations = [x]
        pre_activations = []
        h = x
        for w, b in zip(self.weights[:-1], self.biases[:-1]):
            z = h @ w + b
            pre_activations.append(z)
            h = np.maximum(z, 0.0)
            activations.append(h)
        out = h @ self.weights[-1] + self.biases[-1]
        return out, activations, pre_activations

    def predict_raw(self, x: np.ndarray) -> np.ndarray:
        out, _, _ = self._forward(np.asarray(x, dtype=float))
        return out

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Regression: 1-D predictions.  Classification: class indices."""
        out = self.predict_raw(x)
        if self.task == "classification":
            return np.argmax(out, axis=1)
        return out[:, 0]

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if self.task != "classification":
            raise ValueError("predict_proba is only defined for classification")
        logits = self.predict_raw(x)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def loss_and_grads(
        self, x: np.ndarray, y: np.ndarray
    ) -> tuple[float, list[np.ndarray], list[np.ndarray]]:
        """Mean loss and exact backprop gradients for one batch."""
        n = x.shape[0]
        out, activations, pre_activations = self._forward(x)
        if self.task == "regression":
            target = y.reshape(-1, 1).astype(float)
            diff = out - target
            loss = float(np.mean(diff**2))
            delta = 2.0 * diff / n
        else:
            logits = out - out.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            eps = 1e-12
            loss = float(-np.mean(np.log(probs[np.arange(n), y] + eps)))
            delta = probs.copy()
            delta[np.arange(n), y] -= 1.0
            delta /= n

        grad_w: list[np.ndarray] = [None] * len(self.weights)  # type: ignore[list-item]
        grad_b: list[np.ndarray] = [None] * len(self.biases)  # type: ignore[list-item]
        for layer in reversed(range(len(self.weights))):
            grad_w[layer] = activations[layer].T @ delta + self.weight_decay * self.weights[layer]
            grad_b[layer] = delta.sum(axis=0)
            if layer > 0:
                delta = (delta @ self.weights[layer].T) * (pre_activations[layer - 1] > 0)
        # Weight-decay penalty is included in the reported loss.
        loss += 0.5 * self.weight_decay * sum(float(np.sum(w**2)) for w in self.weights)
        return loss, grad_w, grad_b

    # ------------------------------------------------------------------ #
    # Training (mini-batch Adam + early stopping)
    # ------------------------------------------------------------------ #
    def fit(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        epochs: int = 200,
        batch_size: int = 64,
        lr: float = 3e-3,
        patience: int = 30,
        seed: int = 0,
    ) -> "MLP":
        rng = np.random.default_rng(seed)
        m_w = [np.zeros_like(w) for w in self.weights]
        v_w = [np.zeros_like(w) for w in self.weights]
        m_b = [np.zeros_like(b) for b in self.biases]
        v_b = [np.zeros_like(b) for b in self.biases]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        best_val = np.inf
        best_weights = None
        best_biases = None
        epochs_without_improvement = 0
        n = x_train.shape[0]

        for _epoch in range(epochs):
            order = rng.permutation(n)
            epoch_loss, seen = 0.0, 0
            for start in range(0, n, batch_size):
                idx = order[start : start + batch_size]
                loss, grad_w, grad_b = self.loss_and_grads(x_train[idx], y_train[idx])
                epoch_loss += loss * len(idx)
                seen += len(idx)
                step += 1
                for i in range(len(self.weights)):
                    m_w[i] = beta1 * m_w[i] + (1 - beta1) * grad_w[i]
                    v_w[i] = beta2 * v_w[i] + (1 - beta2) * grad_w[i] ** 2
                    m_b[i] = beta1 * m_b[i] + (1 - beta1) * grad_b[i]
                    v_b[i] = beta2 * v_b[i] + (1 - beta2) * grad_b[i] ** 2
                    m_hat_w = m_w[i] / (1 - beta1**step)
                    v_hat_w = v_w[i] / (1 - beta2**step)
                    m_hat_b = m_b[i] / (1 - beta1**step)
                    v_hat_b = v_b[i] / (1 - beta2**step)
                    self.weights[i] -= lr * m_hat_w / (np.sqrt(v_hat_w) + eps)
                    self.biases[i] -= lr * m_hat_b / (np.sqrt(v_hat_b) + eps)
            self.history["train_loss"].append(epoch_loss / max(seen, 1))

            if x_val is not None and y_val is not None:
                if self.task == "regression":
                    val_metric = float(np.mean(np.abs(self.predict(x_val) - y_val)))
                else:
                    val_metric = float(1.0 - np.mean(self.predict(x_val) == y_val))
                self.history["val_metric"].append(val_metric)
                if val_metric < best_val - 1e-6:
                    best_val = val_metric
                    best_weights = [w.copy() for w in self.weights]
                    best_biases = [b.copy() for b in self.biases]
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                    if epochs_without_improvement >= patience:
                        break

        if best_weights is not None:
            self.weights = best_weights
            self.biases = best_biases
        return self

    # ------------------------------------------------------------------ #
    # Persistence
    # ------------------------------------------------------------------ #
    def save(self, path: str) -> None:
        arrays = {}
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            arrays[f"W{i}"] = w
            arrays[f"b{i}"] = b
        arrays["task"] = np.array(self.task)
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str) -> "MLP":
        data = np.load(path, allow_pickle=False)
        task = str(data["task"])
        weights, biases = [], []
        i = 0
        while f"W{i}" in data:
            weights.append(data[f"W{i}"])
            biases.append(data[f"b{i}"])
            i += 1
        hidden = tuple(w.shape[1] for w in weights[:-1])
        model = cls(weights[0].shape[0], hidden, weights[-1].shape[1], task=task)
        model.weights = weights
        model.biases = biases
        return model


class RatioBaseline:
    """Closed-form linear regression on the log of the raw yellow/blue ratio.

    This is the classic 'one-number colour ratio' approach: no calibration
    card, no skin-tone handling, no learned features.  The log transform is
    the standard treatment for a multiplicative ratio (raw ratios explode
    when the blue channel nears zero); without it the baseline degenerates
    to predicting a near-constant, which would be a strawman.
    """

    def fit(self, ratio: np.ndarray, y: np.ndarray) -> "RatioBaseline":
        log_ratio = np.log(np.clip(np.asarray(ratio, dtype=float), 1e-6, None))
        design = np.stack([log_ratio, np.ones_like(log_ratio)], axis=1)
        coef, *_ = np.linalg.lstsq(design, y, rcond=None)
        self.slope_, self.intercept_ = float(coef[0]), float(coef[1])
        return self

    def predict(self, ratio: np.ndarray) -> np.ndarray:
        log_ratio = np.log(np.clip(np.asarray(ratio, dtype=float), 1e-6, None))
        return self.slope_ * log_ratio + self.intercept_
