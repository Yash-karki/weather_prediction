from __future__ import annotations
import numpy as np
from collections import defaultdict
from typing import List, Dict, Tuple

class WeatherHMM:
    """A light HMM-like class: states are discrete labels; emissions are Gaussian (mean,cov) per state.
    - fit(labels_sequence, observations)
    - predict_next(obs_last=None, k=3): returns top-k probable next states with probabilities
    - viterbi: decode states for a given observation sequence
    """

    def __init__(self, states: List[str]) -> None:
        self.states = list(states)
        self.n = len(self.states)
        self.state_to_idx = {s: i for i, s in enumerate(self.states)}
        self.A = np.zeros((self.n, self.n), dtype=float)  # transition counts -> probabilities
        self.pi = np.zeros(self.n, dtype=float)
        self.means = None
        self.covs = None

    def fit(self, labels: List[str], observations: np.ndarray) -> None:
        """labels: list of state labels (same len as observations)
        observations: (T, D) array
        """
        T = len(labels)
        if T != observations.shape[0]:
            raise ValueError("labels and observations length mismatch")

        # initial state counts
        if T > 0:
            self.pi[self.state_to_idx[labels[0]]] += 1

        # transition counts
        for a, b in zip(labels[:-1], labels[1:]):
            i = self.state_to_idx[a]
            j = self.state_to_idx[b]
            self.A[i, j] += 1

        # normalize A with Laplace smoothing
        self.A += 1e-6
        row_sums = self.A.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        self.A = self.A / row_sums

        # normalize pi
        if self.pi.sum() == 0:
            self.pi = np.ones(self.n) / self.n
        else:
            self.pi = self.pi / self.pi.sum()

        # emissions: compute mean & covariance per state
        D = observations.shape[1]
        sums = {s: [] for s in self.states}
        for lab, obs in zip(labels, observations):
            sums[lab].append(obs)

        means = []
        covs = []
        for s in self.states:
            arr = np.array(sums[s], dtype=float)
            if arr.size == 0:
                means.append(np.zeros(D))
                covs.append(np.eye(D) * 1e-2)
            else:
                means.append(arr.mean(axis=0))
                # regularize cov
                c = np.cov(arr, rowvar=False)
                if arr.shape[0] == 1:
                    c = np.eye(D) * 1e-2
                # ensure 2d
                if c.ndim == 0:
                    c = np.array([[c]])
                covs.append(c + np.eye(D) * 1e-6)

        self.means = np.vstack(means)
        self.covs = covs

    def emission_log_likelihood(self, obs: np.ndarray) -> np.ndarray:
        """Return log-likelihood of obs under each state's Gaussian (shape: n,)
        obs: (D,) or (T,D)
        """
        x = np.atleast_2d(obs)
        T = x.shape[0]
        out = np.zeros((T, self.n))
        for idx in range(self.n):
            mu = self.means[idx]
            cov = self.covs[idx]
            # multivariate normal logpdf (efficient but safe)
            inv = np.linalg.pinv(cov)
            det = np.linalg.det(cov)
            det = det if det > 0 else 1e-12
            diff = x - mu
            quad = np.sum(diff @ inv * diff, axis=1)
            const = -0.5 * (mu.size * np.log(2 * np.pi) + np.log(det))
            out[:, idx] = const - 0.5 * quad
        return out if T > 1 else out[0]

    def predict_next(self, last_state: str | None = None) -> Dict[str, float]:
        """Return distribution over next states given last_state. If last_state is None, use pi."""
        if last_state is None:
            probs = self.pi.copy()
        else:
            i = self.state_to_idx.get(last_state)
            if i is None:
                probs = self.pi.copy()
            else:
                probs = self.A[i]
        return {s: float(p) for s, p in zip(self.states, probs)}

    def viterbi(self, obs_seq: np.ndarray) -> Tuple[List[int], float]:
        # classic viterbi using log probabilities
        T = obs_seq.shape[0]
        logA = np.log(self.A + 1e-12)
        logpi = np.log(self.pi + 1e-12)
        B = self.emission_log_likelihood(obs_seq)  # shape (T,n)

        dp = np.full((T, self.n), -np.inf)
        ptr = np.zeros((T, self.n), dtype=int)

        dp[0] = logpi + B[0]
        for t in range(1, T):
            for j in range(self.n):
                vals = dp[t - 1] + logA[:, j]
                ptr[t, j] = int(np.argmax(vals))
                dp[t, j] = np.max(vals) + B[t, j]

        last = int(np.argmax(dp[T - 1]))
        path = [last]
        for t in range(T - 1, 0, -1):
            last = ptr[t, last]
            path.append(last)
        path.reverse()
        log_prob = float(np.max(dp[T - 1]))
        return path, log_prob