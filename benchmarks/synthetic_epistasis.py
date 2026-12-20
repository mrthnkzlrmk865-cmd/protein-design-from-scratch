"""Controlled synthetic fitness landscapes with known higher-order epistasis.

This module builds a *synthetic* fitness function over a small number of
variable positions whose interaction structure is specified exactly and kept
for evaluation. It exists to answer one modelling question honestly: does a
GNN residual on top of a pairwise Potts model actually help when the landscape
contains genuine higher-order (3-way, 4-way, ...) interactions that a pairwise
model provably cannot represent?

Nothing here is biological. The "fitness" produced is a deterministic function
of a random ground truth; it is **synthetic fitness**, not statistical sequence
energy, not predicted binding energy, and not an experimental measurement (see
docs/robust_annealing_review.md for why those must never be conflated). Its only
purpose is to be a landscape whose true structure we know, so that a model's
success or failure can be attributed to a concrete cause.

Design
------
A sequence is an integer vector ``x`` of length ``n_positions`` with entries in
``[0, n_states)``. The ground-truth fitness is an exact sum of interaction
terms::

    f(x) = sum_T  table_T[ x[p] for p in positions(T) ]

Each term ``T`` acts on an ordered subset of positions of a given *order*
(1 = additive, 2 = pairwise, 3 = third-order, ...) and stores a full
``n_states ** order`` table of contributions. Because the tables are arbitrary,
an order-``k`` term encodes a genuine ``k``-way interaction that no sum of
lower-order terms can reproduce. The exact terms are retained on the returned
object so evaluation can decompose variance by order and build an oracle.

Everything is seeded: a ``GroundTruth`` and every dataset/split it produces are
reproducible from their seeds alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math

import numpy as np

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


@dataclass(frozen=True)
class InteractionTerm:
    """One ``k``-way interaction: a position subset and its contribution table."""

    positions: tuple[int, ...]
    table: np.ndarray  # shape == (n_states,) * len(positions)

    @property
    def order(self) -> int:
        return len(self.positions)

    def contribution(self, X: np.ndarray) -> np.ndarray:
        """Per-sequence contribution of this term. X: (N, n_positions) int."""
        index = tuple(X[:, p] for p in self.positions)
        return self.table[index]


@dataclass(frozen=True)
class GroundTruth:
    """An exact synthetic fitness landscape with known interaction structure."""

    n_positions: int
    n_states: int
    terms: tuple[InteractionTerm, ...]
    seed: int
    pure: bool = False  # True if every term is a centered pure-interaction tensor

    @property
    def order_counts(self) -> dict[int, int]:
        counts: dict[int, int] = {}
        for term in self.terms:
            counts[term.order] = counts.get(term.order, 0) + 1
        return dict(sorted(counts.items()))

    @property
    def max_order(self) -> int:
        return max((t.order for t in self.terms), default=0)

    def _check(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.n_positions:
            raise ValueError(
                f"X must have shape (N, {self.n_positions}); got {X.shape}"
            )
        if X.size and (X.min() < 0 or X.max() >= self.n_states):
            raise ValueError(f"X entries must be in [0, {self.n_states})")
        return X

    def fitness(self, X: np.ndarray) -> np.ndarray:
        """Exact ground-truth fitness for each row of X. Returns (N,) float64."""
        X = self._check(X)
        total = np.zeros(X.shape[0], dtype=np.float64)
        for term in self.terms:
            total += term.contribution(X)
        return total

    def order_contributions(self, X: np.ndarray) -> dict[int, np.ndarray]:
        """Per-order summed contribution, for variance decomposition."""
        X = self._check(X)
        out: dict[int, np.ndarray] = {}
        for term in self.terms:
            acc = out.setdefault(term.order, np.zeros(X.shape[0], dtype=np.float64))
            acc += term.contribution(X)
        return out

    def variance_by_order(self, X: np.ndarray) -> dict[int, float]:
        """Fraction of total fitness variance explained by each order on X.

        This is a *descriptive, sample-based* diagnostic. Shares need not sum to
        1 because, on a finite sample (or for the raw non-pure generator), the
        per-order contributions can be correlated; it is not an exact ANOVA
        decomposition. For an exact decomposition use a pure ground truth and
        ``population_variance_by_order``.
        """
        X = self._check(X)
        contribs = self.order_contributions(X)
        total_var = float(np.var(self.fitness(X)))
        if total_var == 0.0:
            return {order: 0.0 for order in contribs}
        return {order: float(np.var(c)) / total_var for order, c in contribs.items()}

    def population_variance_by_order(self) -> dict[int, float]:
        """Exact population variance share per order, over the uniform product
        space. Valid only for a PURE ground truth.

        For pure (fully centered) components placed on distinct position
        subsets, the components are pairwise orthogonal under the uniform
        measure and each has zero mean, so the total variance is exactly the sum
        of per-term variances E[f_T^2] = mean(table^2), and the per-order shares
        form an exact decomposition. This is the only variance statement we call
        exact (brief section 2).
        """
        if not self.pure:
            raise ValueError(
                "population_variance_by_order is exact only for a pure ground "
                "truth (make_ground_truth(pure=True)); use variance_by_order for "
                "the sample-based descriptive diagnostic"
            )
        var: dict[int, float] = {}
        for term in self.terms:
            var[term.order] = var.get(term.order, 0.0) + float(np.mean(term.table ** 2))
        total = sum(var.values())
        if total == 0.0:
            return {order: 0.0 for order in sorted(var)}
        return {order: v / total for order, v in sorted(var.items())}


def _center_all_axes(table: np.ndarray) -> np.ndarray:
    """Project a tensor onto the pure-interaction subspace.

    Subtracting the mean along each axis in turn yields a tensor whose sum over
    ANY single axis (with the others fixed) is zero. The per-axis centering
    operators commute, so after centering every axis the zero-marginal property
    holds simultaneously for all axes (ANOVA / Mobius pure-interaction
    component). A pure order-k tensor therefore has no lower-order marginal
    contribution.
    """
    t = np.array(table, dtype=np.float64)
    for axis in range(t.ndim):
        t = t - t.mean(axis=axis, keepdims=True)
    return t


def make_ground_truth(
    n_positions: int,
    n_states: int,
    order_counts: dict[int, int],
    magnitudes: dict[int, float],
    seed: int,
    include_all_singletons: bool = True,
    pure: bool = False,
) -> GroundTruth:
    """Build a seeded ground truth with the requested interaction orders.

    order_counts maps interaction order -> number of terms of that order. If
    ``include_all_singletons`` is True, order 1 covers every position (an
    additive background) regardless of its count entry. For order >= 2, that
    many *distinct* position subsets are sampled without replacement.
    magnitudes maps order -> standard deviation of that order's raw table.

    pure=False (default, backward compatible): each term is a *raw* random
    Gaussian table. Such a raw order-k table generally contains lower-order
    components too (its marginals do not vanish), so "order k" there means
    "a term indexed by k positions", not "a pure k-way interaction".

    pure=True: each term is centered with ``_center_all_axes`` to a pure k-way
    interaction with vanishing lower-order marginals. On distinct position
    subsets these components are pairwise orthogonal under the uniform measure,
    which is what makes ``population_variance_by_order`` an exact decomposition.
    """
    if n_positions < 1:
        raise ValueError("n_positions must be >= 1")
    if n_states < 2:
        raise ValueError("n_states must be >= 2")
    rng = np.random.default_rng(seed)

    terms: list[InteractionTerm] = []
    for order in sorted(order_counts):
        if order < 1:
            raise ValueError("interaction order must be >= 1")
        if order > n_positions:
            raise ValueError(
                f"order {order} exceeds n_positions {n_positions}"
            )
        mag = float(magnitudes[order])
        if order == 1 and include_all_singletons:
            subsets = [(i,) for i in range(n_positions)]
        else:
            max_subsets = math.comb(n_positions, order)
            count = min(order_counts[order], max_subsets)
            subsets = _sample_distinct_subsets(n_positions, order, count, rng)
        for positions in subsets:
            table = rng.normal(0.0, mag, size=(n_states,) * order)
            if pure:
                table = _center_all_axes(table)
            terms.append(InteractionTerm(tuple(positions), table))

    return GroundTruth(
        n_positions=n_positions, n_states=n_states, terms=tuple(terms),
        seed=seed, pure=pure,
    )


def _sample_distinct_subsets(
    n_positions: int, order: int, count: int, rng: np.random.Generator
) -> list[tuple[int, ...]]:
    all_subsets = list(combinations(range(n_positions), order))
    chosen = rng.choice(len(all_subsets), size=count, replace=False)
    return [all_subsets[i] for i in sorted(chosen.tolist())]


def discrete_interaction_contrast(
    predict_one: "callable",
    positions: tuple[int, ...],
    base_sequence: np.ndarray,
    state_pairs: list[tuple[int, int]],
) -> float:
    """The k-way mixed finite-difference contrast of a scalar sequence function.

    For positions ``(p_1..p_k)`` and a (lo, hi) state pair per position, this is
    the alternating sum over the 2^k corners::

        sum_{b in {0,1}^k} (-1)^(k - sum b) f(seq with p_m set to pair_m[b_m])

    holding all other positions at ``base_sequence``. If ``f`` has no genuine
    k-way interaction among these positions (e.g. f is at most pairwise and
    k=3), this contrast is exactly zero. A nonzero value is direct evidence of a
    k-way interaction. ``predict_one`` maps a single (L,) int sequence to a
    scalar.
    """
    from itertools import product

    k = len(positions)
    base = np.asarray(base_sequence).copy()
    total = 0.0
    for bits in product((0, 1), repeat=k):
        seq = base.copy()
        for pos, bit, pair in zip(positions, bits, state_pairs):
            seq[pos] = pair[bit]
        sign = -1.0 if (k - sum(bits)) % 2 else 1.0
        total += sign * float(predict_one(seq))
    return total


# --------------------------------------------------------------------------- #
# Datasets and leakage-safe splits
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Dataset:
    """A set of unique sequences with exact and (optionally) noisy fitness."""

    X: np.ndarray            # (N, n_positions) int
    y_true: np.ndarray       # (N,) exact ground-truth fitness
    y_obs: np.ndarray        # (N,) observed target (y_true + noise, or == y_true)
    noise_std: float

    def __len__(self) -> int:
        return self.X.shape[0]

    def subset(self, idx: np.ndarray) -> "Dataset":
        idx = np.asarray(idx)
        return Dataset(self.X[idx], self.y_true[idx], self.y_obs[idx], self.noise_std)


def sample_unique_sequences(
    n_positions: int, n_states: int, n_samples: int, rng: np.random.Generator
) -> np.ndarray:
    """Sample up to n_samples *distinct* sequences uniformly from the space."""
    space = n_states ** n_positions
    n_samples = min(n_samples, space)
    seen: set[tuple[int, ...]] = set()
    rows: list[tuple[int, ...]] = []
    # Rejection sampling; fine while n_samples << space. Guard against the
    # pathological near-saturation case with a bounded number of attempts.
    attempts = 0
    max_attempts = 50 * n_samples + 1000
    while len(rows) < n_samples and attempts < max_attempts:
        row = tuple(int(v) for v in rng.integers(0, n_states, size=n_positions))
        attempts += 1
        if row not in seen:
            seen.add(row)
            rows.append(row)
    return np.array(rows, dtype=np.int64)


def make_dataset(
    gt: GroundTruth, n_samples: int, seed: int, noise_std: float = 0.0
) -> Dataset:
    """Sample unique sequences and evaluate the ground truth on them."""
    if noise_std < 0:
        raise ValueError("noise_std must be >= 0")
    rng = np.random.default_rng(seed)
    X = sample_unique_sequences(gt.n_positions, gt.n_states, n_samples, rng)
    y_true = gt.fitness(X)
    if noise_std > 0:
        y_obs = y_true + rng.normal(0.0, noise_std, size=len(y_true))
    else:
        y_obs = y_true.copy()
    return Dataset(X=X, y_true=y_true, y_obs=y_obs, noise_std=float(noise_std))


@dataclass(frozen=True)
class Split:
    """Train/val/test partition of a Dataset, plus how it was produced."""

    train: Dataset
    val: Dataset
    test: Dataset
    kind: str  # "interpolation" or "extrapolation"
    note: str = ""


def interpolation_split(
    data: Dataset, seed: int, val_fraction: float = 0.15, test_fraction: float = 0.20
) -> Split:
    """Random train/val/test over unique sequences (tests interpolation)."""
    if not 0 < test_fraction < 1 or not 0 <= val_fraction < 1:
        raise ValueError("fractions must satisfy 0<=val<1 and 0<test<1")
    if val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction + test_fraction must be < 1")
    n = len(data)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_test = max(1, int(round(n * test_fraction)))
    n_val = int(round(n * val_fraction))
    test_idx = perm[:n_test]
    val_idx = perm[n_test:n_test + n_val]
    train_idx = perm[n_test + n_val:]
    return Split(
        train=data.subset(train_idx),
        val=data.subset(val_idx),
        test=data.subset(test_idx),
        kind="interpolation",
        note=f"random split seed={seed}",
    )


def extrapolation_split(
    data: Dataset,
    held_positions: tuple[int, ...],
    seed: int,
    test_combo_fraction: float = 0.30,
    val_fraction: float = 0.15,
) -> Split:
    """Hold out unseen joint state-combinations at ``held_positions``.

    Every distinct assignment of states to ``held_positions`` is placed wholly
    in train or wholly in test. Test sequences therefore realize combinations at
    those positions that never appear in training, which is the generalization a
    higher-order interaction model must achieve. Validation is carved from the
    training combinations (so it is interpolation-like, for early stopping).
    """
    if not held_positions:
        raise ValueError("held_positions must be non-empty")
    if not 0 < test_combo_fraction < 1:
        raise ValueError("test_combo_fraction must be in (0, 1)")
    rng = np.random.default_rng(seed)

    keys = [tuple(int(v) for v in data.X[i, held_positions]) for i in range(len(data))]
    unique_keys = sorted(set(keys))
    if len(unique_keys) < 2:
        raise ValueError(
            "need >= 2 distinct combinations at held_positions to split; "
            "increase the dataset size or choose different positions"
        )
    n_test_keys = max(1, int(round(len(unique_keys) * test_combo_fraction)))
    perm = rng.permutation(len(unique_keys))
    test_keys = {unique_keys[i] for i in perm[:n_test_keys].tolist()}

    key_arr = np.array([k in test_keys for k in keys])
    test_idx = np.where(key_arr)[0]
    train_pool = np.where(~key_arr)[0]
    if len(test_idx) == 0 or len(train_pool) == 0:
        raise ValueError("degenerate extrapolation split; adjust fractions/size")

    rng.shuffle(train_pool)
    n_val = int(round(len(train_pool) * val_fraction))
    val_idx = train_pool[:n_val]
    train_idx = train_pool[n_val:]
    return Split(
        train=data.subset(train_idx),
        val=data.subset(val_idx),
        test=data.subset(test_idx),
        kind="extrapolation",
        note=(f"held_positions={held_positions} "
              f"test_combos={n_test_keys}/{len(unique_keys)} seed={seed}"),
    )


# --------------------------------------------------------------------------- #
# Leakage checks
# --------------------------------------------------------------------------- #


def _row_keys(X: np.ndarray) -> set[bytes]:
    return {row.tobytes() for row in np.ascontiguousarray(X)}


def assert_no_sequence_leakage(split: Split) -> None:
    """Raise if any sequence appears in more than one of train/val/test."""
    train_k = _row_keys(split.train.X)
    val_k = _row_keys(split.val.X)
    test_k = _row_keys(split.test.X)
    if train_k & test_k:
        raise AssertionError("train/test sequence leakage detected")
    if train_k & val_k:
        raise AssertionError("train/val sequence leakage detected")
    if val_k & test_k:
        raise AssertionError("val/test sequence leakage detected")


def assert_no_combination_leakage(
    split: Split, held_positions: tuple[int, ...]
) -> None:
    """Raise if any held-position combination appears in both train and test."""
    def combos(X: np.ndarray) -> set[tuple[int, ...]]:
        return {tuple(int(v) for v in X[i, held_positions]) for i in range(X.shape[0])}

    if combos(split.train.X) & combos(split.test.X):
        raise AssertionError("held-combination leakage between train and test")


# --------------------------------------------------------------------------- #
# Metrics (from scratch; validated against scipy in the tests)
# --------------------------------------------------------------------------- #


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 2:
        return float("nan")
    a = a - a.mean()
    b = b - b.mean()
    denom = math.sqrt(float(a @ a) * float(b @ b))
    if denom == 0.0:
        return float("nan")
    return float(a @ b) / denom


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged (as Spearman requires)."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    # Average ranks within tied groups.
    sorted_x = x[order]
    i = 0
    n = len(x)
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        if j - i > 1:
            avg = (i + j - 1) / 2.0
            ranks[order[i:j]] = avg
        i = j
    return ranks


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    return _pearson(_average_ranks(a), _average_ranks(b))


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Pearson, Spearman, RMSE, MAE. NaN correlations for degenerate inputs."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    diff = y_pred - y_true
    return {
        "pearson": _pearson(y_true, y_pred),
        "spearman": _spearman(y_true, y_pred),
        "rmse": float(math.sqrt(float(np.mean(diff ** 2)))),
        "mae": float(np.mean(np.abs(diff))),
    }
