"""Transport-batch combinations and conditional Poisson perturbations.

Public RNG arguments create explicitly new streams. A seed alone does not
identify the manuscript's historical samples, whose counts and RNG provenance
were archived separately. These APIs do not run particle transport.
"""
from __future__ import annotations

import numpy as np

POISSON_LEVELS = (1_000_000_000, 500_000_000, 100_000_000, 50_000_000, 10_000_000)


def _rng(value):
    if isinstance(value, np.random.Generator):
        return value
    if value is None:
        raise ValueError("Pass an explicit numpy Generator or seed for a new stream")
    return np.random.default_rng(value)


def _positive_int(value, name):
    if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
        raise ValueError(f"{name} must be a positive integer")
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a positive integer") from exc
    if number <= 0 or number != value:
        raise ValueError(f"{name} must be a positive integer")
    return number


def _counts(values, ndim):
    counts = np.asarray(values)
    if counts.ndim != ndim or not counts.size or not np.issubdtype(counts.dtype, np.number) or np.iscomplexobj(counts):
        raise ValueError(f"Counts must be a nonempty {ndim}D numeric array")
    if not np.isfinite(counts).all() or (counts < 0).any() or not np.equal(counts, np.floor(counts)).all():
        raise ValueError("Raw counts must be finite nonnegative integers")
    if int(counts.max()) > np.iinfo(np.int64).max:
        raise ValueError("Counts exceed int64 capacity")
    return counts.astype(np.int64, copy=False)


def transport_combinations(batch_counts, *, rng, rounds=10, group_size=10, max_round_attempts=1000):
    """Randomly partition source batches each round and sum each group.

    The manuscript supplies 100 disjoint 10^7-proton source batches, repeats
    10 random permutations, and sums consecutive groups of 10, yielding 100
    10^8-proton profiles in round-major order. Each batch appears once per
    round and 10 times overall. Groups within a round are disjoint; rounds
    reuse batches and do not create independent transport histories.

    Before reading any endpoint or error, an entire proposed round is rejected
    if any member set was already used in that condition. A failure after 1000
    attempts is explicit. Selection never uses the PG values or their errors.
    General batch/round sizes are allowed if group_size divides batch count
    and enough distinct member sets exist for the requested rounds.
    Returned source_indices has shape (rounds, groups_per_round, group_size),
    counts shape (rounds*groups_per_round, depth_bins). No total normalization
    or resampling within a batch is performed.
    """
    source = _counts(batch_counts, 2)
    rounds = _positive_int(rounds, "rounds")
    size = _positive_int(group_size, "group_size")
    limit = _positive_int(max_round_attempts, "max_round_attempts")
    if len(source) % size:
        raise ValueError("group_size must divide the number of source batches")
    # Ensure grouped sums cannot silently overflow before using NumPy int64.
    if int(source.max()) * size > np.iinfo(np.int64).max:
        raise ValueError("A group sum may overflow int64")
    generator = _rng(rng)
    used = set()
    accepted, attempts = [], []
    for round_index in range(rounds):
        for attempt in range(1, limit + 1):
            proposed = generator.permutation(len(source)).reshape(-1, size)
            member_sets = [tuple(sorted(row.tolist())) for row in proposed]
            if not any(members in used for members in member_sets):
                accepted.append(proposed)
                attempts.append(attempt)
                used.update(member_sets)
                break
        else:
            raise RuntimeError(f"No unique partition accepted for round {round_index + 1} after {limit} attempts")
    indices = np.stack(accepted)
    counts = source[indices].sum(axis=2, dtype=np.int64).reshape(-1, source.shape[1])
    return dict(counts=counts, source_indices=indices, round_attempts=np.asarray(attempts),
                round_index=np.repeat(np.arange(1, rounds + 1), len(source) // size),
                within_round=np.tile(np.arange(1, len(source) // size + 1), rounds),
                historical_sample_identity=False)


def conditional_poisson(raw_counts, *, rng, target_primaries, reference_primaries=1_000_000_000, replicates=30):
    """Draw independent bins from Poisson(raw * target/reference).

    The raw frozen PG histogram is the fixed conditional mean source. This
    does not resample transport histories, propagate calibration uncertainty,
    or create a new dose reference. Each returned profile is left as counts.
    """
    raw = _counts(raw_counts, 1)
    target = _positive_int(target_primaries, "target_primaries")
    reference = _positive_int(reference_primaries, "reference_primaries")
    repeats = _positive_int(replicates, "replicates")
    lam = raw.astype(float) * (target / reference)
    return _rng(rng).poisson(lam, size=(repeats, raw.size)).astype(np.int64)


def poisson_five_levels(raw_counts, *, rng, reference_primaries=1_000_000_000, replicates=30):
    """Draw the five manuscript count levels using one explicit new stream.

    Levels are sampled in POISSON_LEVELS order. Sequential draws are distinct
    samples, not paired histories across count levels. For many conditions,
    callers may supply separately spawned Generators for condition streams.
    """
    generator = _rng(rng)
    return {level: conditional_poisson(raw_counts, rng=generator, target_primaries=level,
                                      reference_primaries=reference_primaries, replicates=replicates)
            for level in POISSON_LEVELS}
