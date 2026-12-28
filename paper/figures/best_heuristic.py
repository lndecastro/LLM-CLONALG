def priority(item, bins):
    """Hybrid with exponential decay for larger slack to keep bins flexible (tighter decay)."""
    remaining = bins - item
    feasible = remaining >= 0
    best_fit = -remaining
    # tighter decay: divisor 15 instead of 20
    flex = -np.exp((remaining - 20) / 15)
    score = np.where(remaining <= 20, best_fit, flex)
    scores = np.where(feasible, score, -np.inf)
    return scores
