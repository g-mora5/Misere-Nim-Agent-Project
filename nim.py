"""Misere Nim: game engine, exact solver, perfect-play oracle and simple baseline agents.

A state is a sorted tuple of positive row sizes, e.g. (1, 3, 5, 7).
A move is (size, take): "from a row that currently has `size` objects, remove `take`".
Using the size instead of a row index means identical rows are never treated as different moves.

Misere rule: the player who takes the LAST object loses.
"""
import random
import sys

sys.setrecursionlimit(20000)


def make_state(rows):
    return tuple(sorted(r for r in rows if r > 0))


def legal_moves(state):
    moves = []
    for size in sorted(set(state)):
        for take in range(1, size + 1):
            moves.append((size, take))
    return moves


def apply_move(state, move):
    size, take = move
    rows = list(state)
    rows.remove(size)
    if size - take > 0:
        rows.append(size - take)
    rows.sort()
    return tuple(rows)


# --------------------------------------------------------------------------
# Exact solver (brute force with memoization). Used to label training data.
# --------------------------------------------------------------------------
_memo = {(): True}  # empty board: the opponent just took the last object, so the mover wins


def exact_win(state):
    """True if the player to move wins with perfect play."""
    known = _memo.get(state)
    if known is not None:
        return known
    result = False
    for move in legal_moves(state):
        if not exact_win(apply_move(state, move)):
            result = True
            break
    _memo[state] = result
    return result


# --------------------------------------------------------------------------
# Perfect-play oracle (the known closed-form strategy). Only used as a referee
# and as a benchmark. The learned agent never calls it.
# --------------------------------------------------------------------------
def oracle_win(state):
    if all(r == 1 for r in state):      # only single objects left: parity decides
        return len(state) % 2 == 0
    nim_sum = 0
    for r in state:
        nim_sum ^= r
    return nim_sum != 0


def oracle_best_moves(state):
    """Moves that leave the opponent in a losing position (empty list if we are lost)."""
    return [m for m in legal_moves(state) if not oracle_win(apply_move(state, m))]


# --------------------------------------------------------------------------
# Baseline agents: each is a function  state -> move
# --------------------------------------------------------------------------
def random_agent(state):
    return random.choice(legal_moves(state))


def greedy_agent(state):
    """Naive greedy: if it can leave exactly one object it does, otherwise it grabs a whole row."""
    for move in legal_moves(state):
        if apply_move(state, move) == (1,):
            return move
    biggest = state[-1]
    if len(state) > 1 or biggest == 1:
        return (biggest, biggest)
    return (biggest, biggest - 1)


def oracle_agent(state):
    best = oracle_best_moves(state)
    return random.choice(best) if best else random.choice(legal_moves(state))


def play(start, agents, first=0):
    """Play one game. Returns the index (0 or 1) of the winning agent."""
    state, turn = start, first
    while True:
        state = apply_move(state, agents[turn](state))
        if not state:               # the mover took the last object
            return 1 - turn
        turn = 1 - turn


def random_state(n_rows, max_size, rng=random):
    return make_state([rng.randint(1, max_size) for _ in range(n_rows)])
