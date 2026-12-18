"""Evaluation functions and the depth-limited alpha-beta agent. Standard library only."""
import json
import math
import os
import random
import time

from nim import apply_move, legal_moves

BITS = 4  # features cover row sizes up to 15

# --------------------------------------------------------------------------
# Features of a position (sorted tuple of row sizes)
# --------------------------------------------------------------------------
FEATURE_GROUPS = {
    "basic": ["rows", "ones", "big", "total10"],
    "bits": [f"cnt{k}" for k in range(BITS)] + [f"par{k}" for k in range(BITS)],
    "endgame": ["all_small", "small_odd"],
}


CAP = 6  # the biggest board seen in training has 6 rows; counts are clipped there so the linear
#          model does not extrapolate wildly on bigger boards. Parities use the true count.


def feature_dict(state):
    ones = sum(1 for r in state if r == 1)
    big = len(state) - ones
    f = {"rows": min(len(state), CAP), "ones": min(ones, CAP), "big": min(big, CAP),
         "total10": min(sum(state), 10 * CAP) / 10.0}
    for k in range(BITS):
        c = sum(1 for r in state if (r >> k) & 1)
        f[f"cnt{k}"] = min(c, CAP)  # how many rows have binary digit k set
        f[f"par{k}"] = c % 2        # parity of that count
    f["all_small"] = 1 if big == 0 else 0
    f["small_odd"] = f["all_small"] * (ones % 2)
    return f


# --------------------------------------------------------------------------
# Evaluation functions: each maps a state to a score in [-1, 1] for the player to move
# --------------------------------------------------------------------------
class LearnedEval:
    """Logistic regression over the features above; weights are stored in model.json."""

    def __init__(self, names, weights, bias):
        self.names, self.weights, self.bias = names, weights, bias
        self.cache = {}

    def prob_win(self, state):
        f = feature_dict(state)
        z = self.bias + sum(w * f[n] for n, w in zip(self.names, self.weights))
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))

    def __call__(self, state):
        v = self.cache.get(state)
        if v is None:
            v = 2.0 * self.prob_win(state) - 1.0
            self.cache[state] = v
        return v

    @staticmethod
    def load(path=None):
        path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.json")
        with open(path) as fh:
            d = json.load(fh)
        return LearnedEval(d["names"], d["weights"], d["bias"])


def heuristic_eval(state):
    """Hand-written baseline. It knows the endgame (all single objects: parity decides; exactly one
    big row: always a win) but has no idea about nim-sums, so with two or more big rows it just
    says "unclear" (0). Search has to do the rest."""
    ones = sum(1 for r in state if r == 1)
    big = len(state) - ones
    if big == 0:
        return 1.0 if ones % 2 == 0 else -1.0
    if big == 1:
        return 1.0
    return 0.0


# --------------------------------------------------------------------------
# Depth-limited alpha-beta (negamax) with iterative deepening, move ordering and a transposition table
# --------------------------------------------------------------------------
EXACT, LOWER, UPPER = 0, 1, 2


class AlphaBetaAgent:
    def __init__(self, evaluate, depth=3, use_tt=True, use_ordering=True, node_limit=None):
        self.evaluate = evaluate
        self.depth = depth
        self.use_tt = use_tt
        self.use_ordering = use_ordering
        self.node_limit = node_limit
        self.nodes = 0          # search nodes visited in the last call to choose()
        self.seconds = 0.0

    # an agent is callable: state -> move
    def __call__(self, state):
        return self.choose(state)

    def choose(self, state):
        start = time.perf_counter()
        self.nodes = 0
        self.tt = {}
        best = None
        for d in range(1, self.depth + 1):          # iterative deepening
            best = self._root(state, d, best)
        self.seconds = time.perf_counter() - start
        return best

    def _ordered(self, state, first=None):
        moves = legal_moves(state)
        if self.use_ordering:
            # try the moves that leave the opponent in the worst-looking position first
            moves.sort(key=lambda m: self.evaluate(apply_move(state, m)))
            if first in moves:
                moves.remove(first)
                moves.insert(0, first)
        return moves

    def _root(self, state, depth, previous_best):
        alpha, beta = -2.0, 2.0
        best_move = None
        for move in self._ordered(state, previous_best):
            value = -self._search(apply_move(state, move), depth - 1, -beta, -alpha)
            if value > alpha or best_move is None:
                alpha, best_move = value, move
        return best_move

    def _search(self, state, depth, alpha, beta):
        self.nodes += 1
        if self.node_limit and self.nodes > self.node_limit:
            raise RuntimeError("node limit")
        if not state:
            return 1.0                       # opponent just took the last object: we win
        if depth == 0:
            return self.evaluate(state)
        original_alpha = alpha
        if self.use_tt:
            entry = self.tt.get(state)
            if entry and entry[0] >= depth:
                _, flag, value = entry
                if flag == EXACT:
                    return value
                if flag == LOWER:
                    alpha = max(alpha, value)
                else:
                    beta = min(beta, value)
                if alpha >= beta:
                    return value
        best = -2.0
        for move in self._ordered(state):
            value = -self._search(apply_move(state, move), depth - 1, -beta, -alpha)
            if value > best:
                best = value
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        if self.use_tt:
            flag = UPPER if best <= original_alpha else (LOWER if best >= beta else EXACT)
            self.tt[state] = (depth, flag, best)
        return best
