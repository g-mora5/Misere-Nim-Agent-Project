"""Quick sanity tests. Run:  python test_nim.py"""
import itertools
import random

from nim import (apply_move, exact_win, greedy_agent, legal_moves, make_state, oracle_win,
                 play, random_agent, oracle_agent, random_state)
from agent import AlphaBetaAgent, heuristic_eval


def test_engine():
    assert apply_move((1, 3, 5), (3, 2)) == (1, 1, 5)
    assert apply_move((1, 3, 5), (5, 5)) == (1, 3)
    assert legal_moves((2, 2)) == [(2, 1), (2, 2)]          # identical rows give one move set
    assert play((1,), [random_agent, random_agent], first=0) == 1   # forced to take the last one


def test_oracle_matches_exact_solver():
    count = 0
    for n in range(0, 6):
        for rows in itertools.combinations_with_replacement(range(1, 9), n):
            state = make_state(rows)
            assert exact_win(state) == oracle_win(state), state
            count += 1
    print("oracle == exact solver on", count, "positions")


def test_full_depth_search_is_exact():
    random.seed(1)
    for _ in range(40):
        state = random_state(random.randint(2, 4), 6)
        full = AlphaBetaAgent(heuristic_eval, depth=200)
        move = full.choose(state)
        assert move in legal_moves(state)
        # with unlimited depth the chosen move must be a winning move whenever one exists
        if exact_win(state):
            assert not exact_win(apply_move(state, move)), (state, move)


def test_oracle_beats_everyone_from_winning_side():
    random.seed(2)
    for _ in range(100):
        state = random_state(random.randint(2, 6), 9)
        if not oracle_win(state):
            continue
        assert play(state, [oracle_agent, greedy_agent], first=0) == 0
        assert play(state, [oracle_agent, random_agent], first=0) == 0


if __name__ == "__main__":
    test_engine()
    test_oracle_matches_exact_solver()
    test_full_depth_search_is_exact()
    test_oracle_beats_everyone_from_winning_side()
    print("all tests passed")
