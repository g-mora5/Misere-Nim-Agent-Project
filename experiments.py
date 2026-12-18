"""All experiments for the report/slides. Run:  python experiments.py   (about a few minutes)
Writes results.json. Use --quick for a fast smoke test."""
import argparse
import json
import random
import time

from agent import AlphaBetaAgent, LearnedEval, heuristic_eval
from nim import (apply_move, greedy_agent, make_state, oracle_agent, oracle_win, play,
                 random_agent, random_state)

p = argparse.ArgumentParser()
p.add_argument("--quick", action="store_true")
args = p.parse_args()
Q = args.quick
N_MOVES = 12 if Q else 100         # positions per row count in the move-quality test
N_GAMES = 20 if Q else 150         # start positions for the tournament (each played from both seats)
N_BRUTE = 3 if Q else 12
N_TRICKS = 5 if Q else 40
random.seed(2026)

learned = LearnedEval.load()
variants = json.load(open("ablation_models.json"))
ev = {name: LearnedEval(v["names"], v["weights"], v["bias"]) for name, v in variants.items()}


def winning_position(n_rows, max_size):
    while True:
        s = random_state(n_rows, max_size)
        if oracle_win(s) and len(s) >= 2:
            return s


def is_optimal(state, move):
    return not oracle_win(apply_move(state, move))


def move_quality(agent, positions):
    ok, nodes, secs = 0, 0, 0.0
    for s in positions:
        t = time.perf_counter()
        m = agent(s)
        secs += time.perf_counter() - t
        ok += is_optimal(s, m)
        nodes += getattr(agent, "nodes", 0)
    n = len(positions)
    return {"optimal_pct": 100 * ok / n, "nodes": nodes / n, "ms": 1000 * secs / n}


results = {}

# ---- 1. move quality vs number of rows (random boards, row sizes 1..15) -------------------
agents = {
    "Learned eval, depth 1": AlphaBetaAgent(learned, 1),
    "Learned eval, depth 2": AlphaBetaAgent(learned, 2),
    "Learned eval, depth 3": AlphaBetaAgent(learned, 3),
    "Heuristic, depth 1": AlphaBetaAgent(heuristic_eval, 1),
    "Heuristic, depth 2": AlphaBetaAgent(heuristic_eval, 2),
    "Heuristic, depth 3": AlphaBetaAgent(heuristic_eval, 3),
    "Greedy": greedy_agent,
    "Random": random_agent,
}
row_counts = [3, 4, 5, 6, 8, 10]
results["move_quality"] = {"rows": row_counts, "agents": {k: [] for k in agents}}
for n_rows in row_counts:
    positions = [winning_position(n_rows, 15) for _ in range(N_MOVES)]
    for name, a in agents.items():
        r = move_quality(a, positions)
        results["move_quality"]["agents"][name].append(r)
    print("rows", n_rows, {k: round(v[-1]["optimal_pct"]) for k, v in results["move_quality"]["agents"].items()}, flush=True)

# ---- 2. brute force vs. our depth-limited agent: nodes per move ---------------------------
brute = AlphaBetaAgent(heuristic_eval, depth=500, use_tt=False, use_ordering=False, node_limit=1_500_000)
ours = AlphaBetaAgent(learned, 2)
results["brute_force"] = {"rows": [3, 4, 5, 6], "brute_nodes": [], "brute_capped": [], "ours_nodes": [],
                          "ours_optimal_pct": []}
for n_rows in results["brute_force"]["rows"]:
    positions = [winning_position(n_rows, 7) for _ in range(N_BRUTE)]
    b_nodes, capped, o_nodes, o_ok = [], 0, [], 0
    for s in positions:
        try:
            brute.choose(s)
            b_nodes.append(brute.nodes)
        except RuntimeError:
            b_nodes.append(brute.node_limit)
            capped += 1
        m = ours.choose(s)
        o_nodes.append(ours.nodes)
        o_ok += is_optimal(s, m)
    results["brute_force"]["brute_nodes"].append(sum(b_nodes) / len(b_nodes))
    results["brute_force"]["brute_capped"].append(capped)
    results["brute_force"]["ours_nodes"].append(sum(o_nodes) / len(o_nodes))
    results["brute_force"]["ours_optimal_pct"].append(100 * o_ok / len(positions))
    print("brute vs ours, rows", n_rows, results["brute_force"]["brute_nodes"][-1], results["brute_force"]["ours_nodes"][-1], flush=True)

# ---- 3. do move ordering and the transposition table help? (depth 4, learned eval) ----------
results["tricks"] = {}
positions = [winning_position(6, 10) for _ in range(N_TRICKS)]
for label, tt, order in [("TT + ordering", True, True), ("ordering only", False, True),
                         ("TT only", True, False), ("neither", False, False)]:
    a = AlphaBetaAgent(learned, 4, use_tt=tt, use_ordering=order, node_limit=3_000_000)
    nodes, secs, capped = 0, 0.0, 0
    for s in positions:
        t = time.perf_counter()
        try:
            a.choose(s)
            nodes += a.nodes
        except RuntimeError:
            nodes += a.node_limit
            capped += 1
        secs += time.perf_counter() - t
    results["tricks"][label] = {"nodes": nodes / len(positions), "ms": 1000 * secs / len(positions), "capped": capped}
    print("tricks", label, results["tricks"][label], flush=True)

# ---- 4. evaluator ablation inside the agent (depth 1) ---------------------------------------
results["ablation_play"] = {}
mid = [winning_position(random.randint(4, 8), 15) for _ in range(N_MOVES * 2)]
end = []
while len(end) < N_MOVES * 2:
    s = random_state(random.randint(3, 8), 2)
    if oracle_win(s) and len(s) >= 2:
        end.append(s)
for name in ["full", "no basic features", "no endgame features", "no bit features"]:
    a = AlphaBetaAgent(ev[name], 1)
    results["ablation_play"][name] = {"mid_game": move_quality(a, mid)["optimal_pct"],
                                      "end_game": move_quality(a, end)["optimal_pct"]}
    print("ablation", name, results["ablation_play"][name], flush=True)

# ---- 5. games against random / greedy / perfect-play opponents ------------------------------
players = {"Learned eval, depth 2": AlphaBetaAgent(learned, 2),
           "Heuristic, depth 2": AlphaBetaAgent(heuristic_eval, 2)}
opponents = {"Random": random_agent, "Greedy": greedy_agent, "Perfect (oracle)": oracle_agent}
starts = [random_state(random.randint(3, 8), 12) for _ in range(N_GAMES)]
starts = [s for s in starts if len(s) >= 2]
results["games"] = {"n_starts": len(starts)}
for pname, player in players.items():
    results["games"][pname] = {}
    for oname, opp in opponents.items():
        won_good = n_good = won_bad = n_bad = 0
        for s in starts:
            for seat in (0, 1):                 # seat 0 = player moves first
                agents_ = [player, opp] if seat == 0 else [opp, player]
                winner = play(s, agents_, first=0)
                player_won = (winner == seat)
                theory = oracle_win(s) if seat == 0 else not oracle_win(s)   # does the player's seat win with perfect play?
                if theory:
                    n_good += 1
                    won_good += player_won
                else:
                    n_bad += 1
                    won_bad += player_won
        results["games"][pname][oname] = {
            "win_pct_from_winning_seat": 100 * won_good / max(1, n_good), "n_winning_seat": n_good,
            "win_pct_from_losing_seat": 100 * won_bad / max(1, n_bad), "n_losing_seat": n_bad,
            "win_pct_overall": 100 * (won_good + won_bad) / (n_good + n_bad)}
        print(pname, "vs", oname, results["games"][pname][oname], flush=True)

json.dump(results, open("results.json", "w"), indent=1)
print("saved results.json")
