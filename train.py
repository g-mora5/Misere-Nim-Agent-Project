"""Label positions with the exact solver, train the evaluation function, run the feature ablation.

Outputs: model.json (weights used by the agent and the GUI) and train_results.json.
Run:  python train.py
"""
import itertools
import json
import random
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from agent import FEATURE_GROUPS, feature_dict
from nim import exact_win, make_state, oracle_win

random.seed(0)
np.random.seed(0)
MAX_ROWS, MAX_SIZE = 6, 15


def all_positions():
    for n in range(1, MAX_ROWS + 1):
        for rows in itertools.combinations_with_replacement(range(1, MAX_SIZE + 1), n):
            yield tuple(rows)


def metrics(predict, S, y):
    """predict(state) -> bool (True = player to move wins). Losing positions are rare (~6%), so plain
    accuracy is misleading; we also report recall on each class and their mean (balanced accuracy)."""
    p = np.array([bool(predict(s)) for s in S])
    y = np.array(y, dtype=bool)
    win_recall = float(np.mean(p[y]))
    loss_recall = float(np.mean(~p[~y]))
    return {"acc": float(np.mean(p == y)), "win_recall": win_recall, "loss_recall": loss_recall,
            "balanced": (win_recall + loss_recall) / 2}


ENDGAME = [tuple([1] * n) for n in range(7, 13)]   # all-single-object boards, longer than any in training
ENDGAME_TRAIN = [tuple([1] * n) for n in range(1, 7)]
ENDGAME_SET = set(ENDGAME_TRAIN)


def metrics_fast(model, names, S, y):
    p = model.predict(matrix(S, names)) == 1
    y = np.array(y, dtype=bool)
    wr = float(np.mean(p[y])) if y.any() else float("nan")
    lr = float(np.mean(~p[~y])) if (~y).any() else float("nan")
    return {"acc": float(np.mean(p == y)), "win_recall": wr, "loss_recall": lr,
            "balanced": (wr + lr) / 2}


def matrix(states, names):
    return np.array([[feature_dict(s)[n] for n in names] for s in states], dtype=float)


def main():
    t0 = time.time()
    states = list(all_positions())
    labels = np.array([exact_win(s) for s in states], dtype=int)    # exact labels (brute force)
    print(f"labelled {len(states)} positions exactly in {time.time() - t0:.1f}s; "
          f"{labels.mean():.1%} are wins for the player to move")

    idx = np.random.permutation(len(states))
    n_train = int(0.3 * len(states))
    tr, te = list(idx[:n_train]), list(idx[n_train:])
    # the six all-single-object boards are the only endgames in this range: always train on them
    pos = {s: i for i, s in enumerate(states)}
    for s in ENDGAME_TRAIN:
        i = pos[s]
        if i in te:
            te.remove(i)
            tr.append(i)
    tr, te = np.array(tr), np.array(te)
    n_train = len(tr)
    train_s, test_s = [states[i] for i in tr], [states[i] for i in te]
    y_tr, y_te = labels[tr], labels[te]

    # larger positions: 7-12 rows, sizes up to 15. Too big to solve exactly, so use the oracle,
    # which test_nim.py verifies against the exact solver.
    big_s = [make_state([random.randint(1, MAX_SIZE) for _ in range(random.randint(7, 12))])
             for _ in range(20000)]
    y_big = np.array([oracle_win(s) for s in big_s], dtype=int)

    configs = {
        "full": ["basic", "bits", "endgame"],
        "no basic features": ["bits", "endgame"],
        "no bit features": ["basic", "endgame"],
        "no endgame features": ["basic", "bits"],
        "basic only": ["basic"],
    }
    results = {"n_positions": len(states), "n_train": int(n_train), "n_test": len(test_s),
               "n_larger": len(big_s), "win_fraction": float(labels.mean()), "ablation": {}}
    model_saved = False
    variants = {}
    for name, groups in configs.items():
        names = [n for g in groups for n in FEATURE_GROUPS[g]]
        clf = LogisticRegression(C=1000.0, max_iter=20000)
        # the six all-single-object boards are rare but every game ends in one, so they get extra weight
        weights = np.array([100.0 if s in ENDGAME_SET else 1.0 for s in train_s])
        clf.fit(matrix(train_s, names), y_tr, sample_weight=weights)
        results["ablation"][name] = {
            "heldout": metrics_fast(clf, names, test_s, y_te),
            "larger": metrics_fast(clf, names, big_s, y_big),
            "endgame": metrics_fast(clf, names, ENDGAME, [oracle_win(s) for s in ENDGAME]),
            "n_features": len(names)}
        a = results["ablation"][name]
        print(f"{name:22s} held-out acc {a['heldout']['acc']:.4f} loss-recall {a['heldout']['loss_recall']:.3f} | "
              f"larger acc {a['larger']['acc']:.4f} loss-recall {a['larger']['loss_recall']:.3f} | "
              f"endgame acc {a['endgame']['acc']:.2f}")
        if name == "full":
            model_saved = True
        variants[name] = {"names": names, "weights": clf.coef_[0].tolist(), "bias": float(clf.intercept_[0])}

    # small neural net on the same features, for comparison
    names = [n for g in configs["full"] for n in FEATURE_GROUPS[g]]
    mlp = MLPClassifier(hidden_layer_sizes=(16,), max_iter=2000, random_state=0)
    mlp.fit(matrix(train_s, names), y_tr)
    results["mlp"] = {"heldout": metrics_fast(mlp, names, test_s, y_te),
                      "larger": metrics_fast(mlp, names, big_s, y_big),
                      "endgame": metrics_fast(mlp, names, ENDGAME, [oracle_win(s) for s in ENDGAME])}
    print("small neural net (16 hidden)  held-out acc %.4f loss-recall %.3f | larger acc %.4f loss-recall %.3f" %
          (results["mlp"]["heldout"]["acc"], results["mlp"]["heldout"]["loss_recall"],
           results["mlp"]["larger"]["acc"], results["mlp"]["larger"]["loss_recall"]))

    # the hand-written heuristic, scored as a win/loss classifier the same way
    from agent import heuristic_eval
    guess = lambda s: heuristic_eval(s) >= 0          # "unclear" counts as a win guess
    results["heuristic"] = {"heldout": metrics(guess, test_s, y_te), "larger": metrics(guess, big_s, y_big),
                            "endgame": metrics(guess, ENDGAME, [oracle_win(s) for s in ENDGAME])}
    print("hand heuristic                held-out acc %.4f loss-recall %.3f | larger acc %.4f loss-recall %.3f" %
          (results["heuristic"]["heldout"]["acc"], results["heuristic"]["heldout"]["loss_recall"],
           results["heuristic"]["larger"]["acc"], results["heuristic"]["larger"]["loss_recall"]))

    with open("model.json", "w") as fh:                  # the evaluator the agent and GUI use
        json.dump(variants["full"], fh, indent=1)
    with open("ablation_models.json", "w") as fh:        # variants, used by experiments.py
        json.dump(variants, fh, indent=1)
    with open("train_results.json", "w") as fh:
        json.dump(results, fh, indent=1)
    assert model_saved


if __name__ == "__main__":
    main()
