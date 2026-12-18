# Misère Nim agent with a learned evaluation function

Misère Nim: players take any number of objects from one row; whoever takes the last object loses.
The agent learns an evaluation function from exactly solved boards, then plays with a shallow alpha-beta search.

## Files
| File | What it does |
|---|---|
| `nim.py` | Engine, exact solver, perfect-play oracle (referee only), random/greedy/oracle agents |
| `agent.py` | Features, learned and hand-written evaluators, alpha-beta agent (iterative deepening, move ordering, transposition table) |
| `train.py` | Labels boards with the exact solver, trains the evaluator, runs the feature ablation -> `model.json`, `train_results.json` |
| `experiments.py` | Move quality, brute force vs ours, search-trick ablation, evaluator ablation in play, games -> `results.json` |
| `gui.py` | Tkinter GUI (standard library only) |
| `test_nim.py`, `test_gui.py` | Sanity tests (the GUI test needs a display) |
| `make_slides.py` | Builds `NimLearn_Presentation.pptx` from the result files |

## Run
```
pip install numpy scikit-learn           
python test_nim.py                       
python train.py                           
python experiments.py                     
python gui.py                             
```

## Notes and limits
* Row sizes are capped at 15 (features cover 4 bits). The agent and GUI use only the standard library.
* Features are per-bit counts/parities of the row sizes, so the model learns how to combine them; it is not given raw sizes.
* Labels for boards with 7+ rows come from the closed-form oracle, which `test_nim.py` checks against the exact solver (1,287 boards).
* Optimal-move and win-rate numbers use the oracle as the referee.
