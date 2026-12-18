"""Tkinter GUI for Misere Nim. Standard library only.  Run:  python gui.py

Click a stick to take it and every stick to its right in that row. Whoever takes the LAST stick loses.
Each side can be a human or an agent, so you can play the agent, watch two agents, or play a friend.
"""
import os
import tkinter as tk
from tkinter import ttk

from agent import AlphaBetaAgent, LearnedEval
from nim import apply_move, greedy_agent, make_state, random_agent

STICK_W, STICK_H, GAP, ROW_H, LEFT, TOP = 22, 38, 8, 56, 70, 24
BLUE, RED, ORANGE, GREY = "#2f6fb0", "#d9534f", "#f0a030", "#d5d9de"
PLAYER_TYPES = ["Human", "NimLearn agent", "Greedy", "Random"]


class NimGUI:
    DELAY, FLASH = 700, 450           # milliseconds before an agent moves / how long its move is highlighted

    def __init__(self, root):
        self.root = root
        root.title("Misère Nim - NimLearn")
        root.configure(bg="#f4f5f7")
        model = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.json")
        self.evaluator = LearnedEval.load(model)
        self.agents = {}                       # cache of agents by search depth
        self.rows, self.turn, self.over, self.busy, self.game_id = [], 0, True, False, 0

        top = ttk.Frame(root, padding=(12, 10))
        top.pack(fill="x")
        ttk.Label(top, text="Rows:").grid(row=0, column=0, sticky="w")
        self.rows_var = tk.StringVar(value="3 5 7 9")
        ttk.Entry(top, textvariable=self.rows_var, width=18).grid(row=0, column=1, padx=(4, 14))
        self.p_vars = [tk.StringVar(value="Human"), tk.StringVar(value="NimLearn agent")]
        for i in range(2):
            ttk.Label(top, text=f"Player {i + 1}:").grid(row=0, column=2 + 2 * i, sticky="w")
            ttk.Combobox(top, textvariable=self.p_vars[i], values=PLAYER_TYPES, width=15,
                         state="readonly").grid(row=0, column=3 + 2 * i, padx=(4, 12))
        ttk.Label(top, text="Agent depth:").grid(row=1, column=0, sticky="w", pady=(8, 0))
        self.depth_var = tk.IntVar(value=2)
        ttk.Spinbox(top, from_=1, to=4, textvariable=self.depth_var, width=4).grid(
            row=1, column=1, sticky="w", padx=4, pady=(8, 0))
        self.show_eval = tk.BooleanVar(value=True)
        ttk.Checkbutton(top, text="Show agent's evaluation", variable=self.show_eval,
                        command=self.update_status).grid(row=1, column=2, columnspan=2, sticky="w", pady=(8, 0))
        ttk.Button(top, text="New game", command=self.new_game).grid(row=1, column=5, columnspan=2,
                                                                      sticky="e", pady=(8, 0))

        self.canvas = tk.Canvas(root, width=760, height=300, bg="white", highlightthickness=1,
                                highlightbackground="#c9ced6")
        self.canvas.pack(padx=12)
        self.canvas.bind("<Motion>", self.on_hover)
        self.canvas.bind("<Leave>", lambda e: self.draw())
        self.canvas.bind("<Button-1>", self.on_click)
        self.hover = None                      # (row, first stick that would be removed)

        self.status = tk.StringVar()
        self.eval_text = tk.StringVar()
        ttk.Label(root, textvariable=self.status, font=("Helvetica", 14, "bold"),
                  background="#f4f5f7").pack(pady=(10, 0))
        ttk.Label(root, textvariable=self.eval_text, background="#f4f5f7",
                  foreground="#555").pack(pady=(2, 0))
        ttk.Label(root, text="Misère rule: whoever takes the last stick loses. "
                             "Click a stick to take it and all sticks to its right.",
                  background="#f4f5f7", foreground="#555").pack(pady=(2, 12))
        self.new_game()

    # ---------------------------------------------------------------- game flow
    def new_game(self):
        try:
            rows = [int(x) for x in self.rows_var.get().replace(",", " ").split()]
            assert 1 <= len(rows) <= 10 and all(1 <= r <= 15 for r in rows) and sum(rows) > 1
        except (ValueError, AssertionError):
            self.status.set("Enter 1-10 row sizes between 1 and 15, e.g.  3 5 7 9")
            self.eval_text.set("")
            return
        self.game_id += 1
        self.rows, self.turn, self.over, self.busy, self.hover = rows, 0, False, False, None
        self.canvas.config(height=TOP * 2 + ROW_H * len(rows))
        self.draw()
        self.update_status()
        self.next_turn()

    def player_type(self, who):
        return self.p_vars[who].get()

    def next_turn(self):
        if self.over or self.player_type(self.turn) == "Human":
            return
        self.busy = True
        gid = self.game_id
        self.root.after(self.DELAY, lambda: self.agent_move(gid))

    def agent_move(self, gid):
        if gid != self.game_id or self.over:
            return
        state = make_state(self.rows)
        kind = self.player_type(self.turn)
        if kind == "NimLearn agent":
            depth = max(1, min(4, self.depth_var.get()))
            if depth not in self.agents:
                self.agents[depth] = AlphaBetaAgent(self.evaluator, depth)
            size, take = self.agents[depth].choose(state)
        elif kind == "Greedy":
            size, take = greedy_agent(state)
        else:
            size, take = random_agent(state)
        row = self.rows.index(size)
        self.flash(row, size - take, gid)

    def flash(self, row, first, gid):
        """Show which sticks the agent is about to take, then take them."""
        self.hover = (row, first, ORANGE)
        self.draw()
        self.root.after(self.FLASH, lambda: self.finish_move(row, first, gid))

    def finish_move(self, row, first, gid):
        if gid != self.game_id:
            return
        self.busy, self.hover = False, None
        self.take(row, first)

    def take(self, row, first):
        self.rows[row] = first
        self.draw()
        if sum(self.rows) == 0:
            self.over = True
            loser, winner = self.turn + 1, 2 - self.turn
            self.status.set(f"Player {winner} wins!  (Player {loser} took the last stick)")
            self.eval_text.set("")
            return
        self.turn = 1 - self.turn
        self.update_status()
        self.next_turn()

    def update_status(self):
        if self.over or not self.rows:
            return
        who = self.turn + 1
        self.status.set(f"Player {who} ({self.player_type(self.turn)}) to move")
        if self.show_eval.get():
            p = self.evaluator.prob_win(make_state(self.rows))
            self.eval_text.set(f"Agent's evaluation: the player to move wins with probability {p:.2f}")
        else:
            self.eval_text.set("")

    # ---------------------------------------------------------------- drawing and mouse
    def stick_at(self, event):
        for r, n in enumerate(self.rows):
            y0 = TOP + r * ROW_H
            if y0 <= event.y <= y0 + STICK_H:
                j = (event.x - LEFT) // (STICK_W + GAP)
                if 0 <= j < n and (event.x - LEFT) % (STICK_W + GAP) <= STICK_W:
                    return r, j
        return None

    def human_turn(self):
        return not self.over and not self.busy and self.player_type(self.turn) == "Human"

    def on_hover(self, event):
        hit = self.stick_at(event) if self.human_turn() else None
        new = (hit[0], hit[1], RED) if hit else None
        if new != self.hover:
            self.hover = new
            self.draw()

    def on_click(self, event):
        if not self.human_turn():
            return
        hit = self.stick_at(event)
        if hit:
            row, first = hit
            self.hover = None
            self.take(row, first)

    def draw(self):
        c = self.canvas
        c.delete("all")
        for r, n in enumerate(self.rows):
            y0 = TOP + r * ROW_H
            c.create_text(LEFT - 14, y0 + STICK_H / 2, text=str(n), anchor="e",
                          font=("Helvetica", 13, "bold"), fill="#333")
            marked = self.hover[1] if self.hover and self.hover[0] == r else None
            for j in range(max(n, 0)):
                x0 = LEFT + j * (STICK_W + GAP)
                color = BLUE
                if marked is not None and j >= marked:
                    color = self.hover[2]
                c.create_rectangle(x0, y0, x0 + STICK_W, y0 + STICK_H, fill=color, outline="")
            if n == 0:
                c.create_line(LEFT, y0 + STICK_H / 2, LEFT + 60, y0 + STICK_H / 2, fill=GREY, dash=(4, 4))


if __name__ == "__main__":
    root = tk.Tk()
    NimGUI(root)
    root.mainloop()
