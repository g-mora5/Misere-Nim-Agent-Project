"""GUI smoke test (needs a display, e.g.  xvfb-run -a python3 test_gui.py [screenshot_prefix])"""
import subprocess
import sys
import tkinter as tk

from gui import NimGUI

prefix = sys.argv[1] if len(sys.argv) > 1 else None


def pump(root, ms):
    root.after(ms, root.quit)
    root.mainloop()


def shot(name):
    if prefix:
        subprocess.run(["import", "-window", "root", f"{prefix}_{name}.png"], check=True)


def click(root, gui, row, stick):
    x = 70 + stick * 30 + 5
    y = 24 + row * 56 + 5
    gui.canvas.event_generate("<Motion>", x=x, y=y)
    root.update()
    gui.canvas.event_generate("<Button-1>", x=x, y=y)
    root.update()


root = tk.Tk()
root.geometry("+0+0")
NimGUI.DELAY, NimGUI.FLASH = 30, 30
gui = NimGUI(root)
root.update()

# 1. human (player 1) vs agent (player 2): click row 3 (size 9), stick index 4 -> row keeps 4 sticks
assert gui.rows == [3, 5, 7, 9]
gui.canvas.event_generate("<Motion>", x=70 + 4 * 30 + 5, y=24 + 3 * 56 + 5)
root.update()
shot("hover")
click(root, gui, 3, 4)
assert gui.rows[3] == 4, gui.rows
assert gui.turn == 1
pump(root, 400)                     # the agent answers
assert gui.turn == 0 and sum(gui.rows) < 3 + 5 + 7 + 4, gui.rows
shot("after_agent_move")

# 2. agent vs agent plays a full game to the end
gui.p_vars[0].set("NimLearn agent")
gui.rows_var.set("2 4 5 6")
gui.new_game()
for _ in range(100):
    pump(root, 100)
    if gui.over:
        break
assert gui.over and sum(gui.rows) == 0
print("agent vs agent finished:", gui.status.get())
shot("game_over")

# 3. bad input is handled
gui.rows_var.set("0 99")
gui.new_game()
assert "Enter" in gui.status.get()

# 4. human vs human, finish by taking the last sticks (taking the last one loses)
gui.p_vars[1].set("Human")
gui.p_vars[0].set("Human")
gui.rows_var.set("1 2")
gui.new_game()
click(root, gui, 1, 0)              # player 1 takes the whole row of 2 -> leaves (1)
click(root, gui, 0, 0)              # player 2 must take the last stick and loses
assert gui.over and "Player 1 wins" in gui.status.get(), gui.status.get()
print("GUI tests passed")
