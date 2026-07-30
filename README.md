# 2048-AI

A headless 2048 game engine and a reinforcement learning agent that
learns to play it, plus a pygame GUI to watch (or play yourself).

## How it works

- **engine.py** — core game logic (slide, merge, spawn tiles). Every move
  function returns the score gained, not just the new board.
- **game_env.py** — a small `Game2048` class wrapper used for training.
  Exposes `get_afterstates()`, which is the key hook the RL agent needs:
  the board state right after a slide/merge but *before* the random tile
  spawns.
- **td_agent.py** — the RL agent. Uses **TD learning with an n-tuple
  network** (Szubert & Jaśkowski, 2014), the approach behind most strong
  2048 bots. It learns a value function over board states from rows and
  columns of the grid, and updates itself after every move by comparing
  consecutive afterstates.
- **play.py** — pygame GUI with a live score + move counter.

## Setup

pip install -r requirements.txt

## Train the agent

python3 td_agent.py

This trains for 10000 episodes and saves td_weights.npz. Increase
n_episodes in td_agent.py for a stronger agent — a few tens of
thousands of episodes gets noticeably better play.

## Play

python3 play.py             # play yourself (WASD or arrow keys)
python3 play.py --ai        # watch the trained agent play
python3 play.py --ai --fast # AI plays with no delay between moves
