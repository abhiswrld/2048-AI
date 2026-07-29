"""
TD learning agent using an n-tuple network, based on the approach from
Szubert & Jaskowski (2014), "Temporal Difference Learning of N-Tuple
Networks for the Game 2048".

The idea:
  - The board is represented as tile EXPONENTS (0 for empty, 1 for tile
    value 2, 2 for tile value 4, 3 for tile value 8, ... 15 for 32768)
    instead of raw values, since exponents make cleaner lookup indices.
  - We define several "n-tuples": small groups of board cells (here, all
    4 rows and all 4 columns). Each tuple has its own lookup table of
    learned weights, one weight per possible combination of exponents
    that could appear in those cells.
  - V(board) = sum of the weight looked up for each tuple's current
    values. This approximates "how good is this board state".
  - We learn using AFTERSTATE TD learning: after choosing a move, we
    update the weights of the afterstate (board right after slide/merge,
    before the random tile spawns) towards (reward + value of the best
    next afterstate).
"""
import random
import numpy as np

# Each tuple is a list of 4 board cell indices (0-15, row-major).
TUPLES = [
    [0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [12, 13, 14, 15],   # rows
    [0, 4, 8, 12], [1, 5, 9, 13], [2, 6, 10, 14], [3, 7, 11, 15],   # cols
]

MAX_EXPONENT = 16  # supports tile values up to 2^15 = 32768


def board_to_exponents(board):
    """Flattens a 4x4 board of tile values into 16 exponents (0 = empty)."""
    flat = [cell for row in board for cell in row]
    exps = []
    for v in flat:
        if v == 0:
            exps.append(0)
        else:
            exps.append(v.bit_length() - 1)  # 2->1, 4->2, 8->3, ...
    return exps


class NTupleNetwork:
    def __init__(self, learning_rate=0.01):
        self.lr = learning_rate
        self.tables = [
            np.zeros(MAX_EXPONENT ** len(t), dtype=np.float64) for t in TUPLES
        ]

    def _tuple_index(self, exps, tuple_cells):
        idx = 0
        for cell in tuple_cells:
            idx = idx * MAX_EXPONENT + exps[cell]
        return idx

    def value(self, board):
        """V(board): sum of all tuple table lookups."""
        exps = board_to_exponents(board)
        total = 0.0
        for table, tuple_cells in zip(self.tables, TUPLES):
            total += table[self._tuple_index(exps, tuple_cells)]
        return total

    def update(self, board, delta):
        """Nudges every tuple's weight for this board by lr * delta."""
        exps = board_to_exponents(board)
        step = self.lr * delta
        for table, tuple_cells in zip(self.tables, TUPLES):
            table[self._tuple_index(exps, tuple_cells)] += step

    def save(self, path):
        np.savez(path, *self.tables)

    def load(self, path):
        data = np.load(path)
        self.tables = [data[f"arr_{i}"] for i in range(len(TUPLES))]


def choose_best_move(net, afterstates):
    """Given {direction: (afterstate_board, reward)}, picks the direction
    that maximizes reward + V(afterstate)."""
    best_dir, best_score = None, -float("inf")
    for direction, (after_board, reward) in afterstates.items():
        score = reward + net.value(after_board)
        if score > best_score:
            best_score = score
            best_dir = direction
    return best_dir


def train_episode(net, game_cls):
    """Plays one full game, learning via afterstate TD as it goes.
    Returns (final_score, max_tile, moves)."""
    game = game_cls()

    prev_after_board = None
    prev_reward = None

    while True:
        afterstates = game.get_afterstates()
        if not afterstates:
            break  # game over

        direction = choose_best_move(net, afterstates)
        after_board, reward = afterstates[direction]

        # TD update for the PREVIOUS afterstate now that we know what
        # happened next (this is the "afterstate" trick: we compare
        # consecutive afterstates, skipping over the random tile spawn).
        if prev_after_board is not None:
            target = prev_reward + reward + net.value(after_board)
            delta = target - net.value(prev_after_board)
            net.update(prev_after_board, delta)

        game.step(direction)
        prev_after_board, prev_reward = after_board, reward

    # Terminal update: no future value, so target is just 0.
    if prev_after_board is not None:
        delta = 0 - net.value(prev_after_board)
        net.update(prev_after_board, delta)

    return game.score, game.max_tile(), game.moves


if __name__ == "__main__":
    from game_env import Game2048

    net = NTupleNetwork(learning_rate=0.01)
    n_episodes = 10000
    scores, tiles = [], []

    for ep in range(1, n_episodes + 1):
        score, tile, moves = train_episode(net, Game2048)
        scores.append(score)
        tiles.append(tile)

        if ep % 200 == 0:
            avg_score = sum(scores[-200:]) / 200
            best_tile = max(tiles[-200:])
            print(f"Episode {ep:5d} | avg score (last 200): {avg_score:8.1f} | "
                  f"best tile (last 200): {best_tile}")

    net.save("td_weights.npz")
    print("Saved weights to td_weights.npz")