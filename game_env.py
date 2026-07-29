"""
A thin, fast wrapper around engine.py built for RL training.

Key idea for TD learning: we need the "afterstate" (the board right after
a slide/merge, but BEFORE the random tile is spawned) plus the reward
(score gained) for every legal move, without spawning a tile until we've
actually chosen one. That's what get_afterstates() gives us.
"""
import engine

class Game2048:
    def __init__(self):
        self.board = engine.new_board()
        self.board = engine.spawn_tile(self.board)
        self.board = engine.spawn_tile(self.board)
        self.score = 0
        self.moves = 0

    def legal_moves(self):
        """Returns list of directions that would actually change the board."""
        legal = []
        for direction, fn in engine.MOVES.items():
            new_board, _ = fn(self.board)
            if new_board != self.board:
                legal.append(direction)
        return legal

    def get_afterstates(self):
        """For every legal move, returns {direction: (afterstate_board, reward)}
        WITHOUT mutating self.board or spawning any tile."""
        results = {}
        for direction, fn in engine.MOVES.items():
            new_board, reward = fn(self.board)
            if new_board != self.board:
                results[direction] = (new_board, reward)
        return results

    def step(self, direction):
        """Actually applies a move: slide/merge, spawn a tile, update score."""
        fn = engine.MOVES[direction]
        new_board, reward = fn(self.board)
        if new_board == self.board:
            raise ValueError(f"Illegal move: {direction}")
        self.board = engine.spawn_tile(new_board)
        self.score += reward
        self.moves += 1
        return reward

    def is_over(self):
        return engine.is_game_over(self.board)

    def max_tile(self):
        return engine.max_tile(self.board)