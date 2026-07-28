"""
Core 2048 game engine.

Every move function now returns (new_board, score_gained) instead of
just new_board, so both the GUI and the RL agent can track score.
"""
import random


def new_board():
    return [[0, 0, 0, 0] for _ in range(4)]


def spawn_tile(board):
    empty_cells = []
    for row in range(4):
        for col in range(4):
            if board[row][col] == 0:
                empty_cells.append((row, col))

    if not empty_cells:
        return board

    row, col = random.choice(empty_cells)
    num = random.randint(1, 100)
    new_tile = 2 if num <= 90 else 4
    board[row][col] = new_tile

    return board


def slide_and_merge_row(row):
    """Slides a row left, merges matching adjacent tiles, and reports
    how many points were scored (sum of newly created merged tiles)."""
    filtered_list = [i for i in row if i != 0]

    score_gained = 0
    for i in range(len(filtered_list) - 1):
        if filtered_list[i] == filtered_list[i + 1]:
            filtered_list[i] = filtered_list[i] * 2
            score_gained += filtered_list[i]
            filtered_list[i + 1] = 0

    final_list = [i for i in filtered_list if i != 0]
    while len(final_list) < 4:
        final_list.append(0)

    return final_list, score_gained


def move_left(board):
    new_board_state = []
    total_score = 0
    for row in board:
        slid_row, gained = slide_and_merge_row(row)
        new_board_state.append(slid_row)
        total_score += gained
    return new_board_state, total_score


def move_right(board):
    new_board_state = []
    total_score = 0
    for row in board:
        reversed_row = row[::-1]
        slid_row, gained = slide_and_merge_row(reversed_row)
        new_board_state.append(slid_row[::-1])
        total_score += gained
    return new_board_state, total_score


def move_up(board):
    transposed_board = [list(row) for row in zip(*board)]
    slid_board, gained = move_left(transposed_board)
    return [list(row) for row in zip(*slid_board)], gained


def move_down(board):
    transposed_board = [list(row) for row in zip(*board)]
    slid_board, gained = move_right(transposed_board)
    return [list(row) for row in zip(*slid_board)], gained


MOVES = {
    "up": move_up,
    "down": move_down,
    "left": move_left,
    "right": move_right,
}


def is_game_over(board):
    for row in board:
        if 0 in row:
            return False

    for row in range(4):
        for col in range(3):
            if board[row][col] == board[row][col + 1]:
                return False

    for row in range(3):
        for col in range(4):
            if board[row][col] == board[row + 1][col]:
                return False

    return True


def max_tile(board):
    return max(max(row) for row in board)