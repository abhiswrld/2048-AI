"""
2048 GUI.

Run modes:
    python3 play.py            -> play yourself with WASD / arrow keys
    python3 play.py --ai       -> watch the trained TD agent play
    python3 play.py --ai --fast  -> AI plays with no delay between moves
"""
import argparse
import sys
import pygame

import engine
from game_env import Game2048
from td_agent import NTupleNetwork, choose_best_move

# --- PYGAME SETTINGS ---
pygame.init()
WIDTH, HEIGHT = 400, 480          # extra 80px on top for the HUD
BOARD_TOP = 80
SCREEN = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("2048 AI Engine")
FONT = pygame.font.SysFont("arial", 40, bold=True)
HUD_FONT = pygame.font.SysFont("arial", 24, bold=True)

BACKGROUND_COLOR = (250, 248, 239)
BOARD_BG_COLOR = (187, 173, 160)
EMPTY_CELL_COLOR = (205, 193, 180)
TILE_COLORS = {
    2: (238, 228, 218), 4: (237, 224, 200), 8: (242, 177, 121),
    16: (245, 149, 99), 32: (246, 124, 95), 64: (246, 94, 59),
    128: (237, 207, 114), 256: (237, 204, 97), 512: (237, 200, 80),
    1024: (237, 197, 63), 2048: (237, 194, 46),
}
TEXT_COLORS = {2: (119, 110, 101), 4: (119, 110, 101), "other": (249, 246, 242)}
HUD_TEXT_COLOR = (60, 58, 50)


def draw_board(board, score, moves):
    SCREEN.fill(BACKGROUND_COLOR)

    # --- HUD ---
    score_text = HUD_FONT.render(f"Score: {score}", True, HUD_TEXT_COLOR)
    moves_text = HUD_FONT.render(f"Moves: {moves}", True, HUD_TEXT_COLOR)
    SCREEN.blit(score_text, (10, 25))
    SCREEN.blit(moves_text, (WIDTH - moves_text.get_width() - 10, 25))

    # --- board background ---
    board_rect = pygame.Rect(0, BOARD_TOP, WIDTH, WIDTH)
    pygame.draw.rect(SCREEN, BOARD_BG_COLOR, board_rect)

    cell_size = WIDTH // 4
    padding = 10
    for row in range(4):
        for col in range(4):
            val = board[row][col]
            x = col * cell_size
            y = BOARD_TOP + row * cell_size

            rect = pygame.Rect(x + padding, y + padding,
                                cell_size - 2 * padding, cell_size - 2 * padding)
            color = TILE_COLORS.get(val, (60, 58, 50)) if val != 0 else EMPTY_CELL_COLOR
            pygame.draw.rect(SCREEN, color, rect, border_radius=8)

            if val != 0:
                text_color = TEXT_COLORS[2] if val in (2, 4) else TEXT_COLORS["other"]
                text = FONT.render(str(val), True, text_color)
                text_rect = text.get_rect(center=rect.center)
                SCREEN.blit(text, text_rect)

    pygame.display.update()


def draw_game_over(score):
    overlay = pygame.Surface((WIDTH, HEIGHT))
    overlay.set_alpha(180)
    overlay.fill((0, 0, 0))
    SCREEN.blit(overlay, (0, 0))

    text = FONT.render("GAME OVER", True, (255, 255, 255))
    SCREEN.blit(text, text.get_rect(center=(WIDTH // 2, HEIGHT // 2 - 20)))
    score_text = HUD_FONT.render(f"Final score: {score}", True, (255, 255, 255))
    SCREEN.blit(score_text, score_text.get_rect(center=(WIDTH // 2, HEIGHT // 2 + 30)))
    pygame.display.update()


def play_human():
    game = Game2048()
    clock = pygame.time.Clock()
    running = True

    while running:
        draw_board(game.board, game.score, game.moves)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.KEYDOWN and not game.is_over():
                direction = None
                if event.key in (pygame.K_w, pygame.K_UP):
                    direction = "up"
                elif event.key in (pygame.K_s, pygame.K_DOWN):
                    direction = "down"
                elif event.key in (pygame.K_a, pygame.K_LEFT):
                    direction = "left"
                elif event.key in (pygame.K_d, pygame.K_RIGHT):
                    direction = "right"

                if direction and direction in game.legal_moves():
                    game.step(direction)

        if game.is_over():
            draw_board(game.board, game.score, game.moves)
            draw_game_over(game.score)

        clock.tick(30)

    pygame.quit()
    sys.exit()


def play_ai(fast=False):
    net = NTupleNetwork()
    net.load("td_weights.npz")

    game = Game2048()
    clock = pygame.time.Clock()
    running = True

    while running:
        draw_board(game.board, game.score, game.moves)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False

        if not running:
            break

        if game.is_over():
            draw_game_over(game.score)
            pygame.time.wait(3000)
            break

        afterstates = game.get_afterstates()
        direction = choose_best_move(net, afterstates)
        game.step(direction)

        if not fast:
            pygame.time.wait(80)
        clock.tick(60)

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ai", action="store_true", help="Watch the trained AI play")
    parser.add_argument("--fast", action="store_true", help="No delay between AI moves")
    args = parser.parse_args()

    if args.ai:
        play_ai(fast=args.fast)
    else:
        play_human()