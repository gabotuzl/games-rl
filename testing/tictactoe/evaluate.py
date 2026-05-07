from stable_baselines3 import PPO
import numpy as np

def check_winner(grid):
    # Takes grid of 1's, 2's, and 0's, and checks who has a line of 3
    # This is done by masking 1's and 2's per player and summing and comparing to 3. More robust than straight up sums of 1's or 2's
    
    grid = grid.reshape(3, 3)

    for player in [1, 2]:
        mask = (grid == player).astype(int)
        if (
            any(mask[i].sum() == 3 for i in range(3)) or  # rows
            any(mask[:, i].sum() == 3 for i in range(3)) or  # cols
            np.diag(mask).sum() == 3 or
            np.diag(np.fliplr(mask)).sum() == 3
        ):
            return player

    if np.all(grid != 0):
        return 3       # Draw because nobody has won and the grid is full

    return 0


def play_against_agent(model_path):
    model = PPO.load(model_path)
    grid = np.zeros(9, dtype=np.int8)

    def print_board(grid):
        symbols = {0: ".", 1: "X", 2: "O"}
        board = grid.reshape(3, 3)
        for row in board:
            print(" ".join(symbols[x] for x in row))
        print()

    while True:
        print_board(grid)

        # your move (you are player 1)
        try:
            action = int(input("Your move (0-8): "))
            if action not in range(9) or grid[action] != 0:
                print("Invalid move! Try again")
                continue
        except ValueError:
            print("Please enter a number between 0 and 8")
            continue

        grid[action] = 1

        # check if you won
        winner = check_winner(grid)

        if winner == 1:
            print("YOU WON")
            print_board(grid)
            break
        elif winner == 3:
            print("DRAW")
            print_board(grid)
            break

        # agent's move
        agent_action, _ = model.predict(grid, deterministic=True)
        grid[agent_action] = 2
        print(f"Agent played: {agent_action}")

        # did agent win?
        winner = check_winner(grid)

        if winner == 2:
            print("AGENT WON")
            print_board(grid)
            break
        elif winner == 3:
            print("DRAW")
            print_board(grid)
            break

if __name__ == "__main__":
    play_against_agent("models/tictactoe/checkpoints/policy_final.zip")