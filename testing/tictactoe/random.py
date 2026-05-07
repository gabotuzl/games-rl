import numpy as np
from stable_baselines3 import PPO


def check_winner(grid: np.ndarray) -> int:
    grid_2d = grid.reshape(3, 3)
    for player in [1, 2]:
        mask = (grid_2d == player).astype(int)
        if (
            any(mask[i].sum() == 3 for i in range(3)) or
            any(mask[:, i].sum() == 3 for i in range(3)) or
            np.diag(mask).sum() == 3 or
            np.diag(np.fliplr(mask)).sum() == 3
        ):
            return player
    if np.all(grid != 0):
        return 3
    return 0


def random_move(grid: np.ndarray) -> int:
    empty = np.where(grid == 0)[0]
    return np.random.choice(empty)


def evaluate_vs_random(model_path: str, n_games: int = 1000, agent_starts: bool = True):
    """
    Evaluate a trained policy against a random opponent.

    Args:
        model_path:   path to the saved .zip policy
        n_games:      number of games to play
        agent_starts: if True agent is always player 2 and opponent moves first half the time
    """
    model = PPO.load(model_path, device="cpu")

    results = {"win": 0, "loss": 0, "draw": 0}
    game_lengths = []

    for _ in range(n_games):
        grid = np.zeros(9, dtype=np.int8)
        done = False
        steps = 0

        # coinflip who starts
        opponent_starts = np.random.choice([True, False])
        if opponent_starts:
            grid[random_move(grid)] = 1

        while not done:
            # agent move (player 2)
            action, _ = model.predict(grid, deterministic=True)
            if grid[action] != 0:
                # invalid move — count as loss
                results["loss"] += 1
                done = True
                break

            grid[action] = 2
            steps += 1

            winner = check_winner(grid)
            if winner == 2:
                results["win"] += 1
                done = True
                break
            elif winner == 3:
                results["draw"] += 1
                done = True
                break

            # random opponent move (player 1)
            grid[random_move(grid)] = 1
            steps += 1

            winner = check_winner(grid)
            if winner == 1:
                results["loss"] += 1
                done = True
            elif winner == 3:
                results["draw"] += 1
                done = True

        game_lengths.append(steps)

    total = sum(results.values())
    print(f"\nEvaluation vs Random ({n_games} games)")
    print(f"Model: {model_path}")
    print("-" * 40)
    print(f"  Win:  {results['win']:>5} ({results['win']/total:.1%})")
    print(f"  Loss: {results['loss']:>5} ({results['loss']/total:.1%})")
    print(f"  Draw: {results['draw']:>5} ({results['draw']/total:.1%})")
    print(f"  Avg game length: {np.mean(game_lengths):.2f} steps")
    print("-" * 40)

    return results


def evaluate_all_checkpoints(checkpoint_dir: str, n_games: int = 500):
    """Evaluate all checkpoints in a directory to see improvement over time."""
    import os

    checkpoints = sorted(
        [f for f in os.listdir(checkpoint_dir) if f.endswith(".zip")],
        key=lambda x: int(''.join(filter(str.isdigit, x)) or 0)
    )

    if not checkpoints:
        print(f"No checkpoints found in {checkpoint_dir}")
        return

    print(f"\nEvaluating {len(checkpoints)} checkpoints...\n")
    print(f"{'Checkpoint':<40} {'Win':>6} {'Loss':>6} {'Draw':>6}")
    print("-" * 60)

    for ckpt in checkpoints:
        path = f"{checkpoint_dir}/{ckpt}"
        results = evaluate_vs_random(path, n_games=n_games)
        total = sum(results.values())
        print(
            f"{ckpt:<40} "
            f"{results['win']/total:>6.1%} "
            f"{results['loss']/total:>6.1%} "
            f"{results['draw']/total:>6.1%}"
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate TicTacToe RL agent vs random opponent")
    parser.add_argument("--model", type=str, default=None, help="Path to a single .zip policy to evaluate")
    parser.add_argument("--checkpoints", type=str, default=None, help="Path to checkpoint directory to evaluate all")
    parser.add_argument("--n_games", type=int, default=1000, help="Number of games to play (default: 1000)")
    args = parser.parse_args()

    if args.model:
        evaluate_vs_random(args.model, n_games=args.n_games)
    elif args.checkpoints:
        evaluate_all_checkpoints(args.checkpoints, n_games=args.n_games)
    else:
        print("Usage:")
        print("  Single model:       python evaluate.py --model models/tictactoe/checkpoints/policy_final.zip")
        print("  All checkpoints:    python evaluate.py --checkpoints models/tictactoe/checkpoints/")
        print("  Custom game count:  python evaluate.py --model policy_final.zip --n_games 5000")