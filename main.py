import argparse
from training.train_tictactoe import tictactoe_train

def parse_args():
    parser = argparse.ArgumentParser(description="Game Training !")
    
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tictactoe",      action="store_true", help="Train tictactoe agent")
                        
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.tictactoe:
        tictactoe_train()
