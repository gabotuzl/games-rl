from envs.tictactoe_env import TicTacToeEnv
from stable_baselines3 import PPO
from callbacks.tictactoe_callback import SelfPlayCallback

def tictactoe_train():

    env = TicTacToeEnv()
    model = PPO("MlpPolicy", env, verbose=1, tensorboard_log="./tictactoe_runs/")
    callback = SelfPlayCallback(env, swap_freq=10_000)
    model.learn(total_timesteps = 500_000, callback=callback)

    print("Training finished !")

