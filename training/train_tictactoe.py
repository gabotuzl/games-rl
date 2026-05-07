from envs.tictactoe_env import TicTacToeEnv
from stable_baselines3 import PPO
from callbacks.tictactoe_callback import SelfPlayCallback

def tictactoe_train():

    env = TicTacToeEnv()
    model = PPO("MlpPolicy", env, verbose=0, ent_coef=0.05, n_steps=2048, tensorboard_log="./tictactoe_runs/")
    callback = SelfPlayCallback(env)
    model.learn(total_timesteps = 500_000, callback=callback)

    print("Training finished !")

