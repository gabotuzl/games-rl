from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3 import PPO

class SelfPlayCallback(BaseCallback):
    def __init__(self, env, swap_freq=10_000, save_path="models/tictactoe/checkpoints"):
        super().__init__()
        self.env = env
        self.swap_freq = swap_freq
        self.save_path = save_path
        self.last_swap = 0
        self.log_freq = 2000
        self.update_counter = 0

    def _on_step(self):
        # log outcomes
        infos = self.locals["infos"]
        for info in infos:
            if "termination_reason" in info:
                reason = info["termination_reason"]
                self.logger.record("game/win", int(reason == "current agent won"))
                self.logger.record("game/loss", int(reason == "current agent lost"))
                self.logger.record("game/draw", int(reason == "draw"))
                self.logger.record("game/invalid_move", int(reason == "invalid move"))

        # log progress
        if self.n_calls % self.log_freq == 0:
            print(
                f"Steps: {self.n_calls:>10,} | "
                f"Total: {self.num_timesteps:>10,} | "
                f"Updates: {self.update_counter}"
            )
        return True 

    def _on_rollout_end(self) -> None:
        """Called after each full rollout collection — i.e., each PPO update."""
        self.update_counter += 1
        print(f"\n---- PPO UPDATE #{self.update_counter} ----\n")

        # log opponent swaps
        if self.num_timesteps - self.last_swap >= self.swap_freq:
            # save current policy
            path = f"{self.save_path}/policy_{self.num_timesteps}.zip"
            self.model.save(path)

            # load it as the new opponent
            new_opponent = PPO.load(path, device='cpu')
            del self.env.opponent_policy
            self.env.set_opponent(new_opponent)

            self.last_swap = self.num_timesteps
            print(f"Swapped opponent at timestep {self.num_timesteps}")
        
