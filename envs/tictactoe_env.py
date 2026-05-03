import gymnasium as gym
import numpy as np

class TicTacToeEnv(gym.Env):

    def __init__(self):

        self.observation_space = gym.spaces.Box(low=0, high=2, shape=(9,), dtype=np.int8)
        self.action_space = gym.spaces.Discrete(9) # What position in the grid to place?

        # Initialization of variables
        self.grid = np.zeros(9, dtype=np.int8)  # Positions are [1, 2, 3, 4, 5, 6, 7, 8, 9], 3x3 matrix flattened
        self.opponent_policy = None # Will be set externally


    def check_winner(self):
        # Takes grid of 1's, 2's, and 0's, and checks who has a line of 3
        # This is done by masking 1's and 2's per player and summing and comparing to 3. More robust than straight up sums of 1's or 2's
        
        grid = self.grid.reshape(3, 3)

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

    def set_opponent(self, policy):
        # Called by callback whenever a new checkpoint is ready
        self.opponent_policy = policy
    
    def opponent_move(self):
        empty = np.where(self.grid == 0)[0]
        if len(empty) == 0:
            return  # no moves available, step() will catch the draw


        # Old agent makes a move, and it is forcibly valid
        if self.opponent_policy is None:
                action = np.random.choice(empty)
        else:
            predicted_action, _ = self.opponent_policy.predict(self.grid, deterministic=False)
            # fall back to random if predicted action is occupied
            action = predicted_action if self.grid[predicted_action] == 0 else np.random.choice(empty)
        
        self.grid[action] = 1

    def step(self, action):
        done = False
        reward = 0

        # Penalization if invalid move
        if self.grid[action] != 0:
            return self.grid, -10, True, False, {"termination_reason": "invalid move"}

        # The agent's chosen position being placed
        self.grid[action] = 2

        # Has anyone won the game?
        winner = self.check_winner()
        if winner == 2:
            return self.grid, 5, True, False, {"termination_reason": "current agent won"}
        elif winner == 3:
            return self.grid, 1, True, False, {"termination_reason": "draw"}

        # Old agent makes a move
        self.opponent_move()

        # Has anyone won the game?
        winner = self.check_winner()
        if winner == 1:
            return self.grid, -5, True, False, {"termination_reason": "current agent lost"}
        elif winner == 3:
            return self.grid, 1, True, False, {"termination_reason": "draw"}

        return self.grid, 0, False, False, {"info": "regular step"}
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Resetting the grid without erasing object from memory
        self.grid[:] = 0

        # Choosing who starts first. If opponent, then it chooses
        if np.random.choice([1,2]) == 1:
            self.opponent_move()

        info = {"message": "Reset the environment"}

        return self.grid, info


