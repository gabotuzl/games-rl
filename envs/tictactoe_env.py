import gymnasium as gym
import numpy as np

class TicTacToeEnv(gym.Env):

    def __init__(self):

        self.observation_space = gym.spaces.Box(low=0, high=2, shape=(9,), dtype=np.int8)
        self.action_space = gym.spaces.Discrete(9) # What position in the grid to place?

        # Initialization of variables
        self.grid = np.zeros(9, dtype=np.int8)  # Positions are [1, 2, 3, 4, 5, 6, 7, 8, 9], 3x3 matrix flattened
        self.num_timesteps = 0
        self.opponent_type = 'optimal'

    def rule_based_move(self):
        # Tictactoe is solved, so rule-based is the optimal way to win. The agent will learn to draw optimal play
        empty = np.where(self.grid == 0)[0]
        if len(empty) == 0:
            return

        # 1. win if possible
        for action in empty:
            self.grid[action] = 1
            if self.check_winner() == 1:
                self.grid[action] = 0
                return action
            self.grid[action] = 0

        # 2. block opponent winning move
        for action in empty:
            self.grid[action] = 2
            if self.check_winner() == 2:
                self.grid[action] = 0
                return action
            self.grid[action] = 0

        # 3. fork — find a move that creates two winning threats
        for action in empty:
            self.grid[action] = 1
            winning_threats = self._count_winning_threats(player=1)
            self.grid[action] = 0
            if winning_threats >= 2:
                return action

        # 4. block opponent fork
        for action in empty:
            self.grid[action] = 2
            winning_threats = self._count_winning_threats(player=2)
            self.grid[action] = 0
            if winning_threats >= 2:
                return action

        # 5. center
        if 4 in empty:
            return 4

        # 6. opposite corner
        corner_pairs = [(0, 8), (2, 6)]
        for a, b in corner_pairs:
            if self.grid[a] == 2 and b in empty:
                return b
            if self.grid[b] == 2 and a in empty:
                return a

        # 7. empty corner
        for corner in [0, 2, 6, 8]:
            if corner in empty:
                return corner

        # 8. empty side
        for side in [1, 3, 5, 7]:
            if side in empty:
                return side

    def _count_winning_threats(self, player):
        """Count how many lines have 2 of player's pieces and 1 empty."""
        grid = self.grid.reshape(3, 3)
        threats = 0

        lines = [
            grid[0], grid[1], grid[2],
            grid[:,0], grid[:,1], grid[:,2],
            np.diag(grid),
            np.diag(np.fliplr(grid))
        ]

        for line in lines:
            if np.sum(line == player) == 2 and np.sum(line == 0) == 1:
                threats += 1

        return threats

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
    
    def opponent_move(self, opponent_type):
        empty = np.where(self.grid == 0)[0]
        if len(empty) == 0:
            return

        if opponent_type == 'optimal':
            action = self.rule_based_move()
        elif opponent_type == 'random':
            action = np.random.choice(empty)

        self.grid[action] = 1

    def step(self, action):
        done = False
        reward = 0
        self.num_timesteps += 1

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
        self.opponent_move(self.opponent_type)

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
        self.opponent_type = np.random.choice(['optimal', 'random'])

        # Choosing who starts first. If opponent, then it chooses
        if np.random.choice([1,2]) == 1:
            self.opponent_move(self.opponent_type)

        info = {"message": "Reset the environment"}

        return self.grid, info


