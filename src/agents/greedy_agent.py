"""Manhattan-distance baseline policy."""

import numpy as np

from agents.base_agent import BaseAgent
from environments.grid_world import ACTION_DELTAS, decode_observation


class GreedyAgent(BaseAgent):
    """Chooses a move that strictly reduces Manhattan distance to its goal."""

    def act(self, observation: np.ndarray) -> int:
        (row, column), (goal_row, goal_column) = decode_observation(observation)
        current_distance = abs(row - goal_row) + abs(column - goal_column)
        best_action = 0
        best_distance = current_distance

        for action, (delta_row, delta_column) in enumerate(ACTION_DELTAS[1:], start=1):
            next_row = row + delta_row
            next_column = column + delta_column
            distance = abs(next_row - goal_row) + abs(next_column - goal_column)
            if distance < best_distance:
                best_action = action
                best_distance = distance

        return best_action
