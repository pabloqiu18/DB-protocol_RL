import random


class BanditLearner():
    """
    A class to implement the agent specific to the preask strategy
    """
    def __init__(self, alpha, eps, eps_decay, n_rounds):
        self.alpha = alpha
        self.eps = eps
        self.eps_decay = eps_decay
        self.n_rounds = n_rounds
        # A list of weights is defined for each round index, all initialized to 0.0
        # weights[round_index][R_index] = confidence for the R_index response in round_index
        self.weights = [[0.0 for _ in range(n_rounds)] for _ in range(n_rounds)]

    def get_action(self, round_index):
        if random.random() < self.eps:
            # Random choice if random number is less than epsilon (exploration)
            return random.randint(0, self.n_rounds - 1)
        else:
            # Greedy choice based on the highest confidence value
            weights_round = self.weights[round_index]
            highest_confidence = max(weights_round)
            choices = [i for i, confidence in enumerate(weights_round) if confidence == highest_confidence]
            # Choose randomly among the highest confidence choices
            return random.choice(choices)

    def update(self, round_index, R_index, reward):
        """
        Update the weights based on the received reward
        """
        # Get the current confidence for the R_index response in round_index
        current_confidence = self.weights[round_index][R_index]
        # Update the confidence value using the learning rate and reward
        new_confidence = current_confidence + self.alpha * (reward - current_confidence)
        # Ensure the confidence remains within [0, 1]
        self.weights[round_index][R_index] = max(0, min(1, new_confidence))

    def decay_epsilon(self, eps_min):
        self.eps = max(eps_min, self.eps * (1.0 - self.eps_decay))


class QLearner():
    """
    A class to implement the Q-Learning agent specific to the preask strategy
    In this case, instead of a Q-table, we maintain a list of weights for each round_index,
    which is equivalent to having a Q-value for each (state, action) pair.
    """
    def __init__(self, alpha, gamma, eps, eps_decay, n_rounds):
        self.alpha = alpha
        self.gamma = gamma
        self.eps = eps
        self.eps_decay = eps_decay
        self.n_rounds = n_rounds
        # A list of Q-values is defined for each round index, all initialized to 0.0
        # Q[round_index][R_index] = Q-value for the R_index response in round_index
        # which is equivalent to having state-action pairs
        self.Q = [[0.0 for _ in range(n_rounds)] for _ in range(n_rounds)]

    def get_action(self, round_index):
        if random.random() < self.eps:
            # Random choice if random number is less than epsilon (exploration)
            return random.randint(0, self.n_rounds - 1)
        else:
            # Greedy choice based on the highest confidence value
            Q_values = self.Q[round_index]
            best_Q = max(Q_values)
            choices = [i for i, Q_value in enumerate(Q_values) if Q_value == best_Q]
            # Choose randomly among the highest confidence choices
            return random.choice(choices)

    def update(self, round_index, R_index, reward, next_round_index, done):
        """
        Update the Q_values based on the received reward
        """
        # Get the current confidence for the R_index response in round_index
        q = self.Q[round_index][R_index]
        if done:
            target = reward
        else:
            next_best_Q = max(self.Q[next_round_index])
            target = reward + self.gamma * next_best_Q
        self.Q[round_index][R_index] = q + self.alpha * (target - q)

    def decay_epsilon(self, eps_min):
        self.eps = max(eps_min, self.eps * (1.0 - self.eps_decay))


class SARSALearner():
    """
    A class to implement the SARSA-Learning agent specific to the preask strategy
    In this case, instead of a Q-table, we maintain a list of weights for each round_index,
    which is equivalent to having a Q-value for each (state, action) pair.
    """
    def __init__(self, alpha, gamma, eps, eps_decay, n_rounds):
        self.alpha = alpha
        self.gamma = gamma
        self.eps = eps
        self.eps_decay = eps_decay
        self.n_rounds = n_rounds
        # A list of Q-values is defined for each round index, all initialized to 0.0
        # Q[round_index][R_index] = Q-value for the R_index response in round_index
        # which is equivalent to having state-action pairs
        self.Q = [[0.0 for _ in range(n_rounds)] for _ in range(n_rounds)]

    def get_action(self, round_index):
        if random.random() < self.eps:
            # Random choice if random number is less than epsilon (exploration)
            return random.randint(0, self.n_rounds - 1)
        else:
            # Greedy choice based on the highest confidence value
            Q_values = self.Q[round_index]
            best_Q = max(Q_values)
            choices = [i for i, Q_value in enumerate(Q_values) if Q_value == best_Q]
            # Choose randomly among the highest confidence choices
            return random.choice(choices)

    def update(self, round_index, R_index, reward, next_round_index, next_R_index, done):
        """
        Update the Q_values based on the received reward
        """
        # Get the current confidence for the R_index response in round_index
        q = self.Q[round_index][R_index]
        if done:
            target = reward
        else:
            target = reward + self.gamma * self.Q[next_round_index][next_R_index]
        self.Q[round_index][R_index] = q + self.alpha * (target - q)

    def decay_epsilon(self, eps_min):
        self.eps = max(eps_min, self.eps * (1.0 - self.eps_decay))
