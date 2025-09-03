import random
from experiment.agent import BanditLearner, QLearner, SARSALearner

class PreAskGame:
    def __init__(self, agent, protocol, training):
        self.agent = agent
        self.protocol = protocol
        self.training = training
        self.n_rounds = protocol.n_rounds

    """
    Runs a single episode of the game
    Every episode consists of the Prover and Verifier going through the slow phase once,
    obtaining Np, Nv and H, and the Attacker generating its sequence S and interacting with
    the Prover to obtain the sequence R that it will use to respond to the Verifier's challenges,
    who then repeats the fast phase with the Verifier using the responses from the Prover
    """
    def run_episode(self):
        # Generate Np, Nv, H
        self.protocol.slow_phase()
        # Attacker generates its challenges
        S = [random.randint(0, 1) for _ in range(self.n_rounds)]
        # Attacker collects the responses from the Prover
        R = [self.protocol.prover_response(c) for c in S]

        success_count = 0

        if isinstance(self.agent, SARSALearner) and self.n_rounds > 0:
            current_action = self.agent.get_action(0)

        for round_index in range(self.n_rounds):
            if isinstance(self.agent, SARSALearner):
                j = current_action
            else:
                # Get the index from the R sequence for the greedy/exploratory action
                j = self.agent.get_action(round_index)
            # Send stored response from the j-th bit from pre-ask sequence
            response = R[j]
            # Check if response matches expected value
            challenge = self.protocol.verifier_challenge()
            valid = self.protocol.verifier_check(challenge, response, training=self.training)
            # Reward is +1 for correct, 0 otherwise
            reward = 1 if valid else 0
            success_count += reward
            next_round_index = round_index + 1
            done = (round_index == self.n_rounds - 1)

            if isinstance(self.agent, SARSALearner) and not done:
                next_action = self.agent.get_action(next_round_index)
            else:
                next_action = None
            if self.training:
                if isinstance(self.agent, QLearner):
                    self.agent.update(round_index, j, reward, next_round_index, done)
                elif isinstance(self.agent, SARSALearner):
                    self.agent.update(round_index, j, reward, next_round_index,
                                      next_action if next_action is not None else 0, done)
                elif isinstance(self.agent, BanditLearner):
                    self.agent.update(round_index, j, reward)
            if isinstance(self.agent, SARSALearner):
                current_action = next_action
        return success_count / self.n_rounds
