import random

class HanckeKuhnRegister:
    def __init__(self, n, prf_output):
        self.register0 = prf_output[:n]
        self.register1 = prf_output[n:]

class PoulidorNode:
    def __init__(self):
        self.value = None       # Value of the node
        self.S = None           # Next node through the S edge
        self.S_value = None     # Value of the S edge
        self.L = None           # Next node through the L edge
        self.L_value = None     # Value of the L edge

class PoulidorGraph:
    def __init__(self, n, prf_output):
        # Create 2n nodes in a list
        self.nodes = [PoulidorNode() for _ in range(2 * n)]
        # Save the first node as q0 so it can be accessed later
        self.q0 = self.nodes[0]
        for i in range(2 * n):
            # For each node, set its value and edges according to the protocol
            curr = self.nodes[i]
            curr.value = prf_output[i]
            curr.S = self.nodes[(i + 1) % (2 * n)]
            curr.S_value = prf_output[2 * n + i]
            curr.L = self.nodes[(i + 2) % (2 * n)]
            curr.L_value = curr.S_value ^ 1

class HanckeKuhn():
    def __init__(self, n_rounds, secret_key, delta_t_max):
        self.n_rounds = n_rounds
        self.secret_key = secret_key
        self.delta_t_max = delta_t_max
        self.prover_index = 0
        self.verifier_index = 0

    def slow_phase(self):
        """
        Code for the Prover and Verifier
        Slow phase: Sets up the necessary data structures for the protocol
        """
        # Generate nonce
        nv = random.getrandbits(32)
        # Generate H string
        H = self.prf(self.secret_key, nv)
        self.registers = HanckeKuhnRegister(self.n_rounds, H)
        # Initialize the Prover and Verifier indices
        self.prover_index = 0
        self.verifier_index = 0
        # Generate the sequence of challenges for the Verifier. Since this should only occur
        # once and we need for it to be generated for the Attacker's training, we generate it here
        self.verifier_challenges = [random.randint(0, 1) for _ in range(self.n_rounds)]

    def prf(self, x, nv):
        """
        Code for the Prover and Verifier
        Pseudorandom Function that generates a sequence H (Only used once since the
        result should be the same for both the Prover and Verifier)
        """
        # Simple function to simulate a PRF, replace with a real PRF later on
        rng = random.Random(hash((x, nv)))
        return [rng.randint(0, 1) for _ in range(2 * self.n_rounds)]
    
    def verifier_challenge(self):
        """
        Code for the Verifier
        Verifier sends a challenge bit to the Prover
        """
        if self.verifier_index >= self.n_rounds:
            raise Exception("No more rounds left")
        return self.verifier_challenges[self.verifier_index]

    def prover_response(self, challenge_bit):
        """
        Code for the Prover
        Prover's response to the challenge bit, regardless of whether it's the
        honest verifier or the attacker
        The attacker will call this method pretending to be the Verifier, storing
        the responses from the Prover to use afterwards as the responses to the challenges
        """
        if self.prover_index >= self.n_rounds:
            raise Exception("No more rounds left")
        self.prover_index += 1
        if challenge_bit == 0:
            return self.registers.register0[self.prover_index - 1]
        else:
            return self.registers.register1[self.prover_index - 1]

    def verifier_check(self, challenge_bit, response, training):
        """
        Code for the Verifier
        Verifier checks the response from the Prover against the challenge bit,
        timing constraints checked
        """
        if self.verifier_index >= self.n_rounds:
            raise Exception("No more rounds left")
        self.verifier_index += 1
        if challenge_bit == 0:
            bit = self.registers.register0[self.verifier_index - 1]
        else:
            bit = self.registers.register1[self.verifier_index - 1]
        return response == bit

class Poulidor():
    def __init__(self, n_rounds, secret_key, delta_t_max):
        self.n_rounds = n_rounds
        self.secret_key = secret_key
        self.delta_t_max = delta_t_max
        self.prover_index = 0
        self.verifier_index = 0

    def slow_phase(self):
        """
        Code for the Prover and Verifier
        Slow phase: Sets up the necessary data structures for the protocol
        """
        # Generate nonces
        np = random.getrandbits(32)
        nv = random.getrandbits(32)
        # Generate H string
        H = self.prf(self.secret_key, np, nv)
        self.graph = PoulidorGraph(self.n_rounds, H)
        # Initialize the Prover and Verifier graph states
        self.q0 = self.graph.q0
        self.qp = self.graph.q0
        self.qv = self.graph.q0
        # Generate the sequence of challenges for the Verifier. Since this should only occur
        # once and we need for it to be generated for the Attacker's training, we generate it here
        self.verifier_challenges = [random.randint(0, 1) for _ in range(self.n_rounds)]

    def prf(self, x, np, nv):
        """
        Code for the Prover and Verifier
        Pseudorandom Function that generates a sequence H (Only used once since the
        result should be the same for both the Prover and Verifier)
        """
        # Simple function to simulate a PRF, replace with a real PRF later on
        rng = random.Random(hash((x, np, nv)))
        return [rng.randint(0, 1) for _ in range(4 * self.n_rounds)]

    def verifier_challenge(self):
        """
        Code for the Verifier
        Verifier sends a challenge bit to the Prover
        """
        if self.verifier_index >= self.n_rounds:
            raise Exception("No more rounds left")
        return self.verifier_challenges[self.verifier_index]

    def prover_response(self, challenge_bit):
        """
        Code for the Prover
        Prover's response to the challenge bit, regardless of whether it's the
        honest verifier or the attacker
        The attacker will call this method pretending to be the Verifier, storing
        the responses from the Prover to use afterwards as the responses to the challenges
        """
        if self.prover_index >= self.n_rounds:
            raise Exception("No more rounds left")
        self.prover_index += 1
        if self.qp.S_value == challenge_bit:
            self.qp = self.qp.S
        else:
            self.qp = self.qp.L
        return self.qp.value

    def verifier_check(self, challenge_bit, response, training):
        """
        Code for the Verifier
        Verifier checks the response from the Prover against the challenge bit,
        timing constraints checked
        """
        if self.verifier_index >= self.n_rounds:
            raise Exception("No more rounds left")
        self.verifier_index += 1
        if self.qv.S_value == challenge_bit:
            self.qv = self.qv.S
        else:
            self.qv = self.qv.L
        return response == self.qv.value
