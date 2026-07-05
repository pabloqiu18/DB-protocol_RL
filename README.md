# Reinforcement Learning for Mafia Fraud Analysis of Distance-Bounding Protocols

This project investigates the use of **reinforcement learning** to evaluate the resistance of **distance-bounding protocols** against **guessing-based mafia fraud attacks**.

Distance-bounding (DB) protocols are designed to prevent relay (mafia) attacks by verifying the physical proximity of a prover through time-constrained challenge-response exchanges. While some protocols provide analytical expressions for the adversary's success probability, others do not. This project explores whether reinforcement learning can automatically discover effective attack strategies and empirically estimate a protocol's resistance.

The protocol is modeled as a reinforcement learning environment in which an attacker learns an optimal guessing policy using the **pre-ask attack strategy**. By interacting repeatedly with the protocol, the agents improve their attack policy to maximize the probability of successfully impersonating the legitimate prover.

## Implemented Protocols

- **Hancke and Kuhn**
- **Poulidor**

These protocols were selected because they represent two different evaluation scenarios:

- **Hancke and Kuhn** has a known analytical success probability, allowing the learned policies to be compared against the theoretical optimum.
- **Poulidor** does not have a closed-form expression, making reinforcement learning useful for empirically estimating its resistance to mafia fraud.

## Implemented Agents

Three different agents were implemented:

| Agent | Description |
|-------|-------------|
| `q` | Q-Learning |
| `s` | SARSA |
| `b` | Baseline agent |

The RL agents learn an attack policy through repeated interaction with the protocol, while the baseline provides a reference for comparison.

---

# Installation

Create the Conda environment:

```bash
conda create -n tfg-env python=3.9.23
conda activate tfg-env
```

Install dependencies (if applicable):

```bash
pip install -r requirements.txt
```

---

# Running Experiments

## Train an Agent

Example using Q-Learning against the Hancke–Kuhn protocol:

```bash
python play.py \
    --rounds 8 \
    --episodes 50000 \
    --alpha 0.2 \
    --eps 0.1 \
    --eps_decay 0.001 \
    --gamma 0.9 \
    --agent q \
    --protocol hancke \
    --path runs/test_agent.pkl
```

## Evaluate a Trained Agent

```bash
python play.py \
    --rounds 8 \
    --agent q \
    --protocol hancke \
    --path runs/test_agent.pkl \
    --load \
    --evaluate
```

To use SARSA instead, simply replace

```text
--agent q
```

with

```text
--agent s
```

---

# Hyperparameter Sweeps

The project supports automated grid searches over multiple hyperparameter combinations.

Example:

```bash
python play.py \
    --sweep \
    --rounds 8 \
    --episodes 25000 \
    --alpha_list 0.05,0.075,0.1,0.15 \
    --eps_list 0.2,0.35,0.5 \
    --eps_decay_list 0.001,0.0025,0.005 \
    --gamma_list 0.8,0.9 \
    --repeats 5 \
    --agent q \
    --protocol hancke
```

The same command can be used with different:

- agents (`q`, `s`, `b`)
- protocols (`hancke`, `poulidor`)
- number of rounds (8 or 16)

---

# Command-Line Arguments

| Argument | Description |
|-----------|-------------|
| `--agent` | Agent to use (`q`, `s`, `b`) |
| `--protocol` | Distance-bounding protocol (`hancke`, `poulidor`) |
| `--rounds` | Number of fast challenge-response rounds |
| `--episodes` | Training episodes |
| `--alpha` | Learning rate |
| `--gamma` | Discount factor |
| `--eps` | Initial ε-greedy exploration rate |
| `--eps_decay` | Exploration decay |
| `--path` | Model save/load location |
| `--load` | Load a previously trained model |
| `--evaluate` | Evaluate without training |
| `--sweep` | Enable hyperparameter sweep mode |
| `--repeats` | Number of repetitions for each configuration |

---

# Repository Structure

```text
.
├── play.py           # Main experiment entry point
├── runs/             # Saved models
└── ...
```

---

# Research Motivation

This project was developed as part of a Bachelor's thesis on the automated analysis of distance-bounding protocols using reinforcement learning.

Rather than deriving attack probabilities analytically, the attacker is modeled as an adaptive reinforcement learning agent capable of discovering effective guessing strategies through interaction. This approach validates theoretical results for protocols such as Hancke–Kuhn and provides empirical estimates of resistance for protocols such as Poulidor, where analytical solutions are unavailable.
