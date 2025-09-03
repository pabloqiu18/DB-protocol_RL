import argparse
import os
import pickle
import sys
from copy import deepcopy

from experiment.agent import BanditLearner, QLearner, SARSALearner
from experiment.protocol import HanckeKuhn, Poulidor
from experiment.game import PreAskGame

def parse_float_list(s, default_singleton):
    """
    Parse '0.1,0.2,0.3' to a list [0.1,0.2,0.3]. If s is None, return the non-list argument
    """
    if s is None:
        return default_singleton if isinstance(default_singleton, list) else [default_singleton]
    s = s.strip()
    if not s:
        return default_singleton if isinstance(default_singleton, list) else [default_singleton]
    return [float(x) for x in s.split(",")]

def unique_path(base_dir, stem):
    os.makedirs(base_dir, exist_ok=True)
    return os.path.join(base_dir, stem)

def next_run_dir(root):
    os.makedirs(root, exist_ok=True)
    existing = [d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))]
    if existing:
        run_id = max(int(d) for d in existing) + 1
    else:
        run_id = 1
    run_dir = os.path.join(root, str(run_id))
    os.makedirs(run_dir, exist_ok=False)
    return run_dir

def run_root_for(protocol, agent):
    return os.path.join("runs", protocol, agent)

def train_once(args):
    """
    Train and return results (round_success, recent_success, saved_path, games_played)
    """
    gl = GameLearning(args)
    gl.run(args.episodes)
    round_success = (gl.cumulative_success_rate / gl.games_played) if gl.games_played else float("nan")
    recent_success = gl.recent_success_rate
    return round_success, recent_success, args.path, gl.games_played

def eval_once(args, saved_path):
    """
    Evaluate once from saved path and returns episode success rate
    """
    eval_args = deepcopy(args)
    eval_args.evaluate = True
    eval_args.load = True
    eval_args.path = saved_path
    # Force greedy eval (agent.eps=0 is already handled in your GameLearning when evaluate=True)
    gl_eval = GameLearning(eval_args)
    gl_eval.run(eval_args.episodes)
    return gl_eval.total_successes / eval_args.episodes

class GameLearning(object):
    """
    A class that holds the state of the learning process. Learning
    agents are created/loaded here, and a count is kept of the
    games that have been played.
    """
    def __init__(self, args):
        self.path = args.path
        self.rounds = args.rounds
        self.eps_min = args.eps_min
        self.delta_t_max = args.delta_t_max
        self.secret_key = args.secret_key
        self.agent = None
        self.training = not args.evaluate
        self.cumulative_success_rate = 0.0
        self.recent_cumulative_success_rate = 0.0
        self.recent_success_rate = 0.0
        self.agent_type = args.agent
        self.protocol = args.protocol
        self.gamma = getattr(args, "gamma", None)
        if args.evaluate:
            args.eps = 0.0  # No exploration during evaluation
            self.eps_min = 0.0

        if args.load:
            # load an existing agent and continue training
            if not os.path.isfile(args.path):
                raise ValueError("Cannot load agent: file does not exist.")
            with open(args.path, 'rb') as f:
                self.agent = pickle.load(f)
        else:
            # check if agent state file already exists, and ask
            # user whether to overwrite if so
            if os.path.isfile(args.path):
                print('An agent is already saved at {}.'.format(args.path))
                while True:
                    response = input("Are you sure you want to overwrite? [y/n]: ")
                    if response.lower() in ['y', 'yes']:
                        break
                    elif response.lower() in ['n', 'no']:
                        print("OK. Quitting.")
                        sys.exit(0)
                    else:
                        print("Invalid input. Please choose 'y' or 'n'.")
            # Create agent with the specified parameters
            if args.agent == "q":
                if args.gamma is None:
                    raise ValueError("Gamma must be specified when using SARSALearner.")
                self.agent = QLearner(
                    alpha=args.alpha,
                    gamma=args.gamma,
                    eps=args.eps,
                    eps_decay=args.eps_decay,
                    n_rounds=self.rounds
                )
            elif args.agent == "s":
                if args.gamma is None:
                    raise ValueError("Gamma must be specified when using SARSALearner.")
                self.agent = SARSALearner(
                    alpha=args.alpha,
                    gamma=args.gamma,
                    eps=args.eps,
                    eps_decay=args.eps_decay,
                    n_rounds=self.rounds
                )
            elif args.agent == "b":
                self.agent = BanditLearner(
                    alpha=args.alpha,
                    eps=args.eps,
                    eps_decay=args.eps_decay,
                    n_rounds=self.rounds
                )
            else:
                raise ValueError("Unknown agent type: {}".format(args.agent))
            print('New agent created')
            if args.evaluate:
                # No exploration during evaluation
                self.agent.eps = 0.0
        self.games_played = 0

    def run(self, episodes):
        self.total_successes = 0
        """ Loop through game iterations """
        for _ in range(episodes):
            if self.protocol == "hancke":
                protocol = HanckeKuhn(
                    n_rounds=self.rounds,
                    secret_key=self.secret_key,
                    delta_t_max=self.delta_t_max
                )
            elif self.protocol == "poulidor":
                protocol = Poulidor(
                    n_rounds=self.rounds,
                    secret_key=self.secret_key,
                    delta_t_max=self.delta_t_max
                )
            else:
                raise ValueError("Unknown protocol: {}".format(self.protocol))
            game = PreAskGame(
                agent=self.agent,
                protocol=protocol,
                training=self.training,
            )
            success_rate = game.run_episode()
            if self.training:
                self.agent.decay_epsilon(self.eps_min)

            self.games_played += 1
            if self.training:
                self.cumulative_success_rate += success_rate
                self.recent_cumulative_success_rate += success_rate
                # Print progress every 1000 games
                if self.games_played % 1000 == 0:
                    avg_success_rate = self.cumulative_success_rate / self.games_played
                    self.recent_success_rate = self.recent_cumulative_success_rate / 1000
                    print(f"Games played: {self.games_played}, "
                          f"Average success rate: {avg_success_rate:.4f}", 
                          f"Recent success rate: {self.recent_success_rate:.4f}")
                    self.recent_cumulative_success_rate = 0.0
            if not self.training:
                if success_rate == 1.0:
                    self.total_successes += 1

        # Save agent after training
        if self.training:
            with open(self.path, 'wb') as f:
                pickle.dump(self.agent, f)
            print(f"Agent saved to {self.path}")

        if self.training:
            success_rate = self.cumulative_success_rate / self.games_played
            print(f"Training complete. "
                  f"Final average success rate (round by round): {success_rate:.4f}."
                  f"Latest 1000 rounds success rate: {self.recent_success_rate:.4f}")
        
        if not self.training:
            print(f"Evaluation complete. "
                  f"Success rate (episode): {self.total_successes / episodes:.4f}")
            print(f"Total successes in evaluation: {self.total_successes} out of {episodes}")


if __name__ == "__main__":
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Train or evaluate a DB protocol agent.")
    parser.add_argument("--rounds", type=int, default=8, help="Number of fast phase rounds")
    parser.add_argument("--episodes", type=int, default=10000, help="Number of episodes")
    parser.add_argument("--alpha", type=float, default=0.1, help="Learning rate")
    parser.add_argument("--eps", type=float, default=0.2, help="Initial exploration rate")
    parser.add_argument("--eps_decay", type=float, default=0.001, help="Exploration decay rate")
    parser.add_argument("--eps_min", type=float, default=0.0, help="Minimum exploration rate")
    parser.add_argument("--delta_t_max", type=float, default=0.001, help="Max allowed response time")
    parser.add_argument("--gamma", type=float, default=None,
                        help="Discount factor (only used when --agent q/s)")
    parser.add_argument("--agent", type=str, choices=["q", "s", "b"], default="b",
                        help="Agent type: 'q' = QLearner, 's' = SARSALearner, 'b' = BanditLearner")
    parser.add_argument("--protocol", type=str, choices=["poulidor", "hancke"], default="poulidor",
                        help="Protocol to use: 'poulidor' or 'hancke'")
    parser.add_argument("--secret_key", type=int, default=18, help="Shared secret key")
    parser.add_argument("--evaluate", action="store_true", help="Run in evaluation mode (no learning)")
    parser.add_argument("--load", action="store_true", help="Load existing agent")
    parser.add_argument("--path", type=str, default="agent.pkl", help="Path to save/load the agent")

    # Grid search / Parameter Sweep
    parser.add_argument("--sweep", action="store_true", help="Run a sweep over parameter lists")
    parser.add_argument("--alpha_list", type=str, default=None, help="Comma-separated list of alpha values")
    parser.add_argument("--eps_list", type=str, default=None, help="Comma-separated list of eps values")
    parser.add_argument("--eps_decay_list", type=str, default=None, help="Comma-separated list of eps_decay values")
    parser.add_argument("--gamma_list", type=str, default=None, help="Comma-separated list of gamma values (only if --agent q/s)")
    parser.add_argument("--repeats", type=int, default=3, help="Number of agents with the same parameters to train")

    args = parser.parse_args()

    # initialize game instance
    if not args.sweep:
        if (args.agent == "q" or args.agent == "s") and args.gamma is None:
            args.gamma = 0.9  # default gamma for QLearner/SARSALearner
        save_dir = os.path.dirname(args.path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
        gl = GameLearning(args)
        gl.run(args.episodes)
        sys.exit(0)

    # If sweep is enabled, prepare for grid search
    root = run_root_for(args.protocol, args.agent)
    base_dir = next_run_dir(root)
    csv_path = os.path.join(base_dir, "leaderboard.csv")

    alphas = parse_float_list(args.alpha_list, args.alpha)
    epsilons = parse_float_list(args.eps_list, args.eps)
    decays = parse_float_list(args.eps_decay_list, args.eps_decay)
    if args.agent in ["q", "s"]:
        gammas = parse_float_list(args.gamma_list, args.gamma if args.gamma is not None else 0.9)
    else:
        gammas = [None]

    rows = []
    print(f"[SWEEP] {len(alphas)}, {len(epsilons)}, {len(decays)} configs; {args.repeats} repeats each")

    for a in alphas:
        for e in epsilons:
            for d in decays:
                for g in gammas:
                    round_scores = []
                    recent_scores = []
                    episode_scores = []
                    for r in range(args.repeats):
                        # Generate a unique path for each run
                        if args.agent == "b":
                            stem = f"agent_b_n{args.rounds}_a{a}_e{e}_d{d}_rep{r}.pkl".replace(".", "_")
                        elif args.agent == "q":
                            stem = f"agent_q_n{args.rounds}_a{a}_e{e}_d{d}_g{g}_rep{r}.pkl".replace(".", "_")
                        elif args.agent == "s":
                            stem = f"agent_s_n{args.rounds}_a{a}_e{e}_d{d}_g{g}_rep{r}.pkl".replace(".", "_")
                        save_path = os.path.join(base_dir, stem)

                        run_args = deepcopy(args)
                        run_args.evaluate = False
                        run_args.load = False
                        run_args.alpha = a
                        run_args.eps = e
                        run_args.eps_decay = d
                        run_args.path = save_path
                        run_args.agent = args.agent
                        if args.agent == 'q' or args.agent == 's':
                            run_args.gamma = g

                        round_success, recent_success, saved_path, _games = train_once(run_args)
                        round_scores.append(round_success)
                        recent_scores.append(recent_success)

                        episode_success = eval_once(run_args, saved_path)
                        episode_scores.append(episode_success)

                    # Aggregate results for this configuration
                    r_mean = sum(round_scores) / len(round_scores)
                    rc_mean = sum(recent_scores) / len(recent_scores)
                    e_mean = sum(episode_scores) / len(episode_scores)
                    
                    if args.agent == 'q':
                        print(f"agent=q alpha={a:.3f} eps={e:.3f} decay={d:.4f} gamma={g:.3f} "
                              f"| round_mean={r_mean:.4f} recent_mean={rc_mean:.4f} episode_mean={e_mean:.4f}")
                        rows.append({
                            "agent": "q", "rounds": args.rounds, "alpha": a, "eps": e, "eps_decay": d, "gamma": g,
                            "repeats": args.repeats,
                            "round_mean": r_mean,
                            "recent_mean": rc_mean,
                            "episode_mean": e_mean,
                        })
                    elif args.agent == 's':
                        print(f"agent=s alpha={a:.3f} eps={e:.3f} decay={d:.4f} gamma={g:.3f} "
                              f"| round_mean={r_mean:.4f} recent_mean={rc_mean:.4f} episode_mean={e_mean:.4f}")
                        rows.append({
                            "agent": "s", "rounds": args.rounds, "alpha": a, "eps": e, "eps_decay": d, "gamma": g,
                            "repeats": args.repeats,
                            "round_mean": r_mean,
                            "recent_mean": rc_mean,
                            "episode_mean": e_mean,
                        })
                    elif args.agent == 'b':
                        print(f"agent=b alpha={a:.3f} eps={e:.3f} decay={d:.4f} "
                              f"| round_mean={r_mean:.4f} recent_mean={rc_mean:.4f} episode_mean={e_mean:.4f}")
                        rows.append({
                            "agent": "b", "rounds": args.rounds, "alpha": a, "eps": e, "eps_decay": d,
                            "repeats": args.repeats,
                            "round_mean": r_mean,
                            "recent_mean": rc_mean,
                            "episode_mean": e_mean,
                        })

    # Sort leaderboard by episode_mean descending, then round_mean
    rows.sort(key=lambda r: (r["episode_mean"], r["recent_mean"]), reverse=True)

    print("\n[LEADERBOARD] Top configs by episode_mean:")
    for i, r in enumerate(rows[:10], 1):
        print(f"{i:2d}. alpha={r['alpha']:.3f} eps={r['eps']:.3f} decay={r['eps_decay']:.4f} "
              f"| episode={r['episode_mean']:.4f} recent_round={r['recent_mean']:.4f}")

    with open(csv_path, "w") as f:
        f.write("agent,rounds,alpha,eps,eps_decay,gamma,repeats,round_mean,recent_mean,episode_mean\n")
        for r in rows:
            f.write(
                f"{r['agent']},{r['rounds']},{r['alpha']},{r['eps']},{r['eps_decay']},"
                f"{r.get('gamma','')},{r['repeats']},"
                f"{r['round_mean']:.6f},{r['recent_mean']:.6f},{r['episode_mean']:.6f}\n"
            )
    print(f"\nLeaderboard saved in: {csv_path}")
