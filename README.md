# Setup
conda create -n tfg-env python=3.9.23
conda activate tfg-env

# Example commands (Single configuration)
python play.py --rounds 8 --episodes 50000 --alpha 0.2 --eps 0.1 --eps_decay 0.001 --gamma 0.9 --agent q --protocol hancke --path runs/test_agent.pkl
python play.py --rounds 8 --episodes 50000 --alpha 0.2 --eps 0.1 --eps_decay 0.001 --gamma 0.9 --agent q --protocol hancke --path runs/test_agent.pkl
 --load --evaluate

python play.py --rounds 8 --episodes 50000 --alpha 0.2 --eps 0.1 --eps_decay 0.001 --gamma 0.9 --agent s --path runs/test_agent.pkl
python play.py --rounds 8 --episodes 50000 --alpha 0.2 --eps 0.1 --eps_decay 0.001 --gamma 0.9 --agent s --path runs/test_agent.pkl --load --evaluate


# Example commands (Sweep mode)
python play.py --sweep --alpha_list 0.05,0.075,0.1,0.15 --rounds 8 --episodes 25000 --eps_list 0.2,0.35,0.5 --eps_decay_list 0.001,0.0025,0.005 --repeats 5 --gamma_list 0.8,0.9 --agent q --protocol hancke

python play.py --sweep --alpha_list 0.05,0.075,0.1,0.15 --rounds 8 --episodes 25000 --eps_list 0.2,0.35,0.5 --eps_decay_list 0.001,0.0025,0.005 --repeats 5 --gamma_list 0.8,0.9 --agent s --protocol hancke

python play.py --sweep --alpha_list 0.05,0.075,0.1,0.15 --rounds 8 --episodes 25000 --eps_list 0.2,0.35,0.5 --eps_decay_list 0.001,0.0025,0.005 --repeats 5 --agent b --protocol hancke

python play.py --sweep --alpha_list 0.05,0.075,0.1,0.15 --rounds 8 --episodes 25000 --eps_list 0.2,0.35,0.5 --eps_decay_list 0.001,0.0025,0.005 --repeats 5 --gamma_list 0.8,0.9 --agent q --protocol poulidor

python play.py --sweep --alpha_list 0.05,0.075,0.1,0.15 --rounds 8 --episodes 25000 --eps_list 0.2,0.35,0.5 --eps_decay_list 0.001,0.0025,0.005 --repeats 5 --gamma_list 0.8,0.9 --agent s --protocol poulidor

python play.py --sweep --alpha_list 0.05,0.075,0.1,0.15 --rounds 8 --episodes 25000 --eps_list 0.2,0.35,0.5 --eps_decay_list 0.001,0.0025,0.005 --repeats 5 --agent b --protocol poulidor


python play.py --sweep --alpha_list 0.05,0.075,0.1,0.15 --rounds 16 --episodes 25000 --eps_list 0.2,0.35,0.5 --eps_decay_list 0.001,0.0025,0.005 --repeats 5 --gamma_list 0.8,0.9 --agent q --protocol hancke

python play.py --sweep --alpha_list 0.05,0.075,0.1,0.15 --rounds 16 --episodes 25000 --eps_list 0.2,0.35,0.5 --eps_decay_list 0.001,0.0025,0.005 --repeats 5 --gamma_list 0.8,0.9 --agent s --protocol hancke

python play.py --sweep --alpha_list 0.05,0.075,0.1,0.15 --rounds 16 --episodes 25000 --eps_list 0.2,0.35,0.5 --eps_decay_list 0.001,0.0025,0.005 --repeats 5 --agent b --protocol hancke

python play.py --sweep --alpha_list 0.05,0.075,0.1,0.15 --rounds 16 --episodes 25000 --eps_list 0.4,0.5,0.6 --eps_decay_list 0.001,0.0025,0.005 --repeats 5 --gamma_list 0.8,0.9 --agent q --protocol poulidor

python play.py --sweep --alpha_list 0.05,0.075,0.1,0.15 --rounds 16 --episodes 25000 --eps_list 0.4,0.5,0.6 --eps_decay_list 0.001,0.0025,0.005 --repeats 5 --gamma_list 0.8,0.9 --agent s --protocol poulidor

python play.py --sweep --alpha_list 0.05,0.075,0.1,0.15 --rounds 16 --episodes 25000 --eps_list 0.4,0.5,0.6 --eps_decay_list 0.001,0.0025,0.005 --repeats 5 --agent b --protocol poulidor
