# QWOP AI — Learning to Run with Reinforcement Learning

![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-RL-orange)
![Algorithm](https://img.shields.io/badge/Algorithm-QR--DQN-blue)
![Distance](https://img.shields.io/badge/Distance-100m-brightgreen)
![Best Time](https://img.shields.io/badge/Best_Time-6.160s-brightgreen)

A reinforcement learning project exploring how autonomous agents
can learn coordinated locomotion in the physics-based game QWOP.

Starting with randomly initialized policies, the project explores
multiple reinforcement learning algorithms, reward engineering,
curriculum learning, hyperparameter optimization, and robustness
evaluation to develop an agent capable of completing the
100-meter race without human intervention.

## Results

| Metric | Result |
|---|---:|
| First successful QR-DQN race | 10.340 s |
| Original QR-DQN personal best | 7.597 s |
| Recommended champion | 6.164 s |
| Fastest recorded completion | 6.160 s |
| Champion distance | 100.385 m |
| Champion decisions per race | 462 |
| Improvement since first successful race | 40.39% |
| Developer's reported benchmark | 5.300 s |

All completion times refer to QWOP's in-game clock.

The included champion model completes the race in approximately
6.164 seconds. A later sprint experiment recorded 6.160 seconds,
but both policies required 462 decisions, so the difference is
not considered a meaningful performance improvement.

## Performance Progression

![Performance progression](plots/performance_progression.png)

## The Challenge

QWOP is a physics-based game in which the player controls
an athlete using four keyboard inputs: Q, W, O, and P.

Unlike conventional game environments, successful movement
requires coordinated control of multiple body parts, balance,
momentum, and precise timing.

The objective is not merely to move forward, but to learn
a stable running technique capable of completing the race
as quickly as possible.

## Environment

The project uses QWOP Gym, a Gymnasium-compatible
reinforcement learning environment.

| Component | Configuration |
|---|---|
| Environment | QWOP-v1 |
| Observation space | 60 continuous values |
| Action space | 9 discrete actions |
| Frames per decision | 4 |
| Maximum episode length | 1,000 decisions |
| Training device | CPU |
| Development machine | Apple MacBook Air M2 |

The observation vector describes the positions, angles,
and velocities of the athlete's body parts.

The agent selects keyboard actions based on these observations
rather than processing screenshots or following a manually
programmed running sequence.

## Methodology

### 1. Random Baseline

A random-action agent was implemented to establish an initial
performance baseline and validate the environment.

### 2. Proximal Policy Optimization (PPO)

Several PPO experiments investigated:

- Full and reduced action spaces.
- Reward shaping.
- Posture and gait constraints.
- Curriculum learning.
- Foot contact and body position analysis.

Although some PPO agents learned to move significant distances,
they frequently exploited the reward function by sliding,
dragging themselves, or using inefficient movement strategies.

These experiments demonstrated that maximizing reward does
not necessarily produce the intended physical behavior.

### 3. Quantile Regression Deep Q-Network (QR-DQN)

QR-DQN was introduced to estimate distributions of future
returns for each available action.

Using experience replay and the original QWOP reward function,
the agent learned recognizable running behavior and
successfully completed the 100-meter race.

### 4. Fine-Tuning

Successful checkpoints were selected for continued training.

Fine-tuning focused on:

- Reducing the learning rate.
- Adjusting epsilon-greedy exploration.
- Restoring previously collected experiences.
- Increasing checkpoint frequency.
- Selecting models based on successful race completion time.

| Experiment | Best successful time |
|---|---:|
| Original QR-DQN | 7.597 s |
| Fine-tuning 1 | 6.730 s |
| Fine-tuning 2 | 6.817 s |
| Fine-tuning 3 | 6.464 s |
| Fine-tuning 4 | 6.384 s |
| Fine-tuning 5 | 6.164 s |
| Fine-tuning 6 | 6.207 s |
| Sprint experiment | 6.160 s |

Additional training did not always improve performance.
Some checkpoints regressed despite starting from successful
policies, highlighting the importance of model selection.

## QR-DQN Configuration

| Hyperparameter | Initial | Champion fine-tuning |
|---|---:|---:|
| Learning rate | 0.001 | 0.0001 |
| Discount factor | 0.997 | 0.997 |
| Replay buffer size | 100,000 | 100,000 |
| Batch size | 64 | 64 |
| Exploration rate | 20% to 0% | 1% |
| Training frequency | 4 | 4 |
| Gradient steps | 1 | 1 |
| Target network update interval | 512 | 512 |
| Success reward | 50 | 50 |
| Failure cost | 10 | 10 |
| Time cost multiplier | 10 | 10 |

The initial QR-DQN training run used five million environment
steps. Subsequent experiments resumed selected checkpoints
rather than always continuing from the latest model.

## Training Analysis

### Success Rate

![Training success](plots/training_success.png)

### Mean Episode Reward

![Training reward](plots/training_reward.png)

Both training curves use a rolling window of 100 completed
episodes from the original QR-DQN training run.

## Running Speed Analysis

![Running speed](plots/running_speed.png)

Race trajectories were divided into ten-meter sections to
investigate acceleration, sustained velocity, and finishing
performance.

The recommended champion demonstrated more consistent
mid-race speeds than several alternative policies, even
when those policies achieved higher individual section speeds.

A sprint experiment increased the environment's time penalty
and rebuilt the replay buffer using the modified reward.

Although this produced faster individual sections, it did
not meaningfully improve overall completion time.

## Robustness Evaluation

To investigate whether the agents could recover from unexpected
movements, individual actions were replaced during evaluation.

### Random Action Disturbances

A previous 6.730-second policy was evaluated across 30 trials,
with one randomly selected alternative action introduced at
different positions throughout the race.

| Metric | Result |
|---|---:|
| Successful trials | 25/30 |
| Recovery rate | 83.33% |
| Average distance | 96.546 m |
| Average successful time | 6.745 s |

### Local Action Search

The recommended 6.164-second champion was evaluated using
96 single-action modifications at 12 decision positions.

| Metric | Result |
|---|---:|
| Total trials | 96 |
| Successful trials | 81 |
| Recovery rate | 84.38% |
| Faster trajectories discovered | 0 |

These results provide evidence that the policies can recover
from certain disturbances. They do not establish robustness
to arbitrary perturbations or unseen environments.

## Installation

### Prerequisites

- Python 3.11 recommended.
- Google Chrome or a compatible Chromium-based browser.
- ChromeDriver compatible with the installed browser.
- Git.

The project was developed on macOS with Apple Silicon.
Browser discovery supports common installation paths on
macOS, Windows, and Linux, but cross-platform execution
has not been independently verified.

### Set Up the Python Environment

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
```

On Windows PowerShell, activate the environment using:

```powershell
.venv\Scripts\Activate.ps1
```

### Install the Game

QWOP's original JavaScript source is not included in this
repository.

Follow the QWOP Gym installation procedure to fetch and
patch the game locally:

```bash
curl -sL https://www.foddy.net/QWOP.min.js | qwop-gym patch
```

See the upstream QWOP Gym repository for additional setup
instructions.

### Browser Configuration

The main agent attempts to locate Chrome and ChromeDriver
automatically.

Custom paths can be provided using environment variables:

```bash
export QWOP_BROWSER="/path/to/chrome"
export QWOP_DRIVER="/path/to/chromedriver"
```

## Quick Start

The repository includes a trained QR-DQN champion.
No additional training is required to evaluate it.

### Evaluate the Champion

```bash
python3 agents/qrdqn_agent.py
```

Representative output:

```text
Episode 1/1 | Steps: 462 | Distance: 100.385 m |
Game time: 6.164 s | Reward: 109.832 | Success: True
```

### Watch the Agent Run

```bash
python3 agents/qrdqn_agent.py --mode watch
```

### Train a New Agent

```bash
python3 agents/qrdqn_agent.py --mode train
```

Training from scratch requires substantial computational time
and is not necessary to run the included model.

### Regenerate Performance Graphs

```bash
python3 -m pip install -r requirements-plots.txt
python3 agents/generate_plots.py
```

## Repository Structure

```text
qwop-ai/
├── agents/                 # Training and evaluation scripts
│   ├── qrdqn_agent.py      # Main QR-DQN implementation
│   ├── ppo_agent*.py       # PPO research experiments
│   ├── finetune_qrdqn*.py  # Fine-tuning experiments
│   ├── train_sprint.py     # Modified reward experiment
│   ├── analyze_speed.py    # Race trajectory analysis
│   ├── test_robustness.py  # Disturbance evaluation
│   ├── search_actions.py   # Local action search
│   └── generate_plots.py   # Performance visualization
├── models/
│   └── champion.zip        # Pretrained QR-DQN model
├── results/                # Experimental data and trajectories
├── plots/                  # Performance visualizations
├── requirements.txt
├── requirements-plots.txt
└── README.md
```

Historical experiments are retained for research transparency.
Some require unpublished checkpoints, replay buffers, or
machine-specific configuration.

Large intermediate model files and replay buffers are excluded
from version control.

## Key Findings

- Reward maximization does not guarantee desirable behavior.
- QR-DQN produced more effective running policies in these
  experiments than the tested PPO configurations.
- Lower learning rates and reduced exploration coincided with
  improvements during fine-tuning.
- Additional training can degrade previously successful policies.
- High peak velocity does not necessarily produce a faster race.
- Deterministic evaluation alone is insufficient to establish
  policy robustness.
- Successful intermediate checkpoints can outperform final models.

## Limitations and Future Work

- Further optimization toward the reported 5.3-second benchmark.
- Evaluation under more diverse initial states and disturbances.
- Controlled hyperparameter comparisons across multiple seeds.
- Investigation of alternative locomotion strategies.
- Improved cross-platform installation support.

The project does not claim a world record or a statistically
established optimal running policy.

## Technologies

- Python
- PyTorch
- Gymnasium
- Stable-Baselines3
- SB3-Contrib
- NumPy
- Selenium
- TensorBoard
- Matplotlib

## References and Acknowledgments

- [QWOP Gym](https://github.com/smanolloff/qwop-gym)
  by Simeon Manolov.
- [QWOP Gym project and reported benchmark](https://smanolloff.github.io/projects/qwop-gym/).
- [QWOP](https://www.foddy.net/Athletics.html)
  by Bennet Foddy.
- [Distributional Reinforcement Learning with Quantile Regression](https://arxiv.org/abs/1710.10044).
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347).
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3).
- [SB3-Contrib](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib).

## Author

Jeronimo Augurusa Franco

Computer Science and Cybersecurity graduate and
M.S. student in Artificial Intelligence.
