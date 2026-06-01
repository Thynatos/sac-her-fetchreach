# SAC + HER for FetchReach-v4

A clean PyTorch implementation of **Soft Actor-Critic (SAC)** combined with **Hindsight Experience Replay (HER)** for sparse-reward robotic manipulation — trained on the `FetchReach-v4` environment from `gymnasium-robotics`.

## What This Is

`FetchReach-v4` is a goal-conditioned environment where a robotic arm must reach a target position. The reward is sparse (`-1` until success, `0` on success), making it extremely hard to learn without HER.

This repo implements and trains a full SAC+HER agent from scratch, including:

- **Stochastic Gaussian policy** with reparameterization trick and tanh squashing
- **Twin Q-networks** (SAC's clipped double-Q trick)
- **Hindsight Experience Replay** — relabels failed episodes with the achieved goal, turning failures into useful learning signal
- **Ablation studies** comparing learning rate, temperature (α), and baseline hyperparameters

## Results

| Variant | Episodes to Solve | Final Success Rate |
|---|---|---|
| Baseline | ~4000 | ~95% |
| High α (temperature) | ~6000 | ~88% |
| Low learning rate | ~8000 | ~91% |

Training curves and ablation comparisons are in [`results/`](results/).

Pre-trained weights at 10,000 episodes: [`episode_10000_weights.pth`](episode_10000_weights.pth)

## Quick Start

```bash
pip install -r requirements.txt

# Install MuJoCo physics engine (required for FetchReach-v4)
pip install gymnasium==1.3.0 gymnasium-robotics==1.4.2

# Open and run the notebook
jupyter notebook sac_her_fetchreach.ipynb
```

## Files

| File | Description |
|---|---|
| `sac_her_fetchreach.ipynb` | Full implementation + training loop |
| `sac_her_fetchreach_starter.ipynb` | Starter template (for learning) |
| `episode_10000_weights.pth` | Pre-trained policy weights |
| `models/` | Checkpoints every 1000 episodes (baseline + ablations) |
| `results/` | Learning curves (JSON) + ablation comparison plots |
| `REPORT.md` | Detailed methodology and analysis |

## Algorithm Overview

### Soft Actor-Critic (SAC)

SAC is an off-policy maximum-entropy RL algorithm for continuous control. It learns:
- A **stochastic Gaussian policy** π(a|s) that maximizes both reward and entropy
- Two **Q-functions** Q₁, Q₂ to reduce overestimation bias
- A **temperature parameter α** balancing exploration vs. exploitation

### Hindsight Experience Replay (HER)

After a failed episode (arm didn't reach goal), HER relabels the trajectory using the *achieved* position as the goal. This turns failures into positive learning signal, critical for sparse-reward manipulation tasks.

### Key Implementation Details

- Reparameterization trick for differentiable sampling
- Tanh squashing with Jacobian correction for log-probabilities
- HER "future" relabeling strategy (k=4 hindsight goals per transition)

## Requirements

```
gymnasium==1.3.0
gymnasium-robotics==1.4.2
torch>=2.0
numpy
matplotlib
```

## License

MIT
