# CS461 Programming Assignment 3: SAC with HER for FetchReach

**Student Name:** Bahadır Maral  
**Student ID:** 22202205  
**Course:** CS461 (Introduction to Artificial Intelligence)  
**Date:** May 20, 2026  

---

## 1. SAC Actor Implementation

In this assignment, the actor was implemented as a stochastic Gaussian policy network (`GaussianPolicy` class) in PyTorch. The policy network maps the environment's observation state vector to the parameters of a continuous Gaussian distribution over actions.

### 1.1 Mean and Log Standard Deviation (`mean` and `log_std`)
The network consists of three linear layers (`fc1`, `fc2`, `fc3`) with $256$ units each and ReLU activations. The output of the third layer is split into two separate linear heads:
- `self.mean(x)`: Outputs the mean vector $\mu(s)$ of the actions.
- `self.log_std(x)`: Outputs the log standard deviation vector $\log \sigma(s)$ of the actions.

To ensure numerical stability during training and avoid extreme policy distributions, the log standard deviation is clamped to the interval $[-20, 2]$. This prevents standard deviations from becoming too small (which causes infinite gradients and numerical underflow) or too large (which leads to numerical overflow during exponentiation).
$$\sigma(s) = \exp\left(\text{clamp}(\log \sigma(s), -20, 2)\right)$$

### 1.2 Reparameterization Trick
To allow backpropagation to flow through stochastic action samples, we use the **reparameterization trick**. Instead of sampling directly from $\mathcal{N}(\mu, \sigma^2)$, which is a non-differentiable operation, we sample a random noise vector $\epsilon \sim \mathcal{N}(0, I)$ and compute the pre-squash action sample $z$ as:
$$z = \mu(s) + \sigma(s) \odot \epsilon$$
In PyTorch, this is achieved by creating a `torch.distributions.Normal` distribution object and calling `.rsample()`. Since $\epsilon$ is independent of the network parameters, gradients can flow from the sampled action back to $\mu$ and $\sigma$ to update the actor network.

### 1.3 Action Squashing and Scaling
Since the environment requires bounded actions inside a specific range (defined by `action_bound`), the raw Gaussian sample $z$ is squashed using the hyperbolic tangent function:
$$a_{\text{squashed}} = \tanh(z)$$
This squashes the action space to the range $[-1, 1]$. We then scale this squashed value to match the environment's boundaries by multiplying it by the action bound:
$$a = a_{\text{squashed}} \cdot \text{action\_bound}$$

### 1.4 Corrected Log Probability
When a probability distribution undergoes a non-linear mapping (such as $\tanh$ squashing), we must apply a Jacobian change-of-variables correction to calculate the correct probability density of the final bounded action. The corrected log probability $\log \pi(a \mid s)$ is given by:
$$\log \pi(a \mid s) = \sum_i \left[ \log \mathcal{N}(z_i; \mu_i, \sigma_i) - \log \left( \text{action\_bound}_i (1 - \tanh(z_i)^2) + 10^{-6} \right) \right]$$
Here, the term $1 - \tanh(z_i)^2$ is the derivative of the $\tanh$ squashing function, and $10^{-6}$ is a small epsilon added to prevent taking the log of zero. The log probability is summed over the action dimensions using `.sum(dim=-1, keepdim=True)` to yield a scalar per transition in the batch.

---

## 2. Algorithms Used in the Notebook

The following core components were provided in the training pipeline:

### 2.1 Twin Q-Networks
To mitigate the overestimation bias common in Q-learning algorithms, SAC learns two independent critic networks, $Q_{\theta_1}(s, a)$ and $Q_{\theta_2}(s, a)$. The minimum of the two predicted Q-values is used during the actor and critic updates:
$$Q_{\text{min}}(s, a) = \min \left( Q_{\theta_1}(s, a), Q_{\theta_2}(s, a) \right)$$

### 2.2 Target Q-Networks and Soft Target Updates
Target networks $\bar{Q}_{\bar{\theta}_1}$ and $\bar{Q}_{\bar{\theta}_2}$ are used to compute stable target values for the critic update. Instead of copy-pasting the critic weights periodically (hard updates), the target weights are slowly updated at each step using a tracking coefficient $\tau$:
$$\bar{\theta}_i \leftarrow \tau \theta_i + (1 - \tau) \bar{\theta}_i$$
This soft update mechanism significantly stabilizes training by preventing sudden shifts in bootstrap targets.

### 2.3 SAC Critic Update
The critics are updated by minimizing the Mean Squared Bellman Error against target values:
$$y = r + \gamma (1-d) \left( \min_{i} Q_{\bar{\theta}_i}(s', a') - \alpha \log \pi_\phi(a' \mid s') \right)$$
where $a' \sim \pi_\phi(\cdot \mid s')$, and $\alpha$ is the entropy coefficient.

### 2.4 SAC Actor Update
The actor updates its parameters $\phi$ by maximizing the expected return plus policy entropy. This is formulated as minimizing the following objective:
$$J_\pi(\phi) = \mathbb{E}_{s \sim D, a \sim \pi_\phi} \left[ \alpha \log \pi_\phi(a \mid s) - \min_{i} Q_{\theta_i}(s, a) \right]$$

### 2.5 Hindsight Experience Replay (HER)
In sparse-reward environments like `FetchReach-v4`, the agent only receives a reward of $0.0$ when the end effector is within a threshold distance of the target, and $-1.0$ otherwise. Under random exploration, the agent rarely hits the target, meaning the replay buffer is dominated by failed experiences. HER resolves this by relabeling failed episodes. Specifically, it saves transition trajectories with the final achieved position of the end effector as if that had been the desired target from the start, yielding positive reward transitions that allow the critics to learn the hand's kinematics.

---

## 3. Baseline Training Results

The agent was trained using the default baseline configuration for $10,000$ episodes.

### 3.1 Training Configuration
- `MAX_EPISODES`: $10,000$
- `MAX_STEPS`: $100$
- `BATCH_SIZE`: $128$
- `ALPHA` (Entropy Coeff): $0.5$
- `GAMMA` (Discount Factor): $0.99$
- `TAU` (Soft Update Rate): $0.005$
- `HIDDEN_SIZE`: $256$
- `LR` (Learning Rate): $3 \times 10^{-4}$
- `REPLAY_SIZE`: $1,000,000$

### 3.2 Performance
The baseline agent quickly learns the kinematics. Around episode $4,000$, the deterministic evaluation reward rises from $-50.0$ to around $-40.0$. By episode $7,000$, it converges near $-2.3$, representing a $100\%$ success rate (reaching the target in just $2$ to $3$ steps).

---

## 4. Hyperparameter Experiments

We executed three ablation experiments by changing one hyperparameter at a time.

| Run Name | Parameter | Tested Value | Baseline Value | Observed Effect |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline** | - | - | - | Converges by Ep 7,000 to $\sim -2.39$ (100% Success) |
| **Low LR** | `LR` | $3 \times 10^{-5}$ | $3 \times 10^{-4}$ | Fails to learn. Remains at $-50.0$ (0% Success) |
| **High Alpha** | `ALPHA` | $1.5$ | $0.5$ | Learns, but is highly unstable. Converges poorly around $-15.0$ |
| **High Tau** | `TAU` | $0.05$ | $0.005$ | Learns faster initially, but suffers from late-stage instability |

### 4.1 Ablation 1: Low Learning Rate (`LR = 3e-5`)
- **Expectation**: A 10x lower learning rate would slow down weight updates, resulting in slower training.
- **Observed Result**: The agent failed to learn entirely, remaining at a flat reward of $-50.0$. Under sparse rewards, slow updates prevent the reward signal from propagating from hindsight relabeled goals to the actor in time, halting progress.

### 4.2 Ablation 2: High Entropy Regularization (`ALPHA = 1.5`)
- **Expectation**: A higher alpha would prioritize exploration (entropy) over target matching, leading to highly variable actions.
- **Observed Result**: The agent made progress but converged to a poor, highly unstable evaluation reward around $-15.0$. The high entropy penalty dominated the Q-value signal, causing the arm to make random movements even when close to the target.

### 4.3 Ablation 3: Fast Target Updates (`TAU = 0.05`)
- **Expectation**: A 10x faster soft update rate would align target networks with current Q-networks faster, speeding up early training.
- **Observed Result**: The agent learned faster in the first $3,000$ episodes. However, it suffered from late-stage instability, with evaluation rewards oscillating between $-2.5$ and $-10.0$ as the rapidly shifting target values destabilized TD updates.

---

## 5. Evaluation Results

The final trained baseline model (saved at episode 10,000) was evaluated on `FetchReach-v4` over $100$ independent seeds.

- **Deterministic Evaluation (Mean Action)**:
  - Average Reward: **$-2.39$**
  - Success Rate: **$100\%$ ($1.00$)**
- **Stochastic Evaluation (Sampled Action)**:
  - Average Stochastic Success Rate: **$100\%$ ($1.00$)** (tested across 6 evaluation seeds: 3, 4, 5, 6, 7, 8).

---

## 6. Discussion

- **Success**: The SAC agent successfully mastered the goal-conditioned reach task, achieving $100\%$ success rates on all evaluation seeds.
- **Deterministic vs. Stochastic**: Both evaluations achieved a $100\%$ success rate, and the deterministic average reward was $-2.39$. This shows that the policy distribution variance ($\sigma$) successfully shrank as training progressed, meaning that even stochastic sampling produces actions very close to the optimal mean action.
- **HER Importance**: Without HER, a random policy in `FetchReach-v4` would almost never touch the target sphere, leading to a replay buffer consisting only of $-1.0$ rewards. The actor and critic would have no gradient guidance. HER creates artificial successes out of every trajectory by relabeling the target, allowing the critics to learn the basic spatial relationship between joint actions and hand coordinates immediately.
- **Key Hyperparameters**: The learning rate had the most critical impact—too low of a learning rate completely stalled sparse-reward learning. The entropy coefficient $\alpha$ was also vital; setting it too high drowned out the reward signal in favor of random movements.

---

## 7. Conclusion

Using Soft Actor-Critic (SAC) combined with Hindsight Experience Replay (HER) is a highly effective approach for learning sparse-reward, continuous robotic control tasks. We successfully implemented the Gaussian policy actor, trained it to $100\%$ success rate on `FetchReach-v4`, and systematically demonstrated that balanced learning rates ($\text{LR}=3 \times 10^{-4}$), appropriate entropy regularization ($\alpha=0.5$), and conservative target update rates ($\tau=0.005$) are essential for stable convergence.
