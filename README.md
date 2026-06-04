# Flappy Bird AI using Deep Reinforcement Learning (Double DQN)

A Deep Reinforcement Learning project that trains an AI agent to play Flappy Bird using a Double Deep Q-Network (Double DQN) implemented from scratch in PyTorch.

The agent learns entirely through interaction with the environment and reward feedback without any hardcoded gameplay rules.

---

## Project Overview

This project uses Reinforcement Learning (RL) to train an autonomous Flappy Bird agent in a Gymnasium-compatible environment.

The objective was not simply to train an agent, but to deeply understand and implement the core concepts behind Deep Reinforcement Learning from scratch.

The project includes:

- Deep Q-Network (DQN)
- Experience Replay Buffer
- Target Networks
- Double DQN
- Epsilon-Greedy Exploration
- Bellman Equation-Based Learning
- Model Checkpointing
- Training Analytics and Visualization

---

## Features

### Reinforcement Learning Components

- Deep Q-Network (DQN)
- Double DQN implementation
- Experience Replay Buffer
- Target Network synchronization
- Epsilon-Greedy exploration
- Bellman target computation
- Experience-based learning

### Engineering Features

- Modular project structure
- Configurable hyperparameters
- Model checkpoint saving and loading
- Separate training and evaluation modes
- Automatic metric tracking
- Reward, loss, and epsilon visualization
- Training experiment analysis

---

## Project Structure

```text
FLAPPY-BIRD-RL
│
├── agents/
│   └── dqn_agent.py
│
├── memory/
│   └── replay_buffer.py
│
├── models/
│   └── dqn_network.py
│
├── training/
│   └── trainer.py
│
├── evaluation/
│   └── play.py
│
├── tests/
│
├── checkpoints/
│
├── plots/
│
├── config.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Tech Stack

- Python
- PyTorch
- Gymnasium
- Flappy-Bird-Gymnasium
- NumPy
- Matplotlib

---

## Reinforcement Learning Pipeline

The agent learns using the following workflow:

1. Observe the current state
2. Select an action using an epsilon-greedy policy
3. Execute the action in the environment
4. Receive reward and next state
5. Store experience in replay memory
6. Sample mini-batches from replay buffer
7. Compute Double DQN targets
8. Update network weights through backpropagation
9. Periodically synchronize target network
10. Repeat over thousands of training episodes

---

## Key Concepts Implemented

### Experience Replay

Stores past experiences and samples random mini-batches during training.

Benefits:

- Breaks correlation between consecutive experiences
- Improves learning stability
- Increases sample efficiency

---

### Target Networks

Maintains a separate network for generating Bellman targets.

Benefits:

- Stabilizes training
- Prevents rapidly moving targets
- Reduces oscillations

---

### Double DQN

Uses separate networks for:

- Action Selection
- Action Evaluation

Benefits:

- Reduces Q-value overestimation
- Improves policy quality
- Produces more stable learning

---

### Epsilon-Greedy Exploration

Balances:

- Exploration (trying new actions)
- Exploitation (using learned behavior)

The exploration rate gradually decreases during training.

---

## Training Configuration

| Parameter | Value |
|------------|--------|
| Episodes | 20,000 |
| Batch Size | 64 |
| Gamma | 0.99 |
| Replay Buffer Size | 50,000 |
| Learning Rate | 0.001 |
| Epsilon Decay | 0.999 |
| Target Update Frequency | 10 Episodes |

---

## Training Results

### Reward Curve

![Reward Curve](plots/reward_curve.png)

### Loss Curve

![Loss Curve](plots/loss_curve.png)

### Epsilon Decay

![Epsilon Decay](plots/epsilon_curve.png)

---

## Observed Results

After training for 20,000 episodes:

- The agent consistently survives longer than random behavior.
- The agent reliably reaches and passes the first pipe.
- The agent occasionally navigates multiple consecutive pipes.
- Reward trends show progressive policy improvement.
- Loss stabilizes after initial learning phases.
- Evaluation demonstrates learned survival behavior rather than random action selection.

---

## How To Run

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Train Agent

```bash
python -m training.trainer
```

### Evaluate Agent

```bash
python -m evaluation.play
```

---

## Learning Outcomes

This project provided practical experience with:

- Reinforcement Learning
- Deep Q-Learning
- Double DQN
- PyTorch
- Neural Network Training
- Bellman Equation
- Hyperparameter Tuning
- Experiment Tracking
- Model Evaluation
- RL Debugging

---

## Future Improvements

Potential future extensions:

- Prioritized Experience Replay
- Dueling DQN
- Frame Stacking
- CNN-based State Representation
- Hyperparameter Optimization
- TensorBoard Integration
- PPO and Actor-Critic Methods

---

## Author

**Sanjay S**

GitHub: https://github.com/Mr-San2005