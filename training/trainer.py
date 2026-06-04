import gymnasium as gym
import flappy_bird_gymnasium
from config import Config
from agents.dqn_agent import DQNAgent
import matplotlib.pyplot as plt

def moving_average(data, window_size=20):
    averages = []

    for i in range(len(data)):
        start = max(0, i - window_size + 1)
        window = data[start:i + 1]

        averages.append(sum(window) / len(window))

    return averages

env = gym.make("FlappyBird-v0")

state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

agent = DQNAgent(state_dim, action_dim)

episodes = Config.EPISODES
batch_size = Config.BATCH_SIZE
target_update_frequency = Config.TARGET_UPDATE_FREQUENCY

reward_history = []
loss_history = []
epsilon_history = []

for episode in range(episodes):
    state, _ = env.reset()
    done = False
    total_reward = 0
    episode_loss = 0
    while not done:
        action = agent.select_action(state)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        agent.memory.push(
            state,
            action,
            reward,
            next_state,
            done
        )

        loss = agent.train_step(batch_size)
        if loss is not None:
            episode_loss += loss

        state = next_state
        total_reward += reward

    agent.update_epsilon()
    if (episode + 1) % target_update_frequency == 0:
        agent.update_target_network()
        print("Target network updated")
    reward_history.append(total_reward)
    loss_history.append(episode_loss)
    epsilon_history.append(agent.epsilon)
    print(
        f"Episode: {episode + 1}, "
        f"Reward: {total_reward:.2f}, "
        f"Loss: {episode_loss:.4f}, "
        f"Epsilon: {agent.epsilon:.3f}"
    )
agent.save_model("checkpoints/dqn_model.pth")
print("Model saved successfully!")
moving_avg_rewards = moving_average(reward_history)


plt.figure(figsize=(10, 5))

plt.plot(reward_history, label="Episode Reward")
plt.plot(moving_avg_rewards, label="Moving Average Reward")

plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title("Training Rewards")

plt.legend()

# plt.show()
plt.savefig("plots/reward_curve.png")
plt.figure(figsize=(10, 5))

plt.plot(loss_history)

plt.xlabel("Episode")
plt.ylabel("Loss")
plt.title("Training Loss")

# plt.show()
plt.savefig("plots/loss_curve.png")

plt.figure(figsize=(10, 5))

plt.plot(epsilon_history)

plt.xlabel("Episode")
plt.ylabel("Epsilon")
plt.title("Epsilon Decay")

# plt.show()
plt.savefig("plots/epsilon_curve.png")


env.close()
