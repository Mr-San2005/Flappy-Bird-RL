import gymnasium as gym
import flappy_bird_gymnasium

from agents.dqn_agent import DQNAgent

env = gym.make("FlappyBird-v0",render_mode="human")
state_dim = env.observation_space.shape[0]
action_dim = env.action_space.n
agent = DQNAgent(state_dim, action_dim)
agent.load_model("checkpoints/dqn_model.pth")
agent.epsilon = 0
state, _ = env.reset()
done = False
while not done:
    action = agent.select_action(state)
    next_state, reward, terminated, truncated, _ = env.step(action)
    done = terminated or truncated
    state = next_state
env.close()
    