import numpy as np

from agents.dqn_agent import DQNAgent

agent = DQNAgent(state_dim=180, action_dim=2)

dummy_state = np.random.rand(180)

for i in range(10):
    action = agent.select_action(dummy_state)

    print(f"Action {i+1}: {action}")

print("\nInitial epsilon:", agent.epsilon)

agent.update_epsilon()

print("Updated epsilon:", agent.epsilon)