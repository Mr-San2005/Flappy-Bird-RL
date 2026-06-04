import gymnasium as gym
import flappy_bird_gymnasium

env = gym.make("FlappyBird-v0", render_mode="human")

print("Observation Space:")
print(env.observation_space)

print("\nAction Space:")
print(env.action_space)

observation, info = env.reset()

done = False

while not done:
    print(observation)
    action = env.action_space.sample()
    
    observation, reward, terminated, truncated, info = env.step(action)
    print("Reward:", reward)
    done = terminated or truncated

env.close()