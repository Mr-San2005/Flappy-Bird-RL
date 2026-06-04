import torch

from models.dqn_network import DQN

model = DQN(input_dim=180, output_dim=2)

dummy_state = torch.rand(180)

output = model(dummy_state)

print("Output Q-values:")
print(output)

print("\nOutput shape:")
print(output.shape)