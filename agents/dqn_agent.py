import random

import numpy as np
import torch

from models.dqn_network import DQN
from memory.replay_buffer import ReplayBuffer

import torch.nn as nn
import torch.optim as optim
from config import Config

class DQNAgent:
        def __init__(self, state_dim, action_dim):
            self.state_dim = state_dim
            self.action_dim = action_dim
            self.model = DQN(state_dim, action_dim)
            self.target_model = DQN(state_dim, action_dim)
            self.target_model.load_state_dict(self.model.state_dict())
            self.memory = ReplayBuffer(capacity=Config.REPLAY_BUFFER_SIZE)
            self.gamma = Config.GAMMA
            self.epsilon = Config.EPSILON_START
            self.epsilon_min = Config.EPSILON_MIN
            self.epsilon_decay = Config.EPSILON_DECAY
            self.optimizer = optim.Adam(self.model.parameters(), lr=Config.LEARNING_RATE)
            self.criterion = nn.MSELoss()
        
        def select_action(self, state):
            if random.random() < self.epsilon:
                return random.randrange(self.action_dim)
            state = torch.FloatTensor(state).unsqueeze(0)

            with torch.no_grad():
                q_values = self.model(state)

                return torch.argmax(q_values).item()
        
        def update_epsilon(self):
            if self.epsilon > self.epsilon_min:
                self.epsilon *= self.epsilon_decay
                self.epsilon = max(self.epsilon_min, self.epsilon)
        
        def train_step(self, batch_size):
            if len(self.memory) < batch_size:
                return
            
            batch = self.memory.sample(batch_size)
            states, actions, rewards, next_states, dones = zip(*batch)
            states = torch.FloatTensor(np.array(states))
            actions = torch.LongTensor(actions)
            rewards = torch.FloatTensor(rewards)
            next_states = torch.FloatTensor(np.array(next_states))
            dones = torch.FloatTensor(dones)

            current_q_values = self.model(states)
            current_q_values = current_q_values.gather(1,actions.unsqueeze(1)).squeeze(1)


            with torch.no_grad():
                next_actions = self.model(next_states).argmax(dim=1)
                next_q_values = self.target_model(next_states)
                max_next_q_values = next_q_values.gather(1,next_actions.unsqueeze(1)).squeeze(1)


            target_q_values = rewards + (self.gamma * max_next_q_values * (1 - dones))
            loss = self.criterion(current_q_values, target_q_values)
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(),1.0)
            self.optimizer.step()
            return loss.item()
        
        def update_target_network(self):
            self.target_model.load_state_dict(self.model.state_dict())
        
        def save_model(self, filepath):
            torch.save(self.model.state_dict(),filepath)
        
        def load_model(self, filepath):
            self.model.load_state_dict(torch.load(filepath))
            self.target_model.load_state_dict(self.model.state_dict())