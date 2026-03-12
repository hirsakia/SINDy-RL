"""
Option A: Model-Based RL with SINDy
Uses SINDy model to generate simulated experience
Much better sample efficiency than model-free
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
from baseline_dqn import DQNNetwork


class ModelBasedDQNAgent:
    """
    Model-Based DQN using SINDy dynamics model
    
    Key idea:
    1. Learn dynamics with SINDy from limited real data
    2. Use SINDy model to generate simulated rollouts
    3. Train policy on mix of real and simulated data
    """
    def __init__(
        self,
        state_dim,
        action_dim,
        dynamics_model,
        learning_rate=0.001,
        gamma=0.99,
        epsilon_start=1.0,
        epsilon_end=0.01,
        epsilon_decay=0.995,
        buffer_size=10000,
        batch_size=64,
        model_rollout_length=5,
        real_ratio=0.5
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        
        # SINDy dynamics model
        self.dynamics_model = dynamics_model
        self.model_rollout_length = model_rollout_length
        self.real_ratio = real_ratio  # ratio of real vs simulated experience
        
        # Q-Networks
        self.q_network = DQNNetwork(state_dim, action_dim)
        self.target_network = DQNNetwork(state_dim, action_dim)
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        
        # Two replay buffers: real and simulated
        self.real_buffer = deque(maxlen=buffer_size)
        self.model_buffer = deque(maxlen=buffer_size)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.q_network.to(self.device)
        self.target_network.to(self.device)
        
        self.stats = {
            'real_samples': 0,
            'model_samples': 0
        }
    
    def select_action(self, state, training=True):
        """Epsilon-greedy action selection"""
        if training and random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.q_network(state_tensor)
            return q_values.argmax().item()
    
    def store_real_transition(self, state, action, reward, next_state, done):
        """Store real environment transition"""
        self.real_buffer.append((state, action, reward, next_state, done))
        self.stats['real_samples'] += 1
        
        # Generate model rollouts from this state
        if self.dynamics_model.is_trained:
            self._generate_model_rollouts(state)
    
    def _generate_model_rollouts(self, start_state, num_rollouts=3):
        """
        Generate simulated rollouts using SINDy model
        
        This is the key advantage: we can generate many trajectories
        without interacting with the real environment
        """
        for _ in range(num_rollouts):
            state = start_state.copy()
            
            for step in range(self.model_rollout_length):
                # Select action using current policy
                action = self.select_action(state, training=True)
                
                # Predict next state using SINDy
                try:
                    next_state = self.dynamics_model.predict_next_state(state, action)
                    
                    # Compute reward (CartPole reward function)
                    # Reward of 1 for each step, done if pole falls too far
                    x, x_dot, theta, theta_dot = next_state
                    done = (
                        x < -2.4 or x > 2.4 or
                        theta < -0.2095 or theta > 0.2095
                    )
                    reward = 0.0 if done else 1.0
                    
                    # Store in model buffer
                    self.model_buffer.append((state, action, reward, next_state, done))
                    self.stats['model_samples'] += 1
                    
                    if done:
                        break
                    
                    state = next_state
                    
                except Exception as e:
                    # If model prediction fails, skip this rollout
                    break
    
    def train_step(self):
        """
        Train using mix of real and simulated data
        """
        real_batch_size = int(self.batch_size * self.real_ratio)
        model_batch_size = self.batch_size - real_batch_size
        
        # Need enough samples in both buffers
        if len(self.real_buffer) < real_batch_size or len(self.model_buffer) < model_batch_size:
            return None
        
        # Sample from both buffers
        real_batch = random.sample(list(self.real_buffer), real_batch_size)
        model_batch = random.sample(list(self.model_buffer), model_batch_size)
        
        # Combine batches
        combined_batch = real_batch + model_batch
        random.shuffle(combined_batch)
        
        states, actions, rewards, next_states, dones = zip(*combined_batch)
        
        # Convert to tensors
        states = torch.FloatTensor(np.array(states)).to(self.device)
        actions = torch.LongTensor(np.array(actions)).to(self.device)
        rewards = torch.FloatTensor(np.array(rewards)).to(self.device)
        next_states = torch.FloatTensor(np.array(next_states)).to(self.device)
        dones = torch.FloatTensor(np.array(dones)).to(self.device)
        
        # Current Q values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Target Q values
        with torch.no_grad():
            next_q_values = self.target_network(next_states).max(1)[0]
            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values
        
        # Compute loss
        loss = nn.MSELoss()(current_q_values, target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def update_target_network(self):
        """Update target network"""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def decay_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
    
    def get_stats(self):
        """Get training statistics"""
        return self.stats.copy()
    
    def save(self, filepath):
        """Save model"""
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'stats': self.stats
        }, filepath)
    
    def load(self, filepath):
        """Load model"""
        checkpoint = torch.load(filepath)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']
        self.stats = checkpoint['stats']