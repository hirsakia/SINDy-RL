"""
Option B: Hybrid SINDy+RL
Uses SINDy for improved value estimation and planning
Best of both worlds: model-based efficiency + model-free robustness
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
from baseline_dqn import DQNNetwork, ReplayBuffer


class HybridSINDyRLAgent:
    """
    Hybrid approach combining SINDy and RL
    
    Key ideas:
    1. Use SINDy to predict future states (multi-step lookahead)
    2. Enhance value estimation with model predictions
    3. Use model uncertainty to guide exploration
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
        lookahead_steps=3,
        model_weight=0.5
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
        self.lookahead_steps = lookahead_steps
        self.model_weight = model_weight  # weight for model-based vs model-free
        
        # Q-Networks
        self.q_network = DQNNetwork(state_dim, action_dim)
        self.target_network = DQNNetwork(state_dim, action_dim)
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        self.replay_buffer = ReplayBuffer(buffer_size)
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.q_network.to(self.device)
        self.target_network.to(self.device)
        
        self.stats = {
            'model_enhanced_decisions': 0,
            'model_prediction_errors': []
        }
    
    def select_action(self, state, training=True):
        """
        Enhanced action selection using both Q-values and model lookahead
        """
        if training and random.random() < self.epsilon:
            return random.randrange(self.action_dim)
        
        # Get Q-values from network
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values_network = self.q_network(state_tensor).cpu().numpy()[0]
        
        # If model is trained, enhance with lookahead
        if self.dynamics_model.is_trained and training:
            q_values_model = self._compute_model_based_values(state)
            
            # Combine model-free and model-based estimates
            q_values = (1 - self.model_weight) * q_values_network + \
                       self.model_weight * q_values_model
            
            self.stats['model_enhanced_decisions'] += 1
        else:
            q_values = q_values_network
        
        return np.argmax(q_values)
    
    def _compute_model_based_values(self, state):
        """
        Compute Q-values using model-based lookahead
        
        For each action:
        1. Use SINDy to predict future states
        2. Accumulate discounted rewards
        3. Add terminal value from Q-network
        """
        q_values = np.zeros(self.action_dim)
        
        for action in range(self.action_dim):
            try:
                total_reward = 0
                current_state = state.copy()
                discount = 1.0
                
                # Rollout with SINDy
                for step in range(self.lookahead_steps):
                    # Predict next state
                    next_state = self.dynamics_model.predict_next_state(current_state, action)
                    
                    # Compute reward
                    x, x_dot, theta, theta_dot = next_state
                    done = (
                        x < -2.4 or x > 2.4 or
                        theta < -0.2095 or theta > 0.2095
                    )
                    reward = 0.0 if done else 1.0
                    
                    total_reward += discount * reward
                    discount *= self.gamma
                    
                    if done:
                        break
                    
                    current_state = next_state
                    # For subsequent steps, use greedy action
                    if step < self.lookahead_steps - 1:
                        with torch.no_grad():
                            state_tensor = torch.FloatTensor(current_state).unsqueeze(0).to(self.device)
                            action = self.q_network(state_tensor).argmax().item()
                
                # Add terminal value from Q-network
                if not done:
                    with torch.no_grad():
                        state_tensor = torch.FloatTensor(current_state).unsqueeze(0).to(self.device)
                        terminal_value = self.q_network(state_tensor).max().item()
                        total_reward += discount * terminal_value
                
                q_values[action] = total_reward
                
            except Exception as e:
                # If model fails, use Q-network value
                with torch.no_grad():
                    state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                    q_values[action] = self.q_network(state_tensor)[0][action].item()
        
        return q_values
    
    def store_transition(self, state, action, reward, next_state, done):
        """Store transition and track model accuracy"""
        self.replay_buffer.push(state, action, reward, next_state, done)
        
        # Track model prediction error
        if self.dynamics_model.is_trained:
            try:
                predicted_state = self.dynamics_model.predict_next_state(state, action)
                error = np.mean((predicted_state - next_state) ** 2)
                self.stats['model_prediction_errors'].append(error)
            except:
                pass
    
    def train_step(self):
        """
        Enhanced training with model-based value targets
        """
        if len(self.replay_buffer) < self.batch_size:
            return None
        
        # Sample from replay buffer
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        # Current Q values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Compute target Q values with model enhancement
        with torch.no_grad():
            # Standard TD target
            next_q_values_network = self.target_network(next_states).max(1)[0]
            td_targets = rewards + (1 - dones) * self.gamma * next_q_values_network
            
            # Model-based multi-step targets (if model is trained)
            if self.dynamics_model.is_trained:
                model_targets = self._compute_model_targets(
                    states.cpu().numpy(),
                    actions.cpu().numpy(),
                    next_states.cpu().numpy(),
                    dones.cpu().numpy()
                )
                model_targets = torch.FloatTensor(model_targets).to(self.device)
                
                # Combine TD and model-based targets
                target_q_values = (1 - self.model_weight) * td_targets + \
                                  self.model_weight * model_targets
            else:
                target_q_values = td_targets
        
        # Compute loss
        loss = nn.MSELoss()(current_q_values, target_q_values)
        
        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        return loss.item()
    
    def _compute_model_targets(self, states, actions, next_states, dones):
        """
        Compute n-step returns using SINDy model
        """
        batch_size = len(states)
        targets = np.zeros(batch_size)
        
        for i in range(batch_size):
            if dones[i]:
                targets[i] = 0.0
                continue
            
            try:
                total_reward = 0
                discount = self.gamma
                current_state = next_states[i]
                
                # Multi-step rollout
                for step in range(self.lookahead_steps - 1):
                    # Predict next state
                    next_state = self.dynamics_model.predict_next_state(
                        current_state, 
                        int(actions[i])
                    )
                    
                    # Compute reward
                    x, x_dot, theta, theta_dot = next_state
                    done = (
                        x < -2.4 or x > 2.4 or
                        theta < -0.2095 or theta > 0.2095
                    )
                    reward = 0.0 if done else 1.0
                    
                    total_reward += discount * reward
                    discount *= self.gamma
                    
                    if done:
                        break
                    
                    current_state = next_state
                
                # Add terminal value
                if not done:
                    with torch.no_grad():
                        state_tensor = torch.FloatTensor(current_state).unsqueeze(0).to(self.device)
                        terminal_value = self.target_network(state_tensor).max().item()
                        total_reward += discount * terminal_value
                
                targets[i] = total_reward
                
            except:
                # Fall back to network value
                with torch.no_grad():
                    state_tensor = torch.FloatTensor(next_states[i]).unsqueeze(0).to(self.device)
                    targets[i] = self.target_network(state_tensor).max().item()
        
        return targets
    
    def update_target_network(self):
        """Update target network"""
        self.target_network.load_state_dict(self.q_network.state_dict())
    
    def decay_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
    
    def get_stats(self):
        """Get training statistics"""
        stats = self.stats.copy()
        if len(stats['model_prediction_errors']) > 0:
            stats['avg_model_error'] = np.mean(stats['model_prediction_errors'][-100:])
        return stats
    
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