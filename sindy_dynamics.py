"""
SINDy: Sparse Identification of Nonlinear Dynamics
Learn CartPole dynamics from data
"""
import numpy as np
import pysindy as ps
from scipy.integrate import odeint


class SINDyDynamicsModel:
    """
    Learn CartPole dynamics using SINDy
    
    State: [x, x_dot, theta, theta_dot]
    Action: force applied to cart (continuous, will be discretized)
    """
    def __init__(self, dt=0.02):
        self.dt = dt
        self.model = None
        self.is_trained = False
        
        # CartPole parameters (approximations)
        self.gravity = 9.8
        self.masscart = 1.0
        self.masspole = 0.1
        self.length = 0.5
        
    def collect_training_data(self, env, num_episodes=100):
        """
        Collect training data from environment
        Returns: states, actions, next_states
        """
        states_list = []
        actions_list = []
        next_states_list = []
        
        for episode in range(num_episodes):
            state, _ = env.reset()
            done = False
            
            while not done:
                # Random action for exploration
                action = env.action_space.sample()
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                
                states_list.append(state)
                # Convert discrete action to force: 0 -> -1, 1 -> +1
                force = -1.0 if action == 0 else 1.0
                actions_list.append([force])
                next_states_list.append(next_state)
                
                state = next_state
        
        states = np.array(states_list)
        actions = np.array(actions_list)
        next_states = np.array(next_states_list)
        
        return states, actions, next_states
    
    def train(self, states, actions, next_states):
        """
        Train SINDy model to learn dynamics
        
        We learn: dx/dt = f(x, u)
        where x = [x, x_dot, theta, theta_dot]
              u = [force]
        """
        # Compute state derivatives using finite differences
        state_derivatives = (next_states - states) / self.dt
        
        # Combine states and actions as input features
        features = np.hstack([states, actions])
        
        # Create custom library with polynomial and trigonometric terms
        # This is important for pendulum dynamics (sin, cos)
        library = ps.PolynomialLibrary(degree=2) + ps.FourierLibrary(n_frequencies=1)
        
        # Create SINDy model with STLSQ optimizer
        self.model = ps.SINDy(
            feature_library=library,
            optimizer=ps.STLSQ(threshold=0.1),
            feature_names=['x', 'x_dot', 'theta', 'theta_dot', 'force']
        )
        
        # Fit the model
        self.model.fit(features, x_dot=state_derivatives, t=self.dt)
        self.is_trained = True
        
        # Print discovered equations
        print("\n=== Discovered Dynamics Equations ===")
        self.model.print()
        print("=====================================\n")
        
        return self
    
    def predict_next_state(self, state, action):
        """
        Predict next state given current state and action
        
        Args:
            state: [x, x_dot, theta, theta_dot]
            action: discrete action (0 or 1)
        
        Returns:
            next_state: predicted next state
        """
        if not self.is_trained:
            raise RuntimeError("Model must be trained before prediction")
        
        # Convert discrete action to force
        force = -1.0 if action == 0 else 1.0
        
        # Create feature vector
        features = np.hstack([state, [force]]).reshape(1, -1)
        
        # Predict derivative
        state_derivative = self.model.predict(features)[0]
        
        # Euler integration: x(t+dt) = x(t) + dt * dx/dt
        next_state = state + self.dt * state_derivative
        
        return next_state
    
    def simulate_rollout(self, initial_state, actions):
        """
        Simulate a trajectory given initial state and sequence of actions
        
        Args:
            initial_state: starting state
            actions: list of actions
        
        Returns:
            states: predicted trajectory
        """
        states = [initial_state]
        state = initial_state.copy()
        
        for action in actions:
            state = self.predict_next_state(state, action)
            states.append(state)
        
        return np.array(states)
    
    def get_prediction_error(self, states, actions, next_states):
        """
        Compute prediction error on test data
        """
        predictions = []
        for state, action in zip(states, actions):
            pred = self.predict_next_state(state, int(action[0] > 0))
            predictions.append(pred)
        
        predictions = np.array(predictions)
        mse = np.mean((predictions - next_states) ** 2)
        mae = np.mean(np.abs(predictions - next_states))
        
        return {'mse': mse, 'mae': mae}


class PhysicsBasedDynamics:
    """
    Ground truth physics model for comparison
    Based on CartPole equations of motion
    """
    def __init__(self, dt=0.02):
        self.dt = dt
        self.gravity = 9.8
        self.masscart = 1.0
        self.masspole = 0.1
        self.total_mass = self.masscart + self.masspole
        self.length = 0.5
        self.polemass_length = self.masspole * self.length
        self.force_mag = 10.0
    
    def dynamics(self, state, force):
        """
        Compute state derivative using physics equations
        """
        x, x_dot, theta, theta_dot = state
        
        costheta = np.cos(theta)
        sintheta = np.sin(theta)
        
        temp = (force + self.polemass_length * theta_dot**2 * sintheta) / self.total_mass
        
        thetaacc = (self.gravity * sintheta - costheta * temp) / \
                   (self.length * (4.0/3.0 - self.masspole * costheta**2 / self.total_mass))
        
        xacc = temp - self.polemass_length * thetaacc * costheta / self.total_mass
        
        return np.array([x_dot, xacc, theta_dot, thetaacc])
    
    def predict_next_state(self, state, action):
        """Predict next state"""
        force = -self.force_mag if action == 0 else self.force_mag
        derivative = self.dynamics(state, force)
        return state + self.dt * derivative