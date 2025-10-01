import numpy as np
import matplotlib.pyplot as plt
import traci
from collections import defaultdict

# ==================== STATE AND ACTION UTILITIES ====================

def discretize_state(state, bins=5):
    """Discretize continuous state into bins for tabular methods"""
    discretized = []
    for val in state:
        # Normalize and bin the values
        if val < 0:
            val = 0
        bin_idx = min(int(val / 10), bins - 1)  # Adjust binning based on your state range
        discretized.append(bin_idx)
    return tuple(discretized)

def get_state():
    """Get current state from SUMO"""
    total_waiting_times = [traci.lane.getWaitingTime(lane_id) for lane_id in traci.lane.getIDList()]
    time_since_change = traci.trafficlight.getPhaseDuration("B2")
    return np.array(total_waiting_times + [time_since_change])

def compute_reward():
    """Compute reward based on waiting times"""
    total_waiting_time = sum(traci.lane.getWaitingTime(lane_id) for lane_id in traci.lane.getIDList())
    time_since_change = traci.trafficlight.getPhaseDuration("B2")
    return -(total_waiting_time + time_since_change)

def apply_action(action):
    """Apply action to traffic light"""
    if action == 0:
        traci.trafficlight.setPhase("B2", 0)  # Green for EW
    elif action == 1:
        traci.trafficlight.setPhase("B2", 2)  # Green for NS

# ==================== POLICY ITERATION ====================

class PolicyIteration:
    def __init__(self, num_actions=2, gamma=0.99, theta=0.01):
        self.num_actions = num_actions
        self.gamma = gamma
        self.theta = theta  # Convergence threshold
        self.V = defaultdict(float)  # State value function
        self.policy = defaultdict(lambda: 0)  # Deterministic policy
        self.transitions = defaultdict(lambda: defaultdict(list))  # s,a -> [(s', r, prob)]
        
    def collect_transitions(self, num_episodes=50):
        """Collect transition data from environment"""
        print("Collecting transition data...")
        transition_counts = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        reward_sums = defaultdict(lambda: defaultdict(float))
        
        for episode in range(num_episodes):
            print(f"Data collection episode {episode + 1}/{num_episodes}")
            traci.load(["-c", "rayudu.sumocfg"])
            
            while traci.simulation.getMinExpectedNumber() > 0:
                state = discretize_state(get_state())
                action = np.random.randint(self.num_actions)  # Random exploration
                
                apply_action(action)
                traci.simulationStep()
                
                next_state = discretize_state(get_state())
                reward = compute_reward()
                
                # Count transitions
                transition_counts[state][action][next_state] += 1
                reward_sums[state][action] += reward
        
        # Convert counts to probabilities
        for s in transition_counts:
            for a in transition_counts[s]:
                total = sum(transition_counts[s][a].values())
                for s_next in transition_counts[s][a]:
                    prob = transition_counts[s][a][s_next] / total
                    avg_reward = reward_sums[s][a] / total
                    self.transitions[s][a].append((s_next, avg_reward, prob))
        
        print(f"Collected {len(self.transitions)} unique states")
    
    def policy_evaluation(self):
        """Evaluate current policy"""
        iteration = 0
        while True:
            delta = 0
            for state in self.transitions:
                v = self.V[state]
                action = self.policy[state]
                
                # Bellman expectation equation
                new_v = 0
                for next_state, reward, prob in self.transitions[state][action]:
                    new_v += prob * (reward + self.gamma * self.V[next_state])
                
                self.V[state] = new_v
                delta = max(delta, abs(v - new_v))
            
            iteration += 1
            if delta < self.theta:
                print(f"Policy evaluation converged in {iteration} iterations")
                break
    
    def policy_improvement(self):
        """Improve policy based on current value function"""
        policy_stable = True
        
        for state in self.transitions:
            old_action = self.policy[state]
            
            # Find best action
            action_values = []
            for action in range(self.num_actions):
                if action in self.transitions[state]:
                    value = 0
                    for next_state, reward, prob in self.transitions[state][action]:
                        value += prob * (reward + self.gamma * self.V[next_state])
                    action_values.append(value)
                else:
                    action_values.append(float('-inf'))
            
            best_action = np.argmax(action_values)
            self.policy[state] = best_action
            
            if old_action != best_action:
                policy_stable = False
        
        return policy_stable
    
    def train(self, max_iterations=100):
        """Run policy iteration algorithm"""
        print("\n=== Starting Policy Iteration ===")
        self.collect_transitions()
        
        for iteration in range(max_iterations):
            print(f"\nPolicy Iteration {iteration + 1}")
            
            # Policy Evaluation
            self.policy_evaluation()
            
            # Policy Improvement
            policy_stable = self.policy_improvement()
            
            if policy_stable:
                print(f"Policy converged in {iteration + 1} iterations!")
                break
        
        return self.policy, self.V

# ==================== VALUE ITERATION ====================

class ValueIteration:
    def __init__(self, num_actions=2, gamma=0.99, theta=0.01):
        self.num_actions = num_actions
        self.gamma = gamma
        self.theta = theta
        self.V = defaultdict(float)
        self.policy = defaultdict(lambda: 0)
        self.transitions = defaultdict(lambda: defaultdict(list))
    
    def collect_transitions(self, num_episodes=50):
        """Collect transition data from environment"""
        print("Collecting transition data...")
        transition_counts = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        reward_sums = defaultdict(lambda: defaultdict(float))
        
        for episode in range(num_episodes):
            print(f"Data collection episode {episode + 1}/{num_episodes}")
            traci.load(["-c", "rayudu.sumocfg"])
            
            while traci.simulation.getMinExpectedNumber() > 0:
                state = discretize_state(get_state())
                action = np.random.randint(self.num_actions)
                
                apply_action(action)
                traci.simulationStep()
                
                next_state = discretize_state(get_state())
                reward = compute_reward()
                
                transition_counts[state][action][next_state] += 1
                reward_sums[state][action] += reward
        
        # Convert to probabilities
        for s in transition_counts:
            for a in transition_counts[s]:
                total = sum(transition_counts[s][a].values())
                for s_next in transition_counts[s][a]:
                    prob = transition_counts[s][a][s_next] / total
                    avg_reward = reward_sums[s][a] / total
                    self.transitions[s][a].append((s_next, avg_reward, prob))
        
        print(f"Collected {len(self.transitions)} unique states")
    
    def train(self, max_iterations=1000):
        """Run value iteration algorithm"""
        print("\n=== Starting Value Iteration ===")
        self.collect_transitions()
        
        value_deltas = []
        
        for iteration in range(max_iterations):
            delta = 0
            
            for state in self.transitions:
                v = self.V[state]
                
                # Bellman optimality equation
                action_values = []
                for action in range(self.num_actions):
                    if action in self.transitions[state]:
                        value = 0
                        for next_state, reward, prob in self.transitions[state][action]:
                            value += prob * (reward + self.gamma * self.V[next_state])
                        action_values.append(value)
                    else:
                        action_values.append(float('-inf'))
                
                self.V[state] = max(action_values)
                delta = max(delta, abs(v - self.V[state]))
            
            value_deltas.append(delta)
            
            if iteration % 10 == 0:
                print(f"Iteration {iteration + 1}, Delta: {delta:.6f}")
            
            if delta < self.theta:
                print(f"Value iteration converged in {iteration + 1} iterations!")
                break
        
        # Extract optimal policy
        for state in self.transitions:
            action_values = []
            for action in range(self.num_actions):
                if action in self.transitions[state]:
                    value = 0
                    for next_state, reward, prob in self.transitions[state][action]:
                        value += prob * (reward + self.gamma * self.V[next_state])
                    action_values.append(value)
                else:
                    action_values.append(float('-inf'))
            
            self.policy[state] = np.argmax(action_values)
        
        return self.policy, self.V, value_deltas

# ==================== EVALUATION ====================

def evaluate_policy(policy, num_episodes=10):
    """Evaluate a learned policy"""
    print("\n=== Evaluating Policy ===")
    total_rewards = []
    
    for episode in range(num_episodes):
        print(f"Evaluation episode {episode + 1}/{num_episodes}")
        traci.load(["-c", "rayudu.sumocfg"])
        episode_reward = 0
        
        while traci.simulation.getMinExpectedNumber() > 0:
            state = discretize_state(get_state())
            action = policy[state]
            
            apply_action(action)
            traci.simulationStep()
            
            reward = compute_reward()
            episode_reward += reward
        
        total_rewards.append(episode_reward)
        print(f"Episode reward: {episode_reward}")
    
    avg_reward = np.mean(total_rewards)
    print(f"\nAverage reward over {num_episodes} episodes: {avg_reward}")
    return total_rewards

# ==================== VISUALIZATION ====================

def plot_comparison(pi_rewards, vi_rewards, vi_deltas=None):
    """Plot comparison of both methods"""
    fig, axes = plt.subplots(2, 1, figsize=(12, 10))
    
    # Evaluation rewards comparison
    axes[0].plot(pi_rewards, label="Policy Iteration", marker='o', linewidth=2)
    axes[0].plot(vi_rewards, label="Value Iteration", marker='s', linewidth=2)
    axes[0].set_xlabel("Episode", fontsize=14)
    axes[0].set_ylabel("Total Reward", fontsize=14)
    axes[0].set_title("Policy Evaluation: Reward Comparison", fontsize=16)
    axes[0].legend(fontsize=12)
    axes[0].grid(True, alpha=0.3)
    
    # Value iteration convergence
    if vi_deltas:
        axes[1].plot(vi_deltas, color='green', linewidth=2)
        axes[1].set_xlabel("Iteration", fontsize=14)
        axes[1].set_ylabel("Max Value Change (Delta)", fontsize=14)
        axes[1].set_title("Value Iteration Convergence", fontsize=16)
        axes[1].set_yscale('log')
        axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# ==================== MAIN EXECUTION ====================

if __name__ == "__main__":
    sumo_cfg_file = "rayudu.sumocfg"
    traci.start(["sumo-gui", "-c", sumo_cfg_file])
    
    try:
        # Policy Iteration
        print("\n" + "="*60)
        print("TRAINING WITH POLICY ITERATION")
        print("="*60)
        pi_agent = PolicyIteration(num_actions=2, gamma=0.99, theta=0.01)
        pi_policy, pi_values = pi_agent.train(max_iterations=50)
        pi_rewards = evaluate_policy(pi_policy, num_episodes=10)
        
        # Value Iteration
        print("\n" + "="*60)
        print("TRAINING WITH VALUE ITERATION")
        print("="*60)
        vi_agent = ValueIteration(num_actions=2, gamma=0.99, theta=0.01)
        vi_policy, vi_values, vi_deltas = vi_agent.train(max_iterations=1000)
        vi_rewards = evaluate_policy(vi_policy, num_episodes=10)
        
        # Comparison
        print("\n" + "="*60)
        print("RESULTS COMPARISON")
        print("="*60)
        print(f"Policy Iteration - Avg Reward: {np.mean(pi_rewards):.2f}")
        print(f"Value Iteration  - Avg Reward: {np.mean(vi_rewards):.2f}")
        
        # Plot results
        plot_comparison(pi_rewards, vi_rewards, vi_deltas)
        
    finally:
        traci.close()