import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import matplotlib.pyplot as plt
import traci

# Build the Neural Network Model
def build_model(input_dim, output_dim):
    model = Sequential([
        Dense(64, activation='relu', input_dim=input_dim),
        Dense(64, activation='relu'),
        Dense(output_dim, activation='linear')
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

# Get state representation
def get_state():
    total_waiting_times = [traci.lane.getWaitingTime(lane_id) for lane_id in traci.lane.getIDList()]
    time_since_change = traci.trafficlight.getPhaseDuration("B2")  # Adjust phase ID if needed
    return np.array(total_waiting_times + [time_since_change])

# Compute reward function
def compute_reward():
    total_waiting_time = sum(traci.lane.getWaitingTime(lane_id) for lane_id in traci.lane.getIDList())
    time_since_change = traci.trafficlight.getPhaseDuration("B2")
    return - (total_waiting_time + time_since_change)

# Train using TD(0) with Function Approximation
def train_td0_nn(num_episodes=100, gamma=0.99, epsilon=0.1):
    num_lanes = len(traci.lane.getIDList())
    input_dim = num_lanes + 1
    num_actions = 2  # Green for EW or NS
    model = build_model(input_dim, num_actions)
    
    total_rewards = []
    avg_td_errors = []

    for episode in range(num_episodes):
        print(f"Episode {episode + 1}")
        traci.load(["-c", "rayudu.sumocfg"])  # Update with your SUMO configuration file path
        state = get_state()
        episode_reward = 0
        episode_td_errors = []

        while traci.simulation.getMinExpectedNumber() > 0:
            # Epsilon-greedy policy
            if np.random.rand() < epsilon:
                action = np.random.choice(num_actions)
            else:
                q_values = model.predict(state.reshape(1, -1), verbose=0)
                action = np.argmax(q_values)
            
            # Take action
            if action == 0:
                traci.trafficlight.setPhase("B2", 0)  # Green for EW
            elif action == 1:
                traci.trafficlight.setPhase("B2", 2)  # Green for NS
            traci.simulationStep()
            
            # Observe next state and reward
            next_state = get_state()
            reward = compute_reward()
            episode_reward += reward
            
            # TD(0) Update
            q_values = model.predict(state.reshape(1, -1), verbose=0)
            q_target = q_values.copy()
            next_q_values = model.predict(next_state.reshape(1, -1), verbose=0)
            td_target = reward + gamma * np.max(next_q_values)
            td_error = td_target - q_values[0, action]
            episode_td_errors.append(td_error)
            
            q_target[0, action] = td_target
            model.fit(state.reshape(1, -1), q_target, verbose=0)
            
            state = next_state
        
        # Track metrics
        total_rewards.append(episode_reward)
        avg_td_errors.append(np.mean(np.abs(episode_td_errors)))
        print(f"Total Reward: {episode_reward}, Avg TD Error: {avg_td_errors[-1]}")
    
    return model, total_rewards, avg_td_errors

# Plot the results
def plot_results(total_rewards, avg_td_errors):
    plt.figure(figsize=(10, 6))
    
    # Plot Total Rewards
    plt.subplot(2, 1, 1)
    plt.plot(total_rewards, label="Total Rewards", color="blue")
    plt.xlabel("Episode", fontsize=14)
    plt.ylabel("Total Reward", fontsize=14)
    plt.title("Total Reward vs. Episodes", fontsize=16)
    plt.grid(True)
    
    # Plot Average TD Errors
    plt.subplot(2, 1, 2)
    plt.plot(avg_td_errors, label="Average TD Error", color="red")
    plt.xlabel("Episode", fontsize=14)
    plt.ylabel("Average TD Error", fontsize=14)
    plt.title("Average TD Error vs. Episodes", fontsize=16)
    plt.grid(True)
    
    plt.tight_layout()
    plt.show()

# Main function to run
if __name__ == "__main__":
    sumo_cfg_file = "rayudu.sumocfg"  # Update with your SUMO configuration file path
    traci.start(["sumo-gui", "-c", sumo_cfg_file])
    
    try:
        model, total_rewards, avg_td_errors = train_td0_nn(num_episodes=100)
        plot_results(total_rewards, avg_td_errors)
    finally:
        traci.close()
