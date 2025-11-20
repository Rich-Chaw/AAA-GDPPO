"""
Simple integration test for PPO trainer with Actor-Critic.
"""
import os
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src', 'training'))

import torch
import networkx as nx
from models import GraphSageEncoder, ActorCritic
from ppo_trainer import PPOTrainer, PPOConfig

# Mock environment for testing
class SimpleEnv:
    def __init__(self):
        self.graph = None
        self.step_count = 0
        
    def reset(self):
        self.step_count = 0
        self.graph = nx.erdos_renyi_graph(10, 0.4)
        available_actions = torch.zeros(20)
        available_actions[:len(self.graph.nodes())] = 1
        return {
            'graph': self.graph,
            'available_actions': available_actions
        }
    
    def step(self, action):
        self.step_count += 1
        
        # Remove node if valid
        if action < len(self.graph.nodes()):
            self.graph.remove_node(action)
            # Relabel nodes
            mapping = {old: new for new, old in enumerate(sorted(self.graph.nodes()))}
            self.graph = nx.relabel_nodes(self.graph, mapping)
        
        # Simple reward
        reward = 0.1 if len(self.graph.nodes()) > 0 else 1.0
        done = self.step_count >= 5 or len(self.graph.nodes()) <= 2
        
        available_actions = torch.zeros(20)
        if len(self.graph.nodes()) > 0:
            available_actions[:len(self.graph.nodes())] = 1
            
        return {
            'graph': self.graph,
            'available_actions': available_actions
        }, reward, done, {}

def main():
    print("Testing PPO Trainer Integration...")
    
    # Use CPU device for testing
    device = torch.device('cpu')
    
    # Create components
    encoder = GraphSageEncoder(node_feature_dim=5, embedding_dim=32, num_layers=2)
    actor_critic = ActorCritic(graph_encoder=encoder, max_nodes=20, hidden_dim=64)
    
    config = PPOConfig(
        rollout_steps=3,
        num_envs=2,
        batch_size=4,
        num_epochs=2,
        lr_actor=1e-3,
        lr_critic=1e-3
    )
    
    trainer = PPOTrainer(actor_critic=actor_critic, config=config, device=device)
    
    # Create environments
    envs = [SimpleEnv() for _ in range(2)]
    
    # Run a few training steps
    for i in range(3):
        print(f"\nTraining step {i+1}:")
        stats = trainer.train_step(envs)
        
        print(f"  Mean reward: {stats['mean_episode_reward']:.3f}")
        print(f"  Policy loss: {stats['policy_loss']:.4f}")
        print(f"  Value loss: {stats['value_loss']:.4f}")
        print(f"  Entropy: {stats['entropy']:.4f}")
        print(f"  Steps: {trainer.step_count}")
    
    print("\n✅ PPO Trainer integration test completed successfully!")

if __name__ == "__main__":
    main()