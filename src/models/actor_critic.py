"""
Actor-Critic Network Architecture for PPO-based Network Dismantling.

This module implements the Actor-Critic architecture combining policy and value networks
with shared graph encoder for efficient parameter sharing and learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from typing import List, Tuple, Dict, Optional, Union
import networkx as nx
from torch_geometric.data import Batch
import numpy as np

from .graph_encoder import GraphEncoder, GraphSageEncoder, GINEncoder, S2VEncoder


class ActorNetwork(nn.Module):
    """
    Actor network for policy learning that outputs action probabilities for node selection.
    
    The actor network takes graph embeddings and outputs a probability distribution
    over nodes for selection in the network dismantling task.
    """
    
    def __init__(self,
                 state_dim: int,
                 max_nodes: int,
                 hidden_dim: int = 256,
                 num_layers: int = 2,
                 activation: str = 'relu',
                 dropout: float = 0.1):
        """
        Initialize Actor network.
        
        Args:
            state_dim: Dimension of state representation (graph embedding)
            max_nodes: Maximum number of nodes in any graph (for action space)
            hidden_dim: Hidden layer dimension
            num_layers: Number of hidden layers
            activation: Activation function ('relu', 'tanh', 'gelu')
            dropout: Dropout probability
        """
        super(ActorNetwork, self).__init__()
        
        self.state_dim = state_dim
        self.max_nodes = max_nodes
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        
        # Activation function
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        elif activation == 'gelu':
            self.activation = nn.GELU()
        else:
            raise ValueError(f"Unknown activation: {activation}")
        
        # Build policy network layers
        layers = []
        
        # Input layer
        layers.append(nn.Linear(state_dim, hidden_dim))
        layers.append(self.activation)
        layers.append(nn.Dropout(dropout))
        
        # Hidden layers
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(self.activation)
            layers.append(nn.Dropout(dropout))
        
        # Output layer (action logits)
        layers.append(nn.Linear(hidden_dim, max_nodes))
        
        self.policy_net = nn.Sequential(*layers)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=0.01)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def forward(self, 
                state_embeddings: torch.Tensor,
                available_actions: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Forward pass through actor network.
        
        Args:
            state_embeddings: State representations [batch_size, state_dim]
            available_actions: Binary mask for valid actions [batch_size, max_nodes]
            
        Returns:
            action_logits: Raw action logits [batch_size, max_nodes]
        """
        # Get action logits
        action_logits = self.policy_net(state_embeddings)
        
        # Apply action masking if provided
        if available_actions is not None:
            # Set logits of unavailable actions to large negative value
            mask = available_actions.bool()
            action_logits = action_logits.masked_fill(~mask, -1e8)
        
        return action_logits
    
    def get_action_probs(self, 
                        state_embeddings: torch.Tensor,
                        available_actions: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Get action probabilities from state embeddings.
        
        Args:
            state_embeddings: State representations [batch_size, state_dim]
            available_actions: Binary mask for valid actions [batch_size, max_nodes]
            
        Returns:
            action_probs: Action probabilities [batch_size, max_nodes]
        """
        action_logits = self.forward(state_embeddings, available_actions)
        action_probs = F.softmax(action_logits, dim=-1)
        return action_probs
    
    def sample_action(self, 
                     state_embeddings: torch.Tensor,
                     available_actions: Optional[torch.Tensor] = None,
                     deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample actions from the policy.
        
        Args:
            state_embeddings: State representations [batch_size, state_dim]
            available_actions: Binary mask for valid actions [batch_size, max_nodes]
            deterministic: Whether to use deterministic (greedy) action selection
            
        Returns:
            Tuple of (actions, log_probs)
            - actions: Sampled actions [batch_size]
            - log_probs: Log probabilities of sampled actions [batch_size]
        """
        action_logits = self.forward(state_embeddings, available_actions)
        
        if deterministic:
            # Greedy action selection
            actions = torch.argmax(action_logits, dim=-1)
            # Get log probabilities for the selected actions
            action_probs = F.softmax(action_logits, dim=-1)
            log_probs = torch.log(action_probs.gather(1, actions.unsqueeze(1))).squeeze(1)
        else:
            # Stochastic action selection
            dist = Categorical(logits=action_logits)
            actions = dist.sample()
            log_probs = dist.log_prob(actions)
        
        return actions, log_probs
    
    def evaluate_actions(self, 
                        state_embeddings: torch.Tensor,
                        actions: torch.Tensor,
                        available_actions: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate given actions under current policy.
        
        Args:
            state_embeddings: State representations [batch_size, state_dim]
            actions: Actions to evaluate [batch_size]
            available_actions: Binary mask for valid actions [batch_size, max_nodes]
            
        Returns:
            Tuple of (log_probs, entropy)
            - log_probs: Log probabilities of given actions [batch_size]
            - entropy: Policy entropy [batch_size]
        """
        action_logits = self.forward(state_embeddings, available_actions)
        dist = Categorical(logits=action_logits)
        
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy()
        
        return log_probs, entropy


class CriticNetwork(nn.Module):
    """
    Critic network for state value estimation used in advantage calculation.
    
    The critic network estimates the value function V(s) for states in the
    network dismantling environment.
    """
    
    def __init__(self,
                 state_dim: int,
                 hidden_dim: int = 256,
                 num_layers: int = 2,
                 activation: str = 'relu',
                 dropout: float = 0.1,
                 value_head_type: str = 'mlp'):
        """
        Initialize Critic network.
        
        Args:
            state_dim: Dimension of state representation (graph embedding)
            hidden_dim: Hidden layer dimension
            num_layers: Number of hidden layers
            activation: Activation function ('relu', 'tanh', 'gelu')
            dropout: Dropout probability
            value_head_type: Type of value head ('mlp', 'attention')
        """
        super(CriticNetwork, self).__init__()
        
        self.state_dim = state_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        self.value_head_type = value_head_type
        
        # Activation function
        if activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'tanh':
            self.activation = nn.Tanh()
        elif activation == 'gelu':
            self.activation = nn.GELU()
        else:
            raise ValueError(f"Unknown activation: {activation}")
        
        # Build value network
        if value_head_type == 'mlp':
            self._build_mlp_head()
        elif value_head_type == 'attention':
            self._build_attention_head()
        else:
            raise ValueError(f"Unknown value head type: {value_head_type}")
        
        # Initialize weights
        self._init_weights()
    
    def _build_mlp_head(self):
        """Build MLP-based value head."""
        layers = []
        
        # Input layer
        layers.append(nn.Linear(self.state_dim, self.hidden_dim))
        layers.append(self.activation)
        layers.append(nn.Dropout(self.dropout))
        
        # Hidden layers
        for _ in range(self.num_layers - 1):
            layers.append(nn.Linear(self.hidden_dim, self.hidden_dim))
            layers.append(self.activation)
            layers.append(nn.Dropout(self.dropout))
        
        # Output layer (single value)
        layers.append(nn.Linear(self.hidden_dim, 1))
        
        self.value_net = nn.Sequential(*layers)
    
    def _build_attention_head(self):
        """Build attention-based value head."""
        # Multi-head attention for state processing
        self.attention = nn.MultiheadAttention(
            embed_dim=self.state_dim,
            num_heads=8,
            dropout=self.dropout,
            batch_first=True
        )
        
        # MLP after attention
        self.value_net = nn.Sequential(
            nn.Linear(self.state_dim, self.hidden_dim),
            self.activation,
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            self.activation,
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_dim // 2, 1)
        )
    
    def _init_weights(self):
        """Initialize network weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, gain=1.0)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def forward(self, state_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through critic network.
        
        Args:
            state_embeddings: State representations [batch_size, state_dim]
            
        Returns:
            state_values: Estimated state values [batch_size, 1]
        """
        if self.value_head_type == 'attention':
            # Apply self-attention to state embeddings
            # Treat each state as a sequence of length 1
            state_embeddings = state_embeddings.unsqueeze(1)  # [batch_size, 1, state_dim]
            attended_states, _ = self.attention(
                state_embeddings, state_embeddings, state_embeddings
            )
            state_embeddings = attended_states.squeeze(1)  # [batch_size, state_dim]
        
        # Get state values
        state_values = self.value_net(state_embeddings)
        
        return state_values
    
    def compute_value_targets(self, 
                             rewards: torch.Tensor,
                             next_values: torch.Tensor,
                             dones: torch.Tensor,
                             gamma: float = 0.99) -> torch.Tensor:
        """
        Compute value targets for training.
        
        Args:
            rewards: Rewards [batch_size]
            next_values: Next state values [batch_size]
            dones: Episode termination flags [batch_size]
            gamma: Discount factor
            
        Returns:
            value_targets: Target values for training [batch_size]
        """
        value_targets = rewards + gamma * next_values * (1 - dones.float())
        return value_targets
    
    def compute_advantages(self, 
                          rewards: torch.Tensor,
                          values: torch.Tensor,
                          next_values: torch.Tensor,
                          dones: torch.Tensor,
                          gamma: float = 0.99,
                          gae_lambda: float = 0.95) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute Generalized Advantage Estimation (GAE).
        
        Args:
            rewards: Rewards [seq_len, batch_size]
            values: State values [seq_len, batch_size]
            next_values: Next state values [seq_len, batch_size]
            dones: Episode termination flags [seq_len, batch_size]
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
            
        Returns:
            Tuple of (advantages, returns)
            - advantages: GAE advantages [seq_len, batch_size]
            - returns: Value targets [seq_len, batch_size]
        """
        seq_len, batch_size = rewards.shape
        advantages = torch.zeros_like(rewards)
        
        # Compute TD errors
        td_errors = rewards + gamma * next_values * (1 - dones.float()) - values
        
        # Compute GAE advantages
        gae = 0
        for t in reversed(range(seq_len)):
            gae = td_errors[t] + gamma * gae_lambda * (1 - dones[t].float()) * gae
            advantages[t] = gae
        
        # Compute returns
        returns = advantages + values
        
        return advantages, returns


class ActorCritic(nn.Module):
    """
    Combined Actor-Critic network for PPO-based network dismantling.
    
    This class combines the actor and critic networks with a shared graph encoder
    for efficient parameter sharing and coordinated learning.
    """
    
    def __init__(self,
                 graph_encoder: GraphEncoder,
                 max_nodes: int,
                 hidden_dim: int = 256,
                 actor_layers: int = 2,
                 critic_layers: int = 2,
                 activation: str = 'relu',
                 dropout: float = 0.1,
                 value_head_type: str = 'mlp',
                 shared_encoder: bool = True):
        """
        Initialize Actor-Critic network.
        
        Args:
            graph_encoder: Graph neural network encoder
            max_nodes: Maximum number of nodes in any graph
            hidden_dim: Hidden layer dimension for actor and critic
            actor_layers: Number of layers in actor network
            critic_layers: Number of layers in critic network
            activation: Activation function
            dropout: Dropout probability
            value_head_type: Type of value head ('mlp', 'attention')
            shared_encoder: Whether to share encoder between actor and critic
        """
        super(ActorCritic, self).__init__()
        
        self.max_nodes = max_nodes
        self.hidden_dim = hidden_dim
        self.shared_encoder = shared_encoder
        
        # Graph encoder(s)
        if shared_encoder:
            self.graph_encoder = graph_encoder
            self.critic_encoder = None
        else:
            self.graph_encoder = graph_encoder
            # Create separate encoder for critic (same architecture)
            # We'll create a new instance with the same parameters
            encoder_class = type(graph_encoder)
            if hasattr(graph_encoder, 'node_feature_dim'):
                self.critic_encoder = encoder_class(
                    node_feature_dim=graph_encoder.node_feature_dim,
                    embedding_dim=graph_encoder.embedding_dim,
                    num_layers=graph_encoder.num_layers,
                    dropout=graph_encoder.dropout,
                    batch_norm=graph_encoder.batch_norm
                )
            else:
                # Fallback: use shared encoder if we can't create a separate one
                self.critic_encoder = None
        
        # Get encoder output dimension
        encoder_dim = graph_encoder.get_output_dim()
        
        # Actor network
        self.actor = ActorNetwork(
            state_dim=encoder_dim,
            max_nodes=max_nodes,
            hidden_dim=hidden_dim,
            num_layers=actor_layers,
            activation=activation,
            dropout=dropout
        )
        
        # Critic network
        self.critic = CriticNetwork(
            state_dim=encoder_dim,
            hidden_dim=hidden_dim,
            num_layers=critic_layers,
            activation=activation,
            dropout=dropout,
            value_head_type=value_head_type
        )
        
        # State preprocessing layers
        self.state_processor = nn.Sequential(
            nn.Linear(encoder_dim, encoder_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
    
    def encode_states(self, 
                     batch_graphs: Union[List[nx.Graph], Batch],
                     node_features: Optional[torch.Tensor] = None,
                     for_critic: bool = False) -> torch.Tensor:
        """
        Encode graph states using the graph encoder.
        
        Args:
            batch_graphs: List of NetworkX graphs or PyTorch Geometric batch
            node_features: Optional pre-computed node features
            for_critic: Whether encoding is for critic (uses separate encoder if available)
            
        Returns:
            state_embeddings: Graph embeddings [batch_size, encoder_dim]
        """
        if for_critic and not self.shared_encoder and self.critic_encoder is not None:
            encoder = self.critic_encoder
        else:
            encoder = self.graph_encoder
        
        # Get graph embeddings
        node_embeddings, graph_embeddings = encoder(batch_graphs, node_features)
        
        # Process state embeddings
        state_embeddings = self.state_processor(graph_embeddings)
        
        return state_embeddings
    
    def forward(self, 
                batch_graphs: Union[List[nx.Graph], Batch],
                available_actions: Optional[torch.Tensor] = None,
                node_features: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through Actor-Critic network.
        
        Args:
            batch_graphs: List of NetworkX graphs or PyTorch Geometric batch
            available_actions: Binary mask for valid actions [batch_size, max_nodes]
            node_features: Optional pre-computed node features
            
        Returns:
            Tuple of (action_logits, state_values)
            - action_logits: Action logits [batch_size, max_nodes]
            - state_values: State values [batch_size, 1]
        """
        # Encode states
        actor_states = self.encode_states(batch_graphs, node_features, for_critic=False)
        critic_states = self.encode_states(batch_graphs, node_features, for_critic=True)
        
        # Get action logits and state values
        action_logits = self.actor(actor_states, available_actions)
        state_values = self.critic(critic_states)
        
        return action_logits, state_values
    
    def act(self, 
            batch_graphs: Union[List[nx.Graph], Batch],
            available_actions: Optional[torch.Tensor] = None,
            node_features: Optional[torch.Tensor] = None,
            deterministic: bool = False) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample actions from the policy.
        
        Args:
            batch_graphs: List of NetworkX graphs or PyTorch Geometric batch
            available_actions: Binary mask for valid actions [batch_size, max_nodes]
            node_features: Optional pre-computed node features
            deterministic: Whether to use deterministic action selection
            
        Returns:
            Tuple of (actions, log_probs, state_values)
            - actions: Sampled actions [batch_size]
            - log_probs: Log probabilities of actions [batch_size]
            - state_values: State values [batch_size, 1]
        """
        # Encode states
        actor_states = self.encode_states(batch_graphs, node_features, for_critic=False)
        critic_states = self.encode_states(batch_graphs, node_features, for_critic=True)
        
        # Sample actions
        actions, log_probs = self.actor.sample_action(
            actor_states, available_actions, deterministic
        )
        
        # Get state values
        state_values = self.critic(critic_states)
        
        return actions, log_probs, state_values
    
    def evaluate(self, 
                batch_graphs: Union[List[nx.Graph], Batch],
                actions: torch.Tensor,
                available_actions: Optional[torch.Tensor] = None,
                node_features: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluate state-action pairs for PPO updates.
        
        Args:
            batch_graphs: List of NetworkX graphs or PyTorch Geometric batch
            actions: Actions to evaluate [batch_size]
            available_actions: Binary mask for valid actions [batch_size, max_nodes]
            node_features: Optional pre-computed node features
            
        Returns:
            Tuple of (log_probs, state_values, entropy)
            - log_probs: Log probabilities of actions [batch_size]
            - state_values: State values [batch_size, 1]
            - entropy: Policy entropy [batch_size]
        """
        # Encode states
        actor_states = self.encode_states(batch_graphs, node_features, for_critic=False)
        critic_states = self.encode_states(batch_graphs, node_features, for_critic=True)
        
        # Evaluate actions
        log_probs, entropy = self.actor.evaluate_actions(
            actor_states, actions, available_actions
        )
        
        # Get state values
        state_values = self.critic(critic_states)
        
        return log_probs, state_values, entropy
    
    def get_action_probs(self, 
                        batch_graphs: Union[List[nx.Graph], Batch],
                        available_actions: Optional[torch.Tensor] = None,
                        node_features: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Get action probabilities for given states.
        
        Args:
            batch_graphs: List of NetworkX graphs or PyTorch Geometric batch
            available_actions: Binary mask for valid actions [batch_size, max_nodes]
            node_features: Optional pre-computed node features
            
        Returns:
            action_probs: Action probabilities [batch_size, max_nodes]
        """
        # Encode states
        actor_states = self.encode_states(batch_graphs, node_features, for_critic=False)
        
        # Get action probabilities
        action_probs = self.actor.get_action_probs(actor_states, available_actions)
        
        return action_probs
    
    def get_parameters_for_optimizer(self) -> Dict[str, List[torch.nn.Parameter]]:
        """
        Get parameters grouped for separate optimizers.
        
        Returns:
            Dictionary with 'actor' and 'critic' parameter groups
        """
        actor_params = list(self.actor.parameters())
        critic_params = list(self.critic.parameters())
        
        # Add encoder parameters
        if self.shared_encoder:
            # Shared encoder parameters go to both
            encoder_params = list(self.graph_encoder.parameters())
            actor_params.extend(encoder_params)
            critic_params.extend(encoder_params)
        else:
            # Separate encoders
            actor_params.extend(list(self.graph_encoder.parameters()))
            if self.critic_encoder is not None:
                critic_params.extend(list(self.critic_encoder.parameters()))
        
        # Add state processor parameters to both
        state_processor_params = list(self.state_processor.parameters())
        actor_params.extend(state_processor_params)
        critic_params.extend(state_processor_params)
        
        return {
            'actor': actor_params,
            'critic': critic_params
        }