# PPO Network Dismantling Design Document

## Overview

This design document outlines the architecture and implementation strategy for a PyTorch-based Proximal Policy Optimization (PPO) network dismantling system. The design leverages insights from the existing DQN-based FINDER implementation while incorporating modern PPO techniques and the architectural patterns observed in the PPO-BiHyb reference implementation.

The system will be implemented in the `AAA-GDPPO` directory and will provide a complete alternative to the existing DQN approach, offering potentially superior performance through policy gradient methods and better exploration strategies.

## Architecture

### High-Level System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    PPO Network Dismantling System               │
├─────────────────────────────────────────────────────────────────┤
│  Training Pipeline          │  Evaluation Pipeline              │
│  ┌─────────────────────┐   │  ┌─────────────────────────────┐   │
│  │ Synthetic Data Gen  │   │  │ Real Network Loader         │   │
│  │ - BA, ER, PL, SW    │   │  │ - EdgeList, GML, GraphML    │   │
│  └─────────────────────┘   │  └─────────────────────────────┘   │
│           │                │                │                   │
│  ┌─────────────────────┐   │  ┌─────────────────────────────┐   │
│  │ PPO Training Engine │   │  │ Evaluation Engine           │   │
│  │ - Actor-Critic      │   │  │ - Performance Metrics      │   │
│  │ - Experience Buffer │   │  │ - Baseline Comparison      │   │
│  │ - Policy Updates    │   │  │ - Statistical Analysis     │   │
│  └─────────────────────┘   │  └─────────────────────────────┘   │
├─────────────────────────────────────────────────────────────────┤
│                    Core Model Architecture                      │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │                Actor-Critic Network                     │   │
│  │  ┌─────────────────┐  ┌─────────────────┐              │   │
│  │  │ Graph Encoder   │  │ Graph Encoder   │              │   │
│  │  │ (Shared)        │  │ (Shared)        │              │   │
│  │  └─────────────────┘  └─────────────────┘              │   │
│  │           │                     │                       │   │
│  │  ┌─────────────────┐  ┌─────────────────┐              │   │
│  │  │ Actor Network   │  │ Critic Network  │              │   │
│  │  │ (Policy)        │  │ (Value)         │              │   │
│  │  └─────────────────┘  └─────────────────┘              │   │
│  └─────────────────────────────────────────────────────────┘   │
├─────────────────────────────────────────────────────────────────┤
│                    Environment Interface                        │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │ Network Dismantling Environment                         │   │
│  │ - State: Graph + Dismantling History                    │   │
│  │ - Action: Node Selection                                │   │
│  │ - Reward: Fragmentation Improvement                     │   │
│  │ - Done: Sufficient Fragmentation or Max Steps          │   │
│  └─────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

### Core Model Architecture

#### Graph Encoder Module

The graph encoder will be based on the existing `GraphEncoder` class from `GraphDQN_modules.py` but adapted for PyTorch and PPO requirements:

```python
class GraphEncoder(nn.Module):
    """
    Multi-architecture graph neural network encoder supporting:
    - GraphSage: For large-scale graphs with neighbor sampling
    - GIN: For expressive graph isomorphism networks  
    - S2V: For structure2vec with full neighborhood aggregation
    """
    
    def __init__(self, 
                 encoder_type: str,  # 'graphsage', 'gin', 's2v'
                 node_feature_dim: int,
                 embedding_dim: int,
                 num_layers: int = 3,
                 batch_norm: bool = True):
        
    def forward(self, 
                batch_graphs: List[nx.Graph], 
                node_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            node_embeddings: [total_nodes, embedding_dim]
            graph_embeddings: [batch_size, embedding_dim]
        """
```

#### Actor-Critic Architecture

Following the pattern from `dag_ppo_bihyb_model.py`, the Actor-Critic will have separate networks:

```python
class ActorCritic(nn.Module):
    """
    Combined Actor-Critic network for PPO-based network dismantling
    """
    
    def __init__(self,
                 graph_encoder: GraphEncoder,
                 state_dim: int,
                 action_dim: int,
                 hidden_dim: int = 256):
        
        self.graph_encoder = graph_encoder
        self.actor = ActorNetwork(state_dim, action_dim, hidden_dim)
        self.critic = CriticNetwork(state_dim, hidden_dim)
    
    def forward(self, states, available_actions=None):
        """
        Returns:
            action_probs: [batch_size, max_nodes] 
            state_values: [batch_size, 1]
        """
        
    def act(self, states, available_actions=None, deterministic=False):
        """Sample actions from policy"""
        
    def evaluate(self, states, actions, available_actions=None):
        """Evaluate state-action pairs for PPO updates"""
```

#### Actor Network Design

```python
class ActorNetwork(nn.Module):
    """
    Policy network that outputs action probabilities for node selection
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int):
        self.fc_layers = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)
        )
        
    def forward(self, state_embeddings, available_actions=None):
        """
        Args:
            state_embeddings: [batch_size, state_dim]
            available_actions: [batch_size, max_nodes] mask
        Returns:
            action_logits: [batch_size, max_nodes]
        """
```

#### Critic Network Design

```python
class CriticNetwork(nn.Module):
    """
    Value network that estimates state values for advantage calculation
    """
    
    def __init__(self, state_dim: int, hidden_dim: int):
        self.fc_layers = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        
    def forward(self, state_embeddings):
        """
        Args:
            state_embeddings: [batch_size, state_dim]
        Returns:
            state_values: [batch_size, 1]
        """
```

## Components and Interfaces

### PPO Training Engine

The core PPO training engine will implement the complete PPO algorithm:

```python
class PPOTrainer:
    """
    Main PPO training engine implementing:
    - Experience collection from parallel environments
    - Advantage estimation using GAE
    - Policy and value network updates with clipping
    - Entropy regularization for exploration
    """
    
    def __init__(self,
                 actor_critic: ActorCritic,
                 lr_actor: float = 3e-4,
                 lr_critic: float = 1e-3,
                 gamma: float = 0.99,
                 gae_lambda: float = 0.95,
                 clip_ratio: float = 0.2,
                 entropy_coef: float = 0.01,
                 value_coef: float = 0.5,
                 max_grad_norm: float = 0.5):
        
    def collect_experience(self, 
                          envs: List[NetworkDismantlingEnv], 
                          num_steps: int) -> ExperienceBuffer:
        """Collect experience from parallel environments"""
        
    def compute_advantages(self, 
                          rewards: torch.Tensor, 
                          values: torch.Tensor, 
                          dones: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute GAE advantages and returns"""
        
    def update_policy(self, experience: ExperienceBuffer, num_epochs: int = 4):
        """Perform PPO policy updates with clipping"""
```

### Network Dismantling Environment

The environment interface will follow the OpenAI Gym standard:

```python
class NetworkDismantlingEnv:
    """
    Network dismantling environment implementing the sequential decision process
    """
    
    def __init__(self, 
                 graph_generator: GraphGenerator,
                 max_steps: int = None,
                 reward_type: str = 'robustness'):
        
    def reset(self) -> Dict[str, Any]:
        """Reset environment with new graph"""
        
    def step(self, action: int) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """
        Execute action (remove node) and return:
        - next_state: Updated graph and dismantling history
        - reward: Fragmentation improvement
        - done: Episode termination condition
        - info: Additional metrics and debugging info
        """
        
    def get_available_actions(self) -> List[int]:
        """Return list of valid node indices for removal"""
        
    def calculate_reward(self, prev_lcc_size: int, curr_lcc_size: int) -> float:
        """Calculate reward based on largest connected component reduction"""
```

### Graph Data Processing

#### Graph Generator

```python
class GraphGenerator:
    """
    Synthetic graph generation for training data
    """
    
    def __init__(self, graph_types: List[str] = ['BA', 'ER', 'PL', 'SW']):
        
    def generate_batch(self, 
                      batch_size: int, 
                      node_range: Tuple[int, int] = (30, 120)) -> List[nx.Graph]:
        """Generate batch of synthetic graphs"""
        
    def generate_barabasi_albert(self, n: int, m: int) -> nx.Graph:
        """Generate BA graph with n nodes and m edges per new node"""
        
    def generate_erdos_renyi(self, n: int, p: float) -> nx.Graph:
        """Generate ER graph with n nodes and edge probability p"""
```

#### Graph Preprocessor

```python
class GraphPreprocessor:
    """
    Graph preprocessing for model input
    """
    
    def __init__(self):
        
    def preprocess_graph(self, graph: nx.Graph) -> Tuple[nx.Graph, Dict[str, Any]]:
        """
        Preprocess graph for model input:
        - Ensure consecutive node numbering starting from 0
        - Remove self-loops and multi-edges
        - Extract graph features and statistics
        """
        
    def extract_node_features(self, graph: nx.Graph) -> torch.Tensor:
        """Extract node-level features (degree, centrality, etc.)"""
        
    def extract_graph_features(self, graph: nx.Graph) -> torch.Tensor:
        """Extract graph-level features (density, clustering, etc.)"""
```

### Experience Buffer and Memory Management

```python
class ExperienceBuffer:
    """
    Buffer for storing and managing PPO experience data
    """
    
    def __init__(self, buffer_size: int, state_dim: int, action_dim: int):
        
    def store(self, 
              states: torch.Tensor,
              actions: torch.Tensor, 
              rewards: torch.Tensor,
              values: torch.Tensor,
              log_probs: torch.Tensor,
              dones: torch.Tensor):
        """Store experience tuple"""
        
    def get_batch(self, batch_size: int) -> Dict[str, torch.Tensor]:
        """Sample batch for training"""
        
    def clear(self):
        """Clear buffer after policy update"""
```

## Data Models

### State Representation

The state will be represented as a combination of graph structure and dismantling history:

```python
@dataclass
class DismantlingState:
    """
    Complete state representation for network dismantling
    """
    graph: nx.Graph                    # Current graph structure
    removed_nodes: List[int]           # History of removed nodes
    step_count: int                    # Current step in episode
    lcc_size: int                     # Current largest connected component size
    node_embeddings: torch.Tensor     # GNN node embeddings [num_nodes, embed_dim]
    graph_embedding: torch.Tensor     # Graph-level embedding [embed_dim]
    available_actions: List[int]       # Valid nodes for removal
    
    def to_tensor(self) -> torch.Tensor:
        """Convert state to tensor representation for neural networks"""
        
    @classmethod
    def from_graph(cls, graph: nx.Graph, encoder: GraphEncoder) -> 'DismantlingState':
        """Create initial state from graph"""
```

### Action Space

```python
class ActionSpace:
    """
    Discrete action space for node selection
    """
    
    def __init__(self, max_nodes: int):
        self.n = max_nodes  # Maximum number of nodes across all graphs
        
    def sample(self, available_actions: List[int]) -> int:
        """Sample random valid action"""
        
    def contains(self, action: int, available_actions: List[int]) -> bool:
        """Check if action is valid"""
```

### Reward Structure

```python
class RewardCalculator:
    """
    Flexible reward calculation for different dismantling objectives
    """
    
    def __init__(self, reward_type: str = 'robustness'):
        self.reward_type = reward_type
        
    def calculate_reward(self, 
                        prev_state: DismantlingState, 
                        action: int, 
                        next_state: DismantlingState) -> float:
        """
        Calculate reward based on dismantling progress:
        - robustness: Reduction in largest connected component
        - efficiency: Reward per node removed
        - fragmentation: Number of components increase
        """
```

## Error Handling

### Training Error Recovery

```python
class TrainingErrorHandler:
    """
    Comprehensive error handling for training pipeline
    """
    
    def handle_graph_generation_error(self, error: Exception) -> nx.Graph:
        """Fallback graph generation when primary method fails"""
        
    def handle_model_forward_error(self, error: Exception, batch_data: Dict) -> Dict:
        """Recovery strategies for model forward pass failures"""
        
    def handle_environment_error(self, error: Exception, env_id: int) -> bool:
        """Environment reset and recovery procedures"""
        
    def checkpoint_recovery(self, checkpoint_path: str) -> bool:
        """Load from checkpoint when training is interrupted"""
```

### Validation and Constraints

```python
class ModelValidator:
    """
    Validation for model inputs and outputs
    """
    
    def validate_graph_batch(self, graphs: List[nx.Graph]) -> bool:
        """Ensure graphs meet model requirements"""
        
    def validate_action_probabilities(self, probs: torch.Tensor, available_actions: torch.Tensor) -> bool:
        """Validate policy output probabilities"""
        
    def validate_training_config(self, config: Dict[str, Any]) -> List[str]:
        """Validate training configuration parameters"""
```

## Testing Strategy

### Unit Testing Framework

```python
# test_graph_encoder.py
class TestGraphEncoder(unittest.TestCase):
    """Test graph neural network encoders"""
    
    def test_graphsage_forward_pass(self):
        """Test GraphSage encoder with various graph sizes"""
        
    def test_gin_batch_processing(self):
        """Test GIN encoder with batched graphs"""
        
    def test_s2v_embedding_dimensions(self):
        """Test S2V encoder output dimensions"""

# test_ppo_trainer.py  
class TestPPOTrainer(unittest.TestCase):
    """Test PPO training components"""
    
    def test_advantage_calculation(self):
        """Test GAE advantage computation"""
        
    def test_policy_update_clipping(self):
        """Test PPO clipping mechanism"""
        
    def test_experience_collection(self):
        """Test parallel environment experience collection"""

# test_environment.py
class TestNetworkDismantlingEnv(unittest.TestCase):
    """Test environment interface"""
    
    def test_action_masking(self):
        """Test valid action generation and masking"""
        
    def test_reward_calculation(self):
        """Test reward computation for various scenarios"""
        
    def test_episode_termination(self):
        """Test episode ending conditions"""
```

### Integration Testing

```python
class TestEndToEndTraining(unittest.TestCase):
    """Integration tests for complete training pipeline"""
    
    def test_synthetic_training_loop(self):
        """Test complete training on synthetic graphs"""
        
    def test_real_network_evaluation(self):
        """Test evaluation pipeline on real networks"""
        
    def test_baseline_comparison(self):
        """Test comparison with heuristic baselines"""
```

### Performance Testing

```python
class TestPerformanceBenchmarks(unittest.TestCase):
    """Performance and scalability tests"""
    
    def test_large_graph_processing(self):
        """Test performance on graphs with 1000+ nodes"""
        
    def test_batch_processing_efficiency(self):
        """Test batching efficiency with various batch sizes"""
        
    def test_memory_usage_monitoring(self):
        """Monitor memory usage during training"""
```

## Implementation Phases

### Phase 1: Core Architecture (Weeks 1-2)
- Implement graph encoder modules (GraphSage, GIN, S2V)
- Create Actor-Critic network architecture
- Develop basic environment interface
- Set up project structure and configuration system

### Phase 2: PPO Training Engine (Weeks 3-4)
- Implement PPO trainer with experience collection
- Add GAE advantage calculation
- Implement policy update with clipping
- Create experience buffer and memory management

### Phase 3: Data Pipeline (Weeks 5-6)
- Implement synthetic graph generation
- Create graph preprocessing pipeline
- Add real network loading and preprocessing
- Implement parallel environment management

### Phase 4: Evaluation and Baselines (Weeks 7-8)
- Implement evaluation pipeline for real networks
- Add baseline method implementations (HDA, HBA, etc.)
- Create performance comparison and statistical analysis
- Add comprehensive logging and monitoring

### Phase 5: Testing and Optimization (Weeks 9-10)
- Comprehensive unit and integration testing
- Performance optimization and profiling
- Documentation and example scripts
- Final validation against DQN baseline

This design provides a comprehensive foundation for implementing a state-of-the-art PPO-based network dismantling system that leverages the strengths of both the existing FINDER implementation and modern reinforcement learning techniques.