# PPO Network Dismantling Requirements Document

## Introduction

This specification outlines the requirements for implementing a Proximal Policy Optimization (PPO) based network dismantling method using PyTorch. The implementation will be based on the existing DQN-based FINDER method but will leverage PPO's advantages in policy gradient methods for better exploration and more stable training in the network dismantling domain.

The new implementation will be located in `AAA-GDPPO` directory and will serve as an alternative to the existing DQN-based approach, potentially offering improved performance through better policy learning and exploration strategies.

## Requirements

### Requirement 1: Core PPO Architecture Implementation

**User Story:** As a researcher, I want a complete PPO-based network dismantling system, so that I can leverage policy gradient methods for more effective network dismantling strategies.

#### Acceptance Criteria

1. WHEN implementing the core architecture THEN the system SHALL include an Actor-Critic network with separate policy and value networks
2. WHEN designing the architecture THEN the system SHALL support graph neural network encoders (GraphSage, GIN, S2V) similar to the existing DQN implementation
3. WHEN implementing the policy network THEN the system SHALL output action probabilities for node selection in network dismantling
4. WHEN implementing the value network THEN the system SHALL estimate state values for advantage calculation
5. WHEN processing graphs THEN the system SHALL handle variable-sized graphs through batch processing similar to the existing FINDER implementation

### Requirement 2: Graph Neural Network Integration

**User Story:** As a researcher, I want the PPO system to leverage advanced graph neural networks, so that it can effectively learn graph representations for dismantling decisions.

#### Acceptance Criteria

1. WHEN encoding graphs THEN the system SHALL support GraphSage encoder for large-scale graphs with sampling
2. WHEN encoding graphs THEN the system SHALL support GIN encoder for expressive graph representations
3. WHEN encoding graphs THEN the system SHALL support Structure2Vec (S2V) encoder for smaller graphs with full neighborhood aggregation
4. WHEN processing node features THEN the system SHALL handle both structural features and learned embeddings
5. WHEN generating graph embeddings THEN the system SHALL produce both node-level and graph-level representations
6. WHEN handling batches THEN the system SHALL support variable-sized graphs within the same batch

### Requirement 3: PPO Training Algorithm Implementation

**User Story:** As a researcher, I want a robust PPO training implementation, so that the model can learn effective dismantling policies through stable policy gradient updates.

#### Acceptance Criteria

1. WHEN training the model THEN the system SHALL implement PPO clipping mechanism to prevent large policy updates
2. WHEN calculating advantages THEN the system SHALL use Generalized Advantage Estimation (GAE) for variance reduction
3. WHEN updating policies THEN the system SHALL perform multiple epochs of minibatch updates per data collection phase
4. WHEN collecting experience THEN the system SHALL use parallel environments for efficient data collection
5. WHEN optimizing THEN the system SHALL separate optimizers for actor and critic networks with different learning rates
6. WHEN training THEN the system SHALL implement entropy regularization to encourage exploration

### Requirement 4: Environment and Reward System

**User Story:** As a researcher, I want a proper environment interface and reward system, so that the PPO agent can learn effective dismantling strategies through meaningful feedback.

#### Acceptance Criteria

1. WHEN defining the environment THEN the system SHALL represent network dismantling as a sequential decision process
2. WHEN calculating rewards THEN the system SHALL provide immediate rewards based on network fragmentation improvement
3. WHEN determining episode termination THEN the system SHALL end episodes when the network is sufficiently fragmented or maximum steps reached
4. WHEN representing states THEN the system SHALL include current graph structure and dismantling history
5. WHEN defining actions THEN the system SHALL represent node selection as discrete actions with masking for invalid nodes
6. WHEN providing feedback THEN the system SHALL calculate robustness metrics (largest connected component size) as primary reward signal

### Requirement 5: Synthetic Data Generation and Training

**User Story:** As a researcher, I want automated synthetic data generation during training, so that the model can learn from diverse graph structures without manual dataset preparation.

#### Acceptance Criteria

1. WHEN generating training data THEN the system SHALL create Barabási-Albert (BA) graphs with configurable parameters
2. WHEN generating training data THEN the system SHALL create Erdős-Rényi (ER) graphs with configurable parameters  
3. WHEN generating training data THEN the system SHALL create Power-Law (PL) and Small-World (SW) graphs for diversity
4. WHEN training THEN the system SHALL generate new graphs periodically to prevent overfitting
5. WHEN configuring generation THEN the system SHALL support variable graph sizes within specified ranges
6. WHEN managing datasets THEN the system SHALL maintain separate training and validation graph sets

### Requirement 6: Real-World Network Evaluation

**User Story:** As a researcher, I want to evaluate the trained PPO model on real-world networks, so that I can assess its practical performance and compare it with existing methods.

#### Acceptance Criteria

1. WHEN evaluating on real networks THEN the system SHALL load graphs from standard formats (edge lists, GML, GraphML)
2. WHEN processing real graphs THEN the system SHALL handle preprocessing (node relabeling, component extraction)
3. WHEN generating solutions THEN the system SHALL output dismantling sequences and final robustness metrics
4. WHEN comparing performance THEN the system SHALL evaluate against baseline methods (HDA, HBA, HCA, HPRA)
5. WHEN measuring performance THEN the system SHALL calculate robustness, efficiency, and computational time metrics
6. WHEN saving results THEN the system SHALL export solutions and detailed performance statistics

### Requirement 7: Model Architecture Flexibility

**User Story:** As a researcher, I want configurable model architectures, so that I can experiment with different network designs and hyperparameters for optimal performance.

#### Acceptance Criteria

1. WHEN configuring the model THEN the system SHALL support different GNN layer counts and hidden dimensions
2. WHEN setting up training THEN the system SHALL allow configuration of PPO hyperparameters (clip ratio, learning rates, batch sizes)
3. WHEN designing networks THEN the system SHALL support different activation functions and normalization schemes
4. WHEN initializing THEN the system SHALL provide multiple weight initialization strategies
5. WHEN training THEN the system SHALL support different optimization algorithms (Adam, RMSprop, SGD)
6. WHEN configuring THEN the system SHALL use JSON/YAML configuration files for reproducible experiments

### Requirement 8: Performance Monitoring and Logging

**User Story:** As a researcher, I want comprehensive monitoring and logging capabilities, so that I can track training progress and debug issues effectively.

#### Acceptance Criteria

1. WHEN training THEN the system SHALL log training metrics (policy loss, value loss, entropy, rewards)
2. WHEN evaluating THEN the system SHALL track validation performance on held-out synthetic graphs
3. WHEN monitoring THEN the system SHALL provide real-time visualization of training curves
4. WHEN debugging THEN the system SHALL log gradient norms and policy update statistics
5. WHEN saving THEN the system SHALL checkpoint models at regular intervals with resumption capability
6. WHEN analyzing THEN the system SHALL export detailed logs for post-training analysis

### Requirement 9: Baseline Integration and Comparison

**User Story:** As a researcher, I want integrated baseline methods and comparison tools, so that I can evaluate the PPO approach against established network dismantling algorithms.

#### Acceptance Criteria

1. WHEN comparing THEN the system SHALL implement heuristic baselines (Highest Degree Attack, Betweenness Attack)
2. WHEN benchmarking THEN the system SHALL include the existing DQN-based FINDER method for comparison
3. WHEN evaluating THEN the system SHALL provide statistical significance testing for performance differences
4. WHEN reporting THEN the system SHALL generate comparative performance tables and visualizations
5. WHEN analyzing THEN the system SHALL compute efficiency metrics (nodes removed vs. fragmentation achieved)
6. WHEN documenting THEN the system SHALL export detailed comparison reports with confidence intervals

### Requirement 10: Code Quality and Documentation

**User Story:** As a developer, I want well-structured, documented code, so that the implementation is maintainable, extensible, and reproducible.

#### Acceptance Criteria

1. WHEN implementing THEN the system SHALL follow PyTorch best practices and coding standards
2. WHEN documenting THEN the system SHALL include comprehensive docstrings for all classes and methods
3. WHEN structuring THEN the system SHALL organize code into logical modules (models, training, evaluation, utils)
4. WHEN testing THEN the system SHALL include unit tests for core functionality
5. WHEN configuring THEN the system SHALL provide example configuration files and usage scripts
6. WHEN distributing THEN the system SHALL include requirements.txt and setup instructions for reproducibility