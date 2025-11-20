"""
Real-time training visualization and monitoring for AAA-GDPPO.

This module provides real-time visualization capabilities including:
- Live training progress plots
- Performance monitoring dashboards
- Network dismantling sequence visualization
- Comparative analysis tools
"""

import time
import threading
from typing import Dict, Any, List, Optional, Tuple
from collections import deque
import logging

try:
    import numpy as np
    import matplotlib.pyplot as plt
    import matplotlib.animation as animation
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    import seaborn as sns
    PLOTTING_AVAILABLE = True
except ImportError:
    PLOTTING_AVAILABLE = False
    plt = None
    animation = None
    sns = None

try:
    import networkx as nx
    NETWORKX_AVAILABLE = True
except ImportError:
    NETWORKX_AVAILABLE = False
    nx = None

try:
    import tkinter as tk
    from tkinter import ttk
    GUI_AVAILABLE = True
except ImportError:
    GUI_AVAILABLE = False
    tk = None
    ttk = None

try:
    from ..utils.logger import TrainingMetrics, EvaluationMetrics
except ImportError:
    # Fallback for direct execution
    import sys
    import os
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    try:
        from utils.logger import TrainingMetrics, EvaluationMetrics
    except ImportError:
        TrainingMetrics = None
        EvaluationMetrics = None


class RealTimeVisualizer:
    """
    Real-time visualization system for training progress.
    
    Provides live updating plots and monitoring capabilities
    during training.
    """
    
    def __init__(self,
                 update_interval: float = 1.0,
                 max_points: int = 1000,
                 figsize: Tuple[int, int] = (12, 8)):
        """
        Initialize RealTimeVisualizer.
        
        Args:
            update_interval: Update interval in seconds
            max_points: Maximum number of points to display
            figsize: Figure size for plots
        """
        if not PLOTTING_AVAILABLE:
            raise RuntimeError("Matplotlib not available for visualization")
        
        self.update_interval = update_interval
        self.max_points = max_points
        self.figsize = figsize
        
        # Data storage
        self.training_data = {
            'episodes': deque(maxlen=max_points),
            'rewards': deque(maxlen=max_points),
            'policy_losses': deque(maxlen=max_points),
            'value_losses': deque(maxlen=max_points),
            'entropies': deque(maxlen=max_points),
            'episode_lengths': deque(maxlen=max_points),
            'learning_rates': deque(maxlen=max_points)
        }
        
        self.evaluation_data = {
            'episodes': deque(maxlen=max_points),
            'robustness': deque(maxlen=max_points),
            'efficiency': deque(maxlen=max_points),
            'computation_time': deque(maxlen=max_points)
        }
        
        # Visualization state
        self.fig = None
        self.axes = None
        self.lines = {}
        self.animation = None
        self.is_running = False
        
        # Thread safety
        self.data_lock = threading.Lock()
        
        # Setup plotting style
        if sns:
            sns.set_style("whitegrid")
        plt.style.use('seaborn-v0_8' if hasattr(plt.style, 'seaborn-v0_8') else 'default')
    
    def start_visualization(self):
        """Start real-time visualization."""
        if self.is_running:
            return
        
        self.is_running = True
        
        # Create figure and subplots
        self.fig, self.axes = plt.subplots(2, 3, figsize=self.figsize)
        self.fig.suptitle('Real-Time Training Progress', fontsize=16)
        
        # Initialize plots
        self._initialize_plots()
        
        # Start animation
        self.animation = animation.FuncAnimation(
            self.fig, self._update_plots, interval=int(self.update_interval * 1000),
            blit=False, cache_frame_data=False
        )
        
        plt.tight_layout()
        plt.show(block=False)
    
    def stop_visualization(self):
        """Stop real-time visualization."""
        self.is_running = False
        if self.animation:
            self.animation.event_source.stop()
        if self.fig:
            plt.close(self.fig)
    
    def add_training_metrics(self, metrics: TrainingMetrics):
        """
        Add training metrics for visualization.
        
        Args:
            metrics: Training metrics to add
        """
        with self.data_lock:
            self.training_data['episodes'].append(metrics.episode)
            self.training_data['rewards'].append(metrics.total_reward)
            self.training_data['policy_losses'].append(metrics.policy_loss)
            self.training_data['value_losses'].append(metrics.value_loss)
            self.training_data['entropies'].append(metrics.entropy)
            self.training_data['episode_lengths'].append(metrics.episode_length)
            self.training_data['learning_rates'].append(metrics.learning_rate)
    
    def add_evaluation_metrics(self, metrics: EvaluationMetrics):
        """
        Add evaluation metrics for visualization.
        
        Args:
            metrics: Evaluation metrics to add
        """
        with self.data_lock:
            self.evaluation_data['episodes'].append(metrics.episode)
            self.evaluation_data['robustness'].append(metrics.robustness)
            self.evaluation_data['efficiency'].append(metrics.efficiency)
            self.evaluation_data['computation_time'].append(metrics.computational_time)
    
    def _initialize_plots(self):
        """Initialize all subplot components."""
        # Rewards plot
        self.axes[0, 0].set_title('Episode Rewards')
        self.axes[0, 0].set_xlabel('Episode')
        self.axes[0, 0].set_ylabel('Reward')
        self.axes[0, 0].grid(True, alpha=0.3)
        self.lines['rewards'], = self.axes[0, 0].plot([], [], 'b-', alpha=0.7)
        
        # Policy loss plot
        self.axes[0, 1].set_title('Policy Loss')
        self.axes[0, 1].set_xlabel('Episode')
        self.axes[0, 1].set_ylabel('Loss')
        self.axes[0, 1].grid(True, alpha=0.3)
        self.lines['policy_loss'], = self.axes[0, 1].plot([], [], 'r-', alpha=0.7)
        
        # Value loss plot
        self.axes[0, 2].set_title('Value Loss')
        self.axes[0, 2].set_xlabel('Episode')
        self.axes[0, 2].set_ylabel('Loss')
        self.axes[0, 2].grid(True, alpha=0.3)
        self.lines['value_loss'], = self.axes[0, 2].plot([], [], 'g-', alpha=0.7)
        
        # Entropy plot
        self.axes[1, 0].set_title('Policy Entropy')
        self.axes[1, 0].set_xlabel('Episode')
        self.axes[1, 0].set_ylabel('Entropy')
        self.axes[1, 0].grid(True, alpha=0.3)
        self.lines['entropy'], = self.axes[1, 0].plot([], [], 'm-', alpha=0.7)
        
        # Episode length plot
        self.axes[1, 1].set_title('Episode Lengths')
        self.axes[1, 1].set_xlabel('Episode')
        self.axes[1, 1].set_ylabel('Length')
        self.axes[1, 1].grid(True, alpha=0.3)
        self.lines['episode_length'], = self.axes[1, 1].plot([], [], 'c-', alpha=0.7)
        
        # Learning rate plot
        self.axes[1, 2].set_title('Learning Rate')
        self.axes[1, 2].set_xlabel('Episode')
        self.axes[1, 2].set_ylabel('LR')
        self.axes[1, 2].grid(True, alpha=0.3)
        self.lines['learning_rate'], = self.axes[1, 2].plot([], [], 'orange', alpha=0.7)
    
    def _update_plots(self, frame):
        """Update all plots with current data."""
        if not self.is_running:
            return
        
        with self.data_lock:
            # Update training plots
            if len(self.training_data['episodes']) > 0:
                episodes = list(self.training_data['episodes'])
                
                # Update rewards
                rewards = list(self.training_data['rewards'])
                self.lines['rewards'].set_data(episodes, rewards)
                self.axes[0, 0].relim()
                self.axes[0, 0].autoscale_view()
                
                # Update policy loss
                policy_losses = list(self.training_data['policy_losses'])
                self.lines['policy_loss'].set_data(episodes, policy_losses)
                self.axes[0, 1].relim()
                self.axes[0, 1].autoscale_view()
                
                # Update value loss
                value_losses = list(self.training_data['value_losses'])
                self.lines['value_loss'].set_data(episodes, value_losses)
                self.axes[0, 2].relim()
                self.axes[0, 2].autoscale_view()
                
                # Update entropy
                entropies = list(self.training_data['entropies'])
                self.lines['entropy'].set_data(episodes, entropies)
                self.axes[1, 0].relim()
                self.axes[1, 0].autoscale_view()
                
                # Update episode lengths
                episode_lengths = list(self.training_data['episode_lengths'])
                self.lines['episode_length'].set_data(episodes, episode_lengths)
                self.axes[1, 1].relim()
                self.axes[1, 1].autoscale_view()
                
                # Update learning rate
                learning_rates = list(self.training_data['learning_rates'])
                self.lines['learning_rate'].set_data(episodes, learning_rates)
                self.axes[1, 2].relim()
                self.axes[1, 2].autoscale_view()
        
        return list(self.lines.values())


class NetworkDismantlingVisualizer:
    """
    Visualizer for network dismantling sequences.
    
    Shows the step-by-step dismantling process and
    network fragmentation evolution.
    """
    
    def __init__(self, figsize: Tuple[int, int] = (10, 8)):
        """
        Initialize NetworkDismantlingVisualizer.
        
        Args:
            figsize: Figure size for network plots
        """
        if not NETWORKX_AVAILABLE or not PLOTTING_AVAILABLE:
            raise RuntimeError("NetworkX and Matplotlib required for network visualization")
        
        self.figsize = figsize
        self.fig = None
        self.ax = None
    
    def visualize_dismantling_sequence(self,
                                     initial_graph: nx.Graph,
                                     dismantling_sequence: List[int],
                                     save_path: Optional[str] = None,
                                     show_animation: bool = False):
        """
        Visualize the complete dismantling sequence.
        
        Args:
            initial_graph: Initial network graph
            dismantling_sequence: Sequence of nodes to remove
            save_path: Path to save visualization
            show_animation: Whether to show animated sequence
        """
        if show_animation:
            self._animate_dismantling(initial_graph, dismantling_sequence, save_path)
        else:
            self._static_dismantling_visualization(initial_graph, dismantling_sequence, save_path)
    
    def _static_dismantling_visualization(self,
                                        initial_graph: nx.Graph,
                                        dismantling_sequence: List[int],
                                        save_path: Optional[str] = None):
        """Create static visualization of dismantling process."""
        # Create subplots for different stages
        n_stages = min(6, len(dismantling_sequence) + 1)  # Show up to 6 stages
        cols = 3
        rows = (n_stages + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
        if rows == 1:
            axes = axes.reshape(1, -1)
        
        # Calculate layout once for consistency
        pos = nx.spring_layout(initial_graph, seed=42)
        
        # Show initial graph
        current_graph = initial_graph.copy()
        self._plot_graph_state(current_graph, pos, axes[0, 0], "Initial Graph", [])
        
        # Show dismantling stages
        removed_nodes = []
        stage_indices = np.linspace(0, len(dismantling_sequence) - 1, n_stages - 1, dtype=int)
        
        for i, stage_idx in enumerate(stage_indices):
            # Remove nodes up to this stage
            while len(removed_nodes) <= stage_idx:
                node_to_remove = dismantling_sequence[len(removed_nodes)]
                if node_to_remove in current_graph:
                    current_graph.remove_node(node_to_remove)
                removed_nodes.append(node_to_remove)
            
            # Plot current state
            row = (i + 1) // cols
            col = (i + 1) % cols
            
            if row < rows and col < cols:
                title = f"After removing {len(removed_nodes)} nodes"
                self._plot_graph_state(current_graph, pos, axes[row, col], title, removed_nodes)
        
        # Hide unused subplots
        for i in range(n_stages, rows * cols):
            row = i // cols
            col = i % cols
            if row < rows and col < cols:
                axes[row, col].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        plt.show()
    
    def _animate_dismantling(self,
                           initial_graph: nx.Graph,
                           dismantling_sequence: List[int],
                           save_path: Optional[str] = None):
        """Create animated visualization of dismantling process."""
        self.fig, self.ax = plt.subplots(figsize=self.figsize)
        
        # Calculate layout
        pos = nx.spring_layout(initial_graph, seed=42)
        
        # Animation data
        current_graph = initial_graph.copy()
        removed_nodes = []
        
        def animate(frame):
            self.ax.clear()
            
            if frame < len(dismantling_sequence):
                # Remove next node
                node_to_remove = dismantling_sequence[frame]
                if node_to_remove in current_graph:
                    current_graph.remove_node(node_to_remove)
                removed_nodes.append(node_to_remove)
            
            # Plot current state
            title = f"Step {frame}: Removed {len(removed_nodes)} nodes"
            self._plot_graph_state(current_graph, pos, self.ax, title, removed_nodes)
        
        # Create animation
        anim = animation.FuncAnimation(
            self.fig, animate, frames=len(dismantling_sequence) + 1,
            interval=500, repeat=True
        )
        
        if save_path:
            anim.save(save_path.replace('.png', '.gif'), writer='pillow', fps=2)
        
        plt.show()
        return anim
    
    def _plot_graph_state(self,
                         graph: nx.Graph,
                         pos: Dict[int, Tuple[float, float]],
                         ax,
                         title: str,
                         removed_nodes: List[int]):
        """Plot current graph state."""
        ax.set_title(title)
        ax.set_aspect('equal')
        
        if len(graph.nodes()) == 0:
            ax.text(0.5, 0.5, 'Graph Completely Dismantled', 
                   ha='center', va='center', transform=ax.transAxes, fontsize=14)
            return
        
        # Filter positions for remaining nodes
        current_pos = {node: pos[node] for node in graph.nodes() if node in pos}
        
        # Draw edges
        nx.draw_networkx_edges(graph, current_pos, ax=ax, alpha=0.5, edge_color='gray')
        
        # Draw nodes
        nx.draw_networkx_nodes(graph, current_pos, ax=ax, 
                              node_color='lightblue', node_size=50)
        
        # Highlight removed node positions
        if removed_nodes:
            removed_pos = {node: pos[node] for node in removed_nodes if node in pos}
            if removed_pos:
                nx.draw_networkx_nodes(removed_pos, removed_pos, ax=ax,
                                     node_color='red', node_size=30, alpha=0.7)
        
        # Add statistics
        lcc_size = len(max(nx.connected_components(graph), key=len)) if graph.nodes() else 0
        num_components = nx.number_connected_components(graph)
        
        stats_text = f"LCC Size: {lcc_size}\nComponents: {num_components}"
        ax.text(0.02, 0.98, stats_text, transform=ax.transAxes, 
               verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        ax.set_xticks([])
        ax.set_yticks([])


class TrainingDashboard:
    """
    GUI dashboard for monitoring training progress.
    
    Provides a comprehensive interface for real-time
    training monitoring and control.
    """
    
    def __init__(self):
        """Initialize TrainingDashboard."""
        if not GUI_AVAILABLE:
            raise RuntimeError("Tkinter not available for GUI dashboard")
        
        self.root = tk.Tk()
        self.root.title("AAA-GDPPO Training Dashboard")
        self.root.geometry("1200x800")
        
        # Data storage
        self.training_metrics = []
        self.evaluation_metrics = []
        
        # GUI components
        self.setup_gui()
        
        # Visualization
        if PLOTTING_AVAILABLE:
            self.visualizer = RealTimeVisualizer()
        else:
            self.visualizer = None
    
    def setup_gui(self):
        """Set up GUI components."""
        # Create main frames
        control_frame = ttk.Frame(self.root)
        control_frame.pack(side=tk.TOP, fill=tk.X, padx=5, pady=5)
        
        stats_frame = ttk.Frame(self.root)
        stats_frame.pack(side=tk.TOP, fill=tk.X, padx=5, pady=5)
        
        plot_frame = ttk.Frame(self.root)
        plot_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Control buttons
        ttk.Button(control_frame, text="Start Visualization", 
                  command=self.start_visualization).pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="Stop Visualization", 
                  command=self.stop_visualization).pack(side=tk.LEFT, padx=5)
        ttk.Button(control_frame, text="Save Plots", 
                  command=self.save_plots).pack(side=tk.LEFT, padx=5)
        
        # Statistics display
        self.stats_text = tk.Text(stats_frame, height=8, width=80)
        self.stats_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        scrollbar = ttk.Scrollbar(stats_frame, orient=tk.VERTICAL, command=self.stats_text.yview)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.stats_text.config(yscrollcommand=scrollbar.set)
        
        # Plot area
        if PLOTTING_AVAILABLE:
            self.plot_canvas = None
    
    def start_visualization(self):
        """Start real-time visualization."""
        if self.visualizer:
            self.visualizer.start_visualization()
    
    def stop_visualization(self):
        """Stop real-time visualization."""
        if self.visualizer:
            self.visualizer.stop_visualization()
    
    def save_plots(self):
        """Save current plots."""
        # Implementation for saving plots
        pass
    
    def update_training_metrics(self, metrics: TrainingMetrics):
        """Update dashboard with new training metrics."""
        self.training_metrics.append(metrics)
        
        if self.visualizer:
            self.visualizer.add_training_metrics(metrics)
        
        self.update_stats_display()
    
    def update_evaluation_metrics(self, metrics: EvaluationMetrics):
        """Update dashboard with new evaluation metrics."""
        self.evaluation_metrics.append(metrics)
        
        if self.visualizer:
            self.visualizer.add_evaluation_metrics(metrics)
        
        self.update_stats_display()
    
    def update_stats_display(self):
        """Update statistics display."""
        stats_text = "=== Training Statistics ===\n"
        
        if self.training_metrics:
            latest = self.training_metrics[-1]
            stats_text += f"Episode: {latest.episode}\n"
            stats_text += f"Step: {latest.step}\n"
            stats_text += f"Reward: {latest.total_reward:.4f}\n"
            stats_text += f"Policy Loss: {latest.policy_loss:.4f}\n"
            stats_text += f"Value Loss: {latest.value_loss:.4f}\n"
            stats_text += f"Entropy: {latest.entropy:.4f}\n"
            stats_text += f"Learning Rate: {latest.learning_rate:.6f}\n"
        
        if self.evaluation_metrics:
            stats_text += "\n=== Evaluation Statistics ===\n"
            latest_eval = self.evaluation_metrics[-1]
            stats_text += f"Robustness: {latest_eval.robustness:.4f}\n"
            stats_text += f"Efficiency: {latest_eval.efficiency:.4f}\n"
            stats_text += f"Computation Time: {latest_eval.computational_time:.2f}s\n"
        
        # Update text widget
        self.stats_text.delete(1.0, tk.END)
        self.stats_text.insert(1.0, stats_text)
    
    def run(self):
        """Run the dashboard."""
        self.root.mainloop()
    
    def close(self):
        """Close the dashboard."""
        if self.visualizer:
            self.visualizer.stop_visualization()
        self.root.destroy()


def create_visualization_suite(experiment_name: str = "AAA-GDPPO") -> Dict[str, Any]:
    """
    Create a complete visualization suite.
    
    Args:
        experiment_name: Name of the experiment
        
    Returns:
        Dictionary containing visualization components
    """
    suite = {}
    
    if PLOTTING_AVAILABLE:
        suite['realtime_visualizer'] = RealTimeVisualizer()
        
        if NETWORKX_AVAILABLE:
            suite['network_visualizer'] = NetworkDismantlingVisualizer()
    
    if GUI_AVAILABLE:
        suite['dashboard'] = TrainingDashboard()
    
    return suite