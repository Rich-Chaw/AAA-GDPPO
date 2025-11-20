"""
Graph loading utilities for real-world network evaluation.

This module provides comprehensive graph loading capabilities supporting
multiple file formats and preprocessing pipelines for model compatibility.
"""

import json
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any

import networkx as nx
import numpy as np
import torch

logger = logging.getLogger(__name__)


class GraphLoader:
    """
    Comprehensive graph loader supporting multiple file formats.
    
    Supports:
    - Edge list formats (.txt, .csv, .edges)
    - GML format (.gml)
    - GraphML format (.graphml, .xml)
    - JSON format (.json)
    - Adjacency matrix formats
    """
    
    def __init__(self, 
                 validate_on_load: bool = True,
                 preprocess_on_load: bool = True,
                 min_nodes: int = 10,
                 max_nodes: int = 10000):
        """
        Initialize GraphLoader.
        
        Args:
            validate_on_load: Whether to validate graphs upon loading
            preprocess_on_load: Whether to preprocess graphs upon loading
            min_nodes: Minimum number of nodes for valid graphs
            max_nodes: Maximum number of nodes for valid graphs
        """
        self.validate_on_load = validate_on_load
        self.preprocess_on_load = preprocess_on_load
        self.min_nodes = min_nodes
        self.max_nodes = max_nodes
        
        # Supported file extensions and their loaders
        self.format_loaders = {
            '.txt': self._load_edgelist,
            '.csv': self._load_edgelist,
            '.tsv': self._load_edgelist,
            '.edges': self._load_edgelist,
            '.edgelist': self._load_edgelist,
            '.gml': self._load_gml,
            '.graphml': self._load_graphml,
            '.xml': self._load_graphml,
            '.json': self._load_json,
            '.adjlist': self._load_adjacency_list,
        }
    
    def load_graph(self, 
                   file_path: Union[str, Path], 
                   format_hint: Optional[str] = None,
                   **kwargs) -> Tuple[nx.Graph, Dict[str, Any]]:
        """
        Load a graph from file with automatic format detection.
        
        Args:
            file_path: Path to the graph file
            format_hint: Optional format hint ('edgelist', 'gml', 'graphml', 'json')
            **kwargs: Additional arguments passed to specific loaders
            
        Returns:
            Tuple of (graph, metadata) where metadata contains loading info
            
        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If format is unsupported or graph is invalid
            Exception: For other loading errors
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Graph file not found: {file_path}")
        
        # Determine format
        if format_hint:
            format_key = f".{format_hint.lower()}"
        else:
            format_key = file_path.suffix.lower()
        
        if format_key not in self.format_loaders:
            raise ValueError(f"Unsupported file format: {format_key}")
        
        logger.info(f"Loading graph from {file_path} (format: {format_key})")
        
        try:
            # Load graph using appropriate loader
            loader_func = self.format_loaders[format_key]
            graph, metadata = loader_func(file_path, **kwargs)
            
            # Add file metadata
            metadata.update({
                'file_path': str(file_path),
                'file_size': file_path.stat().st_size,
                'format': format_key,
                'original_nodes': graph.number_of_nodes(),
                'original_edges': graph.number_of_edges()
            })
            
            # Validate if requested
            if self.validate_on_load:
                validation_result = self.validate_graph(graph)
                metadata['validation'] = validation_result
                if not validation_result['is_valid']:
                    raise ValueError(f"Graph validation failed: {validation_result['errors']}")
            
            # Preprocess if requested
            if self.preprocess_on_load:
                graph, preprocess_info = self.preprocess_graph(graph)
                metadata['preprocessing'] = preprocess_info
            
            logger.info(f"Successfully loaded graph: {graph.number_of_nodes()} nodes, "
                       f"{graph.number_of_edges()} edges")
            
            return graph, metadata
            
        except Exception as e:
            logger.error(f"Failed to load graph from {file_path}: {str(e)}")
            raise
    
    def _load_edgelist(self, 
                      file_path: Path, 
                      delimiter: Optional[str] = None,
                      comments: str = '#',
                      has_header: bool = False,
                      node_type: type = int,
                      **kwargs) -> Tuple[nx.Graph, Dict[str, Any]]:
        """Load graph from edge list format."""
        metadata = {'loader': 'edgelist'}
        
        try:
            # Auto-detect delimiter if not provided
            if delimiter is None:
                with open(file_path, 'r') as f:
                    first_line = f.readline().strip()
                    if '\t' in first_line:
                        delimiter = '\t'
                    elif ',' in first_line:
                        delimiter = ','
                    else:
                        delimiter = None  # Default whitespace
            
            # Skip header if present
            skiprows = 1 if has_header else 0
            
            # Load using NetworkX
            graph = nx.read_edgelist(
                file_path,
                delimiter=delimiter,
                comments=comments,
                nodetype=node_type,
                create_using=nx.Graph(),
                **kwargs
            )
            
            metadata.update({
                'delimiter': delimiter,
                'node_type': node_type.__name__,
                'has_header': has_header
            })
            
            return graph, metadata
            
        except Exception as e:
            # Fallback: try manual parsing
            logger.warning(f"NetworkX edgelist loading failed, trying manual parsing: {e}")
            return self._manual_edgelist_parse(file_path, delimiter, comments, has_header, node_type)
    
    def _manual_edgelist_parse(self, 
                              file_path: Path, 
                              delimiter: Optional[str],
                              comments: str,
                              has_header: bool,
                              node_type: type) -> Tuple[nx.Graph, Dict[str, Any]]:
        """Manual edge list parsing as fallback."""
        graph = nx.Graph()
        metadata = {'loader': 'manual_edgelist', 'delimiter': delimiter}
        
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        # Skip header if present
        if has_header and lines:
            lines = lines[1:]
        
        edges_added = 0
        for line_num, line in enumerate(lines, 1):
            line = line.strip()
            
            # Skip empty lines and comments
            if not line or line.startswith(comments):
                continue
            
            try:
                # Split line
                if delimiter:
                    parts = line.split(delimiter)
                else:
                    parts = line.split()
                
                if len(parts) >= 2:
                    # Convert node IDs
                    node1 = node_type(parts[0])
                    node2 = node_type(parts[1])
                    
                    # Add edge (with weight if provided)
                    if len(parts) >= 3:
                        try:
                            weight = float(parts[2])
                            graph.add_edge(node1, node2, weight=weight)
                        except ValueError:
                            graph.add_edge(node1, node2)
                    else:
                        graph.add_edge(node1, node2)
                    
                    edges_added += 1
                    
            except (ValueError, IndexError) as e:
                logger.warning(f"Skipping invalid line {line_num}: {line} ({e})")
        
        metadata['edges_parsed'] = edges_added
        return graph, metadata
    
    def _load_gml(self, file_path: Path, **kwargs) -> Tuple[nx.Graph, Dict[str, Any]]:
        """Load graph from GML format."""
        metadata = {'loader': 'gml'}
        
        try:
            graph = nx.read_gml(file_path, **kwargs)
            
            # Convert to simple graph if needed
            if isinstance(graph, (nx.MultiGraph, nx.MultiDiGraph)):
                graph = nx.Graph(graph)
                metadata['converted_from_multigraph'] = True
            elif isinstance(graph, nx.DiGraph):
                graph = nx.Graph(graph)
                metadata['converted_from_directed'] = True
            
            return graph, metadata
            
        except Exception as e:
            logger.error(f"Failed to load GML file: {e}")
            raise
    
    def _load_graphml(self, file_path: Path, **kwargs) -> Tuple[nx.Graph, Dict[str, Any]]:
        """Load graph from GraphML format."""
        metadata = {'loader': 'graphml'}
        
        try:
            graph = nx.read_graphml(file_path, **kwargs)
            
            # Convert to simple graph if needed
            if isinstance(graph, (nx.MultiGraph, nx.MultiDiGraph)):
                graph = nx.Graph(graph)
                metadata['converted_from_multigraph'] = True
            elif isinstance(graph, nx.DiGraph):
                graph = nx.Graph(graph)
                metadata['converted_from_directed'] = True
            
            return graph, metadata
            
        except Exception as e:
            logger.error(f"Failed to load GraphML file: {e}")
            raise
    
    def _load_json(self, file_path: Path, **kwargs) -> Tuple[nx.Graph, Dict[str, Any]]:
        """Load graph from JSON format."""
        metadata = {'loader': 'json'}
        
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
            
            # Handle different JSON formats
            if 'nodes' in data and 'links' in data:
                # D3.js format
                graph = self._load_d3_json(data)
                metadata['json_format'] = 'd3'
            elif 'adjacency' in data:
                # NetworkX adjacency format
                graph = nx.adjacency_graph(data)
                metadata['json_format'] = 'networkx_adjacency'
            elif 'graph' in data:
                # NetworkX node-link format
                graph = nx.node_link_graph(data)
                metadata['json_format'] = 'networkx_node_link'
            else:
                # Try as adjacency list
                graph = nx.Graph()
                for node, neighbors in data.items():
                    # Convert node to appropriate type
                    try:
                        node_id = int(node)
                    except ValueError:
                        node_id = node
                    
                    # Add node even if it has no neighbors
                    graph.add_node(node_id)
                    
                    # Add edges to neighbors
                    for neighbor in neighbors:
                        try:
                            neighbor_id = int(neighbor)
                        except ValueError:
                            neighbor_id = neighbor
                        graph.add_edge(node_id, neighbor_id)
                metadata['json_format'] = 'adjacency_list'
            
            return graph, metadata
            
        except Exception as e:
            logger.error(f"Failed to load JSON file: {e}")
            raise
    
    def _load_d3_json(self, data: Dict) -> nx.Graph:
        """Load graph from D3.js JSON format."""
        graph = nx.Graph()
        
        # Add nodes
        for node in data.get('nodes', []):
            if isinstance(node, dict):
                node_id = node.get('id', node.get('name'))
                graph.add_node(node_id, **{k: v for k, v in node.items() if k not in ['id', 'name']})
            else:
                graph.add_node(node)
        
        # Add edges
        for link in data.get('links', []):
            if isinstance(link, dict):
                source = link.get('source')
                target = link.get('target')
                attrs = {k: v for k, v in link.items() if k not in ['source', 'target']}
                graph.add_edge(source, target, **attrs)
            else:
                # Assume it's a tuple/list
                graph.add_edge(link[0], link[1])
        
        return graph
    
    def _load_adjacency_list(self, file_path: Path, **kwargs) -> Tuple[nx.Graph, Dict[str, Any]]:
        """Load graph from adjacency list format."""
        metadata = {'loader': 'adjacency_list'}
        
        try:
            graph = nx.read_adjlist(file_path, **kwargs)
            return graph, metadata
            
        except Exception as e:
            logger.error(f"Failed to load adjacency list file: {e}")
            raise
    
    def validate_graph(self, graph: nx.Graph) -> Dict[str, Any]:
        """
        Validate graph for model compatibility.
        
        Args:
            graph: NetworkX graph to validate
            
        Returns:
            Dictionary with validation results
        """
        errors = []
        warnings = []
        
        # Check basic properties
        num_nodes = graph.number_of_nodes()
        num_edges = graph.number_of_edges()
        
        if num_nodes < self.min_nodes:
            errors.append(f"Graph too small: {num_nodes} nodes < {self.min_nodes}")
        
        if num_nodes > self.max_nodes:
            errors.append(f"Graph too large: {num_nodes} nodes > {self.max_nodes}")
        
        if num_edges == 0:
            errors.append("Graph has no edges")
        
        # Check connectivity
        if not nx.is_connected(graph):
            components = list(nx.connected_components(graph))
            largest_cc = max(components, key=len)
            warnings.append(f"Graph is disconnected: {len(components)} components, "
                          f"largest has {len(largest_cc)} nodes")
        
        # Check for self-loops
        self_loops = list(nx.selfloop_edges(graph))
        if self_loops:
            warnings.append(f"Graph contains {len(self_loops)} self-loops")
        
        # Check node labeling
        nodes = list(graph.nodes())
        if nodes and not all(isinstance(node, (int, str)) for node in nodes):
            warnings.append("Graph contains non-standard node types")
        
        # Check for isolated nodes
        isolated = list(nx.isolates(graph))
        if isolated:
            warnings.append(f"Graph contains {len(isolated)} isolated nodes")
        
        return {
            'is_valid': len(errors) == 0,
            'errors': errors,
            'warnings': warnings,
            'num_nodes': num_nodes,
            'num_edges': num_edges,
            'is_connected': nx.is_connected(graph),
            'num_components': nx.number_connected_components(graph),
            'has_self_loops': len(self_loops) > 0,
            'num_isolated': len(isolated)
        }
    
    def preprocess_graph(self, graph: nx.Graph) -> Tuple[nx.Graph, Dict[str, Any]]:
        """
        Preprocess graph for model compatibility.
        
        Args:
            graph: Input graph to preprocess
            
        Returns:
            Tuple of (preprocessed_graph, preprocessing_info)
        """
        preprocessing_info = {
            'operations_performed': [],
            'original_nodes': graph.number_of_nodes(),
            'original_edges': graph.number_of_edges()
        }
        
        # Create a copy to avoid modifying original
        processed_graph = graph.copy()
        
        # Remove self-loops
        self_loops = list(nx.selfloop_edges(processed_graph))
        if self_loops:
            processed_graph.remove_edges_from(self_loops)
            preprocessing_info['operations_performed'].append(f'removed_{len(self_loops)}_self_loops')
        
        # Remove isolated nodes
        isolated = list(nx.isolates(processed_graph))
        if isolated:
            processed_graph.remove_nodes_from(isolated)
            preprocessing_info['operations_performed'].append(f'removed_{len(isolated)}_isolated_nodes')
        
        # Extract largest connected component if graph is disconnected
        if not nx.is_connected(processed_graph) and processed_graph.number_of_nodes() > 0:
            components = list(nx.connected_components(processed_graph))
            largest_cc = max(components, key=len)
            processed_graph = processed_graph.subgraph(largest_cc).copy()
            preprocessing_info['operations_performed'].append(f'extracted_largest_cc_{len(largest_cc)}_nodes')
        
        # Relabel nodes to consecutive integers starting from 0
        if processed_graph.number_of_nodes() > 0:
            node_mapping = {node: i for i, node in enumerate(processed_graph.nodes())}
            processed_graph = nx.relabel_nodes(processed_graph, node_mapping)
            preprocessing_info['operations_performed'].append('relabeled_nodes_consecutive')
            preprocessing_info['node_mapping'] = node_mapping
        
        # Remove parallel edges (convert multigraph to simple graph)
        if isinstance(processed_graph, (nx.MultiGraph, nx.MultiDiGraph)):
            processed_graph = nx.Graph(processed_graph)
            preprocessing_info['operations_performed'].append('removed_parallel_edges')
        
        # Convert directed to undirected
        if isinstance(processed_graph, nx.DiGraph):
            processed_graph = nx.Graph(processed_graph)
            preprocessing_info['operations_performed'].append('converted_to_undirected')
        
        preprocessing_info.update({
            'final_nodes': processed_graph.number_of_nodes(),
            'final_edges': processed_graph.number_of_edges(),
            'nodes_removed': preprocessing_info['original_nodes'] - processed_graph.number_of_nodes(),
            'edges_removed': preprocessing_info['original_edges'] - processed_graph.number_of_edges()
        })
        
        return processed_graph, preprocessing_info
    
    def load_multiple_graphs(self, 
                           file_paths: List[Union[str, Path]], 
                           **kwargs) -> List[Tuple[nx.Graph, Dict[str, Any]]]:
        """
        Load multiple graphs from a list of file paths.
        
        Args:
            file_paths: List of paths to graph files
            **kwargs: Additional arguments passed to load_graph
            
        Returns:
            List of (graph, metadata) tuples
        """
        results = []
        
        for file_path in file_paths:
            try:
                graph, metadata = self.load_graph(file_path, **kwargs)
                results.append((graph, metadata))
            except Exception as e:
                logger.error(f"Failed to load {file_path}: {e}")
                # Continue with other files
        
        logger.info(f"Successfully loaded {len(results)} out of {len(file_paths)} graphs")
        return results
    
    def get_supported_formats(self) -> List[str]:
        """Get list of supported file formats."""
        return list(self.format_loaders.keys())


class GraphPreprocessor:
    """
    Advanced graph preprocessing pipeline for model compatibility.
    """
    
    def __init__(self):
        """Initialize GraphPreprocessor."""
        pass
    
    def extract_node_features(self, graph: nx.Graph) -> torch.Tensor:
        """
        Extract comprehensive node features for GNN input.
        
        Args:
            graph: NetworkX graph
            
        Returns:
            Node features tensor of shape [num_nodes, num_features]
        """
        if graph.number_of_nodes() == 0:
            return torch.empty(0, 0)
        
        features = []
        
        # Basic structural features
        degrees = dict(graph.degree())
        degree_values = [degrees[node] for node in graph.nodes()]
        features.append(degree_values)
        
        # Centrality measures
        try:
            betweenness = nx.betweenness_centrality(graph)
            betweenness_values = [betweenness[node] for node in graph.nodes()]
            features.append(betweenness_values)
        except:
            # Fallback if betweenness computation fails
            features.append([0.0] * graph.number_of_nodes())
        
        try:
            closeness = nx.closeness_centrality(graph)
            closeness_values = [closeness[node] for node in graph.nodes()]
            features.append(closeness_values)
        except:
            # Fallback if closeness computation fails
            features.append([0.0] * graph.number_of_nodes())
        
        try:
            eigenvector = nx.eigenvector_centrality(graph, max_iter=1000)
            eigenvector_values = [eigenvector[node] for node in graph.nodes()]
            features.append(eigenvector_values)
        except:
            # Fallback if eigenvector computation fails
            features.append([0.0] * graph.number_of_nodes())
        
        # Clustering coefficient
        clustering = nx.clustering(graph)
        clustering_values = [clustering[node] for node in graph.nodes()]
        features.append(clustering_values)
        
        # Convert to tensor
        features_array = np.array(features).T  # Shape: [num_nodes, num_features]
        
        # Handle NaN values
        features_array = np.nan_to_num(features_array, nan=0.0, posinf=1.0, neginf=0.0)
        
        return torch.tensor(features_array, dtype=torch.float32)
    
    def extract_graph_features(self, graph: nx.Graph) -> torch.Tensor:
        """
        Extract graph-level features.
        
        Args:
            graph: NetworkX graph
            
        Returns:
            Graph features tensor of shape [num_features]
        """
        if graph.number_of_nodes() == 0:
            return torch.zeros(6)
        
        features = []
        
        # Basic statistics
        num_nodes = graph.number_of_nodes()
        num_edges = graph.number_of_edges()
        density = nx.density(graph)
        
        features.extend([num_nodes, num_edges, density])
        
        # Clustering and connectivity
        try:
            avg_clustering = nx.average_clustering(graph)
        except:
            avg_clustering = 0.0
        
        try:
            transitivity = nx.transitivity(graph)
        except:
            transitivity = 0.0
        
        is_connected = 1.0 if nx.is_connected(graph) else 0.0
        
        features.extend([avg_clustering, transitivity, is_connected])
        
        # Convert to tensor
        features_array = np.array(features, dtype=np.float32)
        features_array = np.nan_to_num(features_array, nan=0.0, posinf=1.0, neginf=0.0)
        
        return torch.tensor(features_array, dtype=torch.float32)
    
    def validate_for_model(self, graph: nx.Graph) -> Dict[str, Any]:
        """
        Validate graph specifically for neural network model requirements.
        
        Args:
            graph: Graph to validate
            
        Returns:
            Validation results dictionary
        """
        validation = {
            'is_valid': True,
            'errors': [],
            'warnings': [],
            'requirements_met': {}
        }
        
        # Check node labeling (must be consecutive integers starting from 0)
        nodes = list(graph.nodes())
        expected_nodes = list(range(len(nodes)))
        
        if nodes != expected_nodes:
            validation['errors'].append("Nodes must be consecutive integers starting from 0")
            validation['is_valid'] = False
        
        validation['requirements_met']['consecutive_node_labeling'] = nodes == expected_nodes
        
        # Check connectivity
        is_connected = nx.is_connected(graph)
        validation['requirements_met']['is_connected'] = is_connected
        
        if not is_connected:
            validation['warnings'].append("Graph is not connected")
        
        # Check for self-loops
        has_self_loops = len(list(nx.selfloop_edges(graph))) > 0
        validation['requirements_met']['no_self_loops'] = not has_self_loops
        
        if has_self_loops:
            validation['errors'].append("Graph contains self-loops")
            validation['is_valid'] = False
        
        # Check graph type
        is_simple_graph = isinstance(graph, nx.Graph) and not isinstance(graph, (nx.DiGraph, nx.MultiGraph, nx.MultiDiGraph))
        validation['requirements_met']['is_simple_undirected'] = is_simple_graph
        
        if not is_simple_graph:
            validation['errors'].append("Graph must be a simple undirected graph")
            validation['is_valid'] = False
        
        return validation