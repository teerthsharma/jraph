# Copyright 2024 DeepMind Technologies Limited.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Topological anomaly detection using Betti numbers for GraphsTuples.

This module provides a lightweight, computationally efficient defense layer
for detecting structural anomalies in graph batches by analysing their
first Betti number (:math:`\\beta_{1}`), which counts the number of
independent cycles. It is intended to be used as a pre-processing filter
or safety guard in graph neural network pipelines.

Example usage::

  import jraph
  import jax.numpy as jnp

  # Construct a simple cycle graph.
  graph = jraph.GraphsTuple(
      nodes=jnp.zeros((5, 1)),
      edges=None,
      globals=None,
      n_node=jnp.array([5]),
      n_edge=jnp.array([5]),
      senders=jnp.array([0, 1, 2, 3, 4]),
      receivers=jnp.array([1, 2, 3, 4, 0]),
  )

  # Compute Betti-1 numbers for each graph in the batch.
  betti_1 = jraph.calculate_betti_1(graph)
  # betti_1 == jnp.array([1])

  # Flag anomalous graphs that exceed a cycle threshold.
  is_bad = jraph.is_anomalous(graph, expected_max_betti=0)
  # is_bad == jnp.array([True])

Note:
  The functions in this module assume that the input ``GraphsTuple`` has
  been **unpadded** (e.g. via ``jraph.unpad_with_graphs``).  Padding
  nodes and edges will incorrectly influence the topological counts.
  Additionally, at least one concrete node feature array must be present
  in ``graphs_tuple.nodes`` so that the total number of nodes can be
  inferred statically for JIT compatibility.
"""

from typing import Optional

import jax
import jax.numpy as jnp

from jraph._src import graph as gn_graph
from jraph._src import utils


def _connected_components(
    n_node: jnp.ndarray,
    senders: Optional[jnp.ndarray],
    receivers: Optional[jnp.ndarray],
    total_nodes: int,
) -> jnp.ndarray:
  """Returns the number of connected components for every graph in a batch.

  The algorithm performs label propagation on an undirected view of each
  graph.  It is guaranteed to converge after at most ``max(n_node)``
  iterations because the graph diameter is bounded by the number of nodes.

  Args:
    n_node: Integer vector of shape ``[n_graphs]`` with the number of nodes
      per graph.
    senders: Integer vector of shape ``[total_edges]`` with sender node
      indices (global), or ``None`` when there are no edges.
    receivers: Integer vector of shape ``[total_edges]`` with receiver node
      indices (global), or ``None`` when there are no edges.
    total_nodes: The total number of nodes across the batch.  Must be a
      statically known integer so that the function can be JIT-compiled.

  Returns:
    Integer vector of shape ``[n_graphs]`` containing the number of
    connected components in each graph.
  """
  n_graphs = n_node.shape[0]

  # No edges => every node is an isolated component.
  if senders is None or receivers is None or senders.shape[0] == 0:
    return n_node

  labels = jnp.arange(total_nodes, dtype=jnp.int32)

  def _propagate_step(_: int, labels: jnp.ndarray) -> jnp.ndarray:
    """One step of undirected label propagation."""
    # For each edge, both endpoints consider the other's label.
    edge_positions = jnp.concatenate([senders, receivers])
    edge_labels = jnp.concatenate([labels[receivers], labels[senders]])
    # Keep current labels for isolated nodes (nodes not incident to any edge).
    node_positions = jnp.arange(total_nodes, dtype=jnp.int32)
    all_positions = jnp.concatenate([edge_positions, node_positions])
    all_labels = jnp.concatenate([edge_labels, labels])
    new_labels = utils.segment_min(
        all_labels,
        all_positions,
        num_segments=total_nodes,
    )
    return new_labels

  max_n_node = jnp.max(n_node)
  labels = jax.lax.fori_loop(0, max_n_node, _propagate_step, labels)

  # A connected component is rooted at the node with the smallest index.
  is_root = labels == jnp.arange(total_nodes, dtype=jnp.int32)
  # Build a per-node graph index array in a JIT-compatible way.
  offsets = jnp.concatenate([jnp.array([0]), jnp.cumsum(n_node[:-1])])
  graph_start = jnp.zeros(total_nodes, dtype=jnp.int32)
  graph_start = graph_start.at[offsets].set(1)
  node_graph_indices = jnp.cumsum(graph_start) - 1
  c = utils.segment_sum(
      is_root.astype(jnp.int32),
      node_graph_indices,
      num_segments=n_graphs,
  )
  return c


def calculate_betti_1(graphs_tuple: gn_graph.GraphsTuple) -> jnp.ndarray:
  """Calculates the first Betti number (:math:`\\beta_{1}`) per graph.

  The first Betti number counts the number of independent cycles in a
  graph and is given by the cyclomatic formula::

    :math:`\\beta_{1} = |E| - |V| + C`

  where :math:`|E|` is the number of edges, :math:`|V|` the number of
  vertices, and :math:`C` the number of connected components.

  Args:
    graphs_tuple: A ``GraphsTuple`` representing a batch of graphs.  The
      ``nodes`` field must contain at least one concrete ``jax.Array`` so
      that the total number of nodes can be inferred statically (required
      for JIT compatibility).  The graph should be unpadded so that
      padding artefacts do not influence the count.

  Returns:
    Integer vector of shape ``[n_graphs]`` with the :math:`\\beta_{1}`
    value of each graph.

  Raises:
    ValueError: If ``graphs_tuple.nodes`` is ``None`` or empty, because
      the static node count is required for JIT compilation.
  """
  flat_nodes = jax.tree_util.tree_leaves(graphs_tuple.nodes)
  if not flat_nodes:
    raise ValueError(
        "`graphs_tuple.nodes` must contain at least one concrete array "
        "so that the total number of nodes can be inferred statically. "
        "If your graph has no node features, pass a dummy array of "
        "shape (total_nodes, 0).")

  total_nodes = flat_nodes[0].shape[0]
  c = _connected_components(
      graphs_tuple.n_node,
      graphs_tuple.senders,
      graphs_tuple.receivers,
      total_nodes,
  )
  betti_1 = graphs_tuple.n_edge - graphs_tuple.n_node + c
  return betti_1


def is_anomalous(
    graphs_tuple: gn_graph.GraphsTuple,
    expected_max_betti: int = 1,
) -> jnp.ndarray:
  """Flags graphs whose first Betti number exceeds a threshold.

  A graph whose :math:`\\beta_{1}` is larger than ``expected_max_betti``
  is considered topologically anomalous (e.g. it contains more independent
  cycles than expected for benign data).

  Args:
    graphs_tuple: A ``GraphsTuple`` representing a batch of graphs.  Must
      satisfy the same requirements as ``calculate_betti_1``.
    expected_max_betti: The maximum expected :math:`\\beta_{1}` for a
      benign graph.  Defaults to ``1``.

  Returns:
    Boolean vector of shape ``[n_graphs]`` where ``True`` indicates an
    anomalous graph.
  """
  betti_1 = calculate_betti_1(graphs_tuple)
  return betti_1 > expected_max_betti
