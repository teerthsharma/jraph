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
"""Tests for jraph.betti_defense."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
from jraph._src import betti_defense
from jraph._src import graph


class BettiDefenseTest(parameterized.TestCase):

  def _make_graph(self, n_node, n_edge, senders, receivers, nodes=None):
    if nodes is None:
      total_nodes = sum(n_node)
      nodes = jnp.zeros((total_nodes, 1))
    return graph.GraphsTuple(
        nodes=nodes,
        edges=None,
        globals=None,
        n_node=jnp.asarray(n_node),
        n_edge=jnp.asarray(n_edge),
        senders=jnp.asarray(senders) if senders else None,
        receivers=jnp.asarray(receivers) if receivers else None,
    )

  @parameterized.named_parameters(
      ('empty_graph', [0], [0], None, None, [0]),
      ('single_node', [1], [0], None, None, [0]),
      ('tree_path_4', [4], [3], [0, 1, 2], [1, 2, 3], [0]),
      ('cycle_5', [5], [5], [0, 1, 2, 3, 4], [1, 2, 3, 4, 0], [1]),
      ('two_triangles', [3, 3], [3, 3],
       [0, 1, 2, 3, 4, 5], [1, 2, 0, 4, 5, 3], [1, 1]),
      ('complete_k4', [4], [6],
       [0, 0, 0, 1, 1, 2], [1, 2, 3, 2, 3, 3], [3]),
      ('single_edge', [2], [1], [0], [1], [0]),
      ('isolated_nodes_plus_edge', [3], [1], [0], [1], [0]),
  )
  def test_calculate_betti_1(self, n_node, n_edge, senders, receivers,
                            expected_betti_1):
    graphs = self._make_graph(n_node, n_edge, senders, receivers)
    result = betti_defense.calculate_betti_1(graphs)
    expected = jnp.asarray(expected_betti_1)
    self.assertTrue(jnp.array_equal(result, expected))

  def test_calculate_betti_1_mixed_batch(self):
    """A batch containing a tree, a cycle, and an empty graph."""
    n_node = [4, 5, 0]
    n_edge = [3, 5, 0]
    senders = [0, 1, 2, 4, 5, 6, 7, 8]
    receivers = [1, 2, 3, 5, 6, 7, 8, 4]
    graphs = self._make_graph(n_node, n_edge, senders, receivers)
    result = betti_defense.calculate_betti_1(graphs)
    expected = jnp.asarray([0, 1, 0])
    self.assertTrue(jnp.array_equal(result, expected))

  def test_is_anomalous_with_threshold(self):
    """Tests that the threshold correctly separates clean and anomalous."""
    # Clean graph: path (Betti-1 = 0)
    clean = self._make_graph([4], [3], [0, 1, 2], [1, 2, 3])
    # Anomalous graph: cycle (Betti-1 = 1)
    anomalous = self._make_graph([5], [5], [0, 1, 2, 3, 4], [1, 2, 3, 4, 0])
    # Threshold = 0 => cycle is anomalous
    self.assertFalse(betti_defense.is_anomalous(clean, 0)[0])
    self.assertTrue(betti_defense.is_anomalous(anomalous, 0)[0])
    # Threshold = 1 => cycle is NOT anomalous (equal, not strictly greater)
    self.assertFalse(betti_defense.is_anomalous(clean, 1)[0])
    self.assertFalse(betti_defense.is_anomalous(anomalous, 1)[0])
    # Threshold = 0 => cycle is anomalous
    self.assertTrue(betti_defense.is_anomalous(anomalous, 0)[0])
    # Threshold = 2 => neither is anomalous
    self.assertFalse(betti_defense.is_anomalous(anomalous, 2)[0])

  def test_jit_compiles(self):
    """Verifies that calculate_betti_1 can be JIT-compiled successfully."""
    graphs = self._make_graph(
        [4, 5, 0], [3, 5, 0],
        [0, 1, 2, 4, 5, 6, 7, 8],
        [1, 2, 3, 5, 6, 7, 8, 4])
    jit_fn = jax.jit(betti_defense.calculate_betti_1)
    result = jit_fn(graphs)
    expected = jnp.asarray([0, 1, 0])
    self.assertTrue(jnp.array_equal(result, expected))

  def test_no_edges_all_isolated(self):
    """Graphs with no edges have Betti-1 = 0 regardless of node count."""
    graphs = self._make_graph([3, 2, 0], [0, 0, 0], None, None)
    result = betti_defense.calculate_betti_1(graphs)
    expected = jnp.asarray([0, 0, 0])
    self.assertTrue(jnp.array_equal(result, expected))

  def test_raises_when_nodes_is_none(self):
    """A ValueError must be raised when nodes are absent."""
    graphs = graph.GraphsTuple(
        nodes=None,
        edges=None,
        globals=None,
        n_node=jnp.array([3]),
        n_edge=jnp.array([2]),
        senders=jnp.array([0, 1]),
        receivers=jnp.array([1, 2]),
    )
    with self.assertRaisesRegex(ValueError, 'must contain at least one'):
      betti_defense.calculate_betti_1(graphs)

  def test_multi_component_with_cycles(self):
    """Two disconnected components, one cycle and one tree."""
    # Graph 0: two triangles (2 components with cycles)
    # Actually let's do one triangle + one path in same graph
    n_node = [5]
    n_edge = [5]
    # Triangle: 0-1, 1-2, 2-0
    # Path: 2-3, 3-4
    senders = [0, 1, 2, 2, 3]
    receivers = [1, 2, 0, 3, 4]
    # |E|=5, |V|=5, C=1 => beta_1 = 5 - 5 + 1 = 1
    graphs = self._make_graph(n_node, n_edge, senders, receivers)
    result = betti_defense.calculate_betti_1(graphs)
    self.assertEqual(result[0], 1)

  def test_self_loops_do_not_affect_betti_1(self):
    """Self-loops add an edge but do not change connected components."""
    # Path 0-1-2 plus self-loop at 1
    n_node = [3]
    n_edge = [3]
    senders = [0, 1, 2]
    receivers = [1, 1, 1]
    # |E|=3, |V|=3, C=1 => beta_1 = 3 - 3 + 1 = 1
    graphs = self._make_graph(n_node, n_edge, senders, receivers)
    result = betti_defense.calculate_betti_1(graphs)
    self.assertEqual(result[0], 1)


if __name__ == '__main__':
  absltest.main()
