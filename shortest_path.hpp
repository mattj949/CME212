/**
 * @file shortest_path.cpp
 * Implimentation file for using our templated Graph to determine shortest paths.
 */
#include <vector>
#include <fstream>

#include "CME212/SFML_Viewer.hpp"
#include "CME212/Util.hpp"
#include "CME212/Color.hpp"

#include "Graph.hpp"

// Define our types
using GraphType = Graph<int, float>;
using NodeType  = typename GraphType::node_type;
using NodeIter  = typename GraphType::node_iterator;
using IncidentIter = typename GraphType::incident_iterator;
using sizetype = unsigned;

/** Custom implementation of STL max_element algorithm, as the actual STL algorithm doesn't
* accept NodeIters as valid Iterators. */
template <class Compare>
NodeIter max_element (NodeIter first, NodeIter last, Compare comp) {
  if (first==last) return last;
  NodeIter largest = first;

  while (++first!=last)
      if (comp(*largest,*first))
      largest=first;
  return largest;
}

/** Custom implementation of STL min_element algorithm, as the actual STL algorithm doesn't
* accept NodeIters as valid Iterators. */
template <class Compare>
NodeIter min_element (NodeIter first, NodeIter last, Compare comp) {
    if (first==last) return last;
    NodeIter smallest = first;

    while (++first!=last)
      if (comp(*first,*smallest))
        smallest=first;
    return smallest;
  }

/** Find the node with the minimum euclidean distance to a point.
 * @param g  The graph of nodes to search.
 * @param point  The point to use as the query.
 * @return An iterator to the node of @a g with the minimun Eucliean
 *           distance to @a point.
 *           graph.node_end() if graph.num_nodes() == 0.
 *
 * @post For all i, 0 <= i < graph.num_nodes(),
 *          norm(point - *result) <= norm(point - g.node(i).position())
 */
NodeIter nearest_node(const GraphType& g, const Point& point) {
    return min_element(g.node_begin(), g.node_end(),
        [&point](NodeType a, NodeType b) {return norm(point - a.position()) <
            norm(point - b.position()); });
}

/** Update a graph with the shortest path lengths from a root node.
 * @param[in,out] g     Input graph
 * @param[in,out] root  Root node to start the search.
 * @return The maximum path length found.
 *
 * @post root.value() == 0
 * @post Graph has modified node values indicating the minimum path length
 *           to the root.
 * @post Graph nodes that are unreachable from the root have value() == -1.
 *
 * This sets all nodes' value() to the length of the shortest path to
 * the root node. The root's value() is 0. Nodes unreachable from
 * the root have value() -1.
 */
float shortest_path_lengths(GraphType& g, const NodeType& root) {

    // Create a map which allows us to keep track of which nodes
    // we have visited
    std::map<sizetype, bool> visited;

    // Initialize map
    auto first = g.node_begin();
    auto last = g.node_end();
    while(first != last){
      visited[(*first).index()] = false;
      ++first;
    }
    
    // Create a queue of node indexes
    std::list<sizetype> queue;
    // Mark root node as visited and enqueue it
    visited[root.index()] = true;
    queue.push_back(root.index());
    
    int path_length = 0;

    while (!queue.empty()){
      path_length += 1;
      auto n = queue.front();
      g.node(n).value() = path_length;
      queue.pop_front();
        
      // Get all incident nodes of the dequeued node n.
      // If a node has not been visited, then we
      for(auto i = g.node(n).edge_begin(); i != g.node(n).edge_end(); ++i){

        // Check adjacent nodes via incident edges
        if (!visited[(*i).node2().index()]){
          visited[(*i).node2().index()] = true;
           queue.push_back((*i).node2().index());
        }
      }
    }
    // End search

    // Find node with largest of the "shortest path" values
    NodeIter farthest_node = max_element(g.node_begin(),
                                           g.node_end(),
            [](NodeType a, NodeType b) {return a.value() < b.value();});
    
    return (float)((*farthest_node).value());

}
