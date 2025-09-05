#include <iostream>
#include "shortest_path.hpp"
#include "Graph.hpp"

using GraphType = Graph<int, float>;
using NodeType  = typename GraphType::node_type;
using NodeIter  = typename GraphType::node_iterator;

/**
 * @file shortest_path.cpp
 * Test script for using our templated Graph to determine shortest paths.
 *
 * @brief Reads in two files specified on the command line.
 * First file: 3D Points (one per line) defined by three doubles
 * Second file: Tetrahedra (one per line) defined by 4 indices into the point
 * list
 */


/** Functor to use when generating a heat map. Inverts standard color scheme by negating
 *  a node's value-to-longest-value ratio and adding one. */
class ColorFunctor{
    float longest;
    public:
    ColorFunctor(float l) : longest{l} {}
    CME212::Color operator()(NodeType n) const {
        return CME212::Color::make_heat(1.0 - (float)n.value()/longest);
    }
};

/** Main function */
int main(int argc, char** argv)
{
  // Check arguments
  if (argc < 3) {
    std::cerr << "Usage: " << argv[0] << " NODES_FILE TETS_FILE\n";
    exit(1);
  }

  // Construct a Graph
  GraphType graph;
  std::vector<GraphType::node_type> nodes;

  // Create a nodes_file from the first input argument
  std::ifstream nodes_file(argv[1]);
  // Interpret each line of the nodes_file as a 3D Point and add to the Graph
  Point p;
  while (CME212::getline_parsed(nodes_file, p))
    nodes.push_back(graph.add_node(p));

  // Create a tets_file from the second input argument
  std::ifstream tets_file(argv[2]);
  // Interpret each line of the tets_file as four ints which refer to nodes
  std::array<int,4> t;
  while (CME212::getline_parsed(tets_file, t))
    for (unsigned i = 1; i < t.size(); ++i)
      for (unsigned j = 0; j < i; ++j)
        graph.add_edge(nodes[t[i]], nodes[t[j]]);

  // Print out the stats
  std::cout << graph.num_nodes() << " " << graph.num_edges() << std::endl;

  // Launch the SFML_Viewer
  CME212::SFML_Viewer viewer;

  /** Find nearest node and largest value. */
  const NodeIter& nearest = nearest_node(graph, Point(-1.0,0.0,1.0));
  const NodeType& near_node = *(nearest);
  float longest = shortest_path_lengths(graph, near_node);
  viewer.draw_graph_nodes(graph);

  auto node_map = viewer.empty_node_map(graph);
  viewer.add_nodes(graph.node_begin(), graph.node_end(),
                   ColorFunctor((float)longest),
                   node_map);
  viewer.add_edges(graph.edge_begin(), graph.edge_end(), node_map);
    
  // Center the view and enter the event loop for interactivity
  viewer.center_view();
  viewer.event_loop();

  return 0;
}
