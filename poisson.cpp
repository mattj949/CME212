/**
 * @file poisson.cpp
 * Test script for treating for using the GraphSymmetricMatrix class
 * and solving a Poisson equation.
 *
 * @brief Reads in two files specified on the command line.
 * First file: 3D Points (one per line) defined by three doubles.
 * Second file: Eges (one per line) defined by 2 indices into the point list
 *              of the first file.
 *
 * Launches an SFML_Viewer to visualize the solution.
 */
#include <boost/numeric/mtl/mtl.hpp>
#include <boost/numeric/itl/itl.hpp>

#include "GraphSymmetricMatrix.hpp"
#include "CME212/BoundingBox.hpp"
#include "CME212/SFML_Viewer.hpp"


using GraphType = Graph<int,int>;
using NodeType  = typename GraphType::node_type;

namespace itl {

/**@class visual_iteration allows for visualization of solution*/
template <class Real>
class visual_iteration : public cyclic_iteration<Real> {
    typedef cyclic_iteration<Real> super;
    typedef mtl::dense_vector<double> u_type;
    
public:
    /**@brief constructor
     *@tparam   Vector   type of solution vector
     * @param   viewer   Pointer to viewer
     * @param   graph     Pointer to Graph
     * @param   u              Pointer to solution vector
     * ... Everything else that the cyclic_iterator needs
     */
    template <class Vector>
    visual_iteration(CME212::SFML_Viewer* viewer, GraphType* graph, u_type* u,
                     const Vector& r0, int max_iter_, Real tol_,
                     Real atol_ = Real(0), int cycle_ = 100)
        : super(r0, max_iter_, tol_, atol_, cycle_), viewer_(viewer),
            graph_(graph), u_(u) {}
    
    /**@brief constructor
     * @param   viewer   Pointer to viewer
     * @param   graph     Pointer to Graph
     * @param   u              Pointer to solution vector
     * ... Everything else that the cyclic_iterator needs
     */
    visual_iteration(CME212::SFML_Viewer* viewer, GraphType* graph, u_type* u,
                     Real r0, int max_iter_, Real tol_,
                     Real atol_ = Real(0), int cycle_ = 100)
        : super(r0, max_iter_, tol_, atol_, cycle_), viewer_(viewer),
            graph_(graph), u_(u) {}
    
    /**@brief Forwards to cyclic_iterator function after calling visualize()*/
    bool finished(){
        visualize();
        return super::finished();
    }
    
    /**@brief Forwards to cyclic_iterator function after calling visualize()
     * @tparam  T   Type of residual value
     */
    template <typename T>
    bool finished(const T& r){
        visualize();
        return super::finished(r);
    }
    
    /**@brief Function allows for visualization of solution
     * Updates viewer with new values for solution
     */
    void visualize(){
        viewer_->clear();
        auto node_map = viewer_->empty_node_map(*graph_);
        viewer_->add_nodes(graph_->node_begin(), graph_->node_end(),
                NodeColor(u_), SolutionNodePosition(u_), node_map);
        viewer_->add_edges(graph_->edge_begin(), graph_->edge_end(), node_map);
        viewer_->center_view();
    }
    
private:
    CME212::SFML_Viewer* viewer_;
    GraphType* graph_;
    u_type* u_;
};

} // End namespace itl

/**@brief Function g
 * @pre The provided node is in the domain of g
 * @param   p       A Point
 * @return Output value of function
 * So long as the provided node is a boundary node, it is in
 * the domain of g, as defined below.
 * */
double function_g(Point p){
    if (norm_inf(p) == 1){
        return 0.0;
    } else if (norm_inf(p - Point(-0.6,-0.6,0)) < 0.2 ||
               norm_inf(p - Point(0.6,-0.6,0)) < 0.2 ||
               norm_inf(p - Point(-0.6,0.6,0)) < 0.2 ||
               norm_inf(p - Point(0.6,0.6,0)) < 0.2){
        return -0.2;
    } else if (Box3D(Point(-0.6,-0.2,-1), Point(0.6,0.2,1)).contains(p)){
        return 1.0;
    } else {
        // Should never return this unless precondition is not met
        return -1.0;
    }
}

/**@brief function f
 * @param   p       A Point
 * @return Output value of function
 */
double function_f(Point p){
    return 5.0 * cos(norm_1(p));
}

/** Main function
 */
int main(int argc, char** argv)
{
    // Check arguments
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " NODES_FILE TETS_FILE\n";
        exit(1);
    }

    // Define an empty Graph
    GraphType graph;

    // Create a nodes_file from the first input argument
    std::ifstream nodes_file(argv[1]);
    // Interpret each line of the nodes_file as a 3D Point and add to the Graph
    std::vector<NodeType> node_vec;
    Point p;
    while (CME212::getline_parsed(nodes_file, p))
      node_vec.push_back(graph.add_node(2*p - Point(1,1,0)));

    // Create a tets_file from the second input argument
    std::ifstream tets_file(argv[2]);
    // Interpret each line of the tets_file as four ints which refer to nodes
    std::array<int,4> t;
    while (CME212::getline_parsed(tets_file, t)) {
        graph.add_edge(node_vec[t[0]], node_vec[t[1]]);
        graph.add_edge(node_vec[t[0]], node_vec[t[2]]);
        graph.add_edge(node_vec[t[1]], node_vec[t[3]]);
        graph.add_edge(node_vec[t[2]], node_vec[t[3]]);
    }

    // Get the edge length, should be the same for each edge
    auto it = graph.edge_begin();
    assert(it != graph.edge_end());
    double h = norm((*it).node1().position() - (*it).node2().position());

    // Set boundary nodes
    auto first = graph.node_begin();
    auto last = graph.node_end();
    while (first != last){
        if (norm_inf((*first).position()) == 1 ||
            norm_inf((*first).position() - Point(-0.6,-0.6,0)) < 0.2 ||
            norm_inf((*first).position() - Point(0.6,-0.6,0)) < 0.2 ||
            norm_inf((*first).position() - Point(-0.6,0.6,0)) < 0.2 ||
            norm_inf((*first).position() - Point(0.6,0.6,0)) < 0.2 ||
            Box3D(Point(-0.6,-0.2,-1), Point(0.6,0.2,1)).contains(
                                                    (*first).position())){
            // This is a boundary node
            (*first).value() = 1;
        }
    ++first;
    }

    // Make holes in our Graph
    remove_box(graph, Box3D(Point(-0.8+h,-0.8+h,-1), Point(-0.4-h,-0.4-h,1)));
    remove_box(graph, Box3D(Point( 0.4+h,-0.8+h,-1), Point( 0.8-h,-0.4-h,1)));
    remove_box(graph, Box3D(Point(-0.8+h, 0.4+h,-1), Point(-0.4-h, 0.8-h,1)));
    remove_box(graph, Box3D(Point( 0.4+h, 0.4+h,-1), Point( 0.8-h, 0.8-h,1)));
    remove_box(graph, Box3D(Point(-0.6+h,-0.2+h,-1), Point( 0.6-h, 0.2-h,1)));
    
    // Create b vector
    mtl::dense_vector<double> b(graph.num_nodes(), 0.0);
    auto first_b = graph.node_begin();
    auto last_b = graph.node_end();
    while(first_b != last_b){
        size_type i = (*first_b).index();
        if (graph.node(i).value() == 1){
            // Node i is on a boundary
            b[i] = function_g(graph.node(i).position());
        } else {
            // For all adjacent nodes
            double total_value = h*h*function_f(graph.node(i).position());
            auto first = graph.node(i).edge_begin();
            auto last = graph.node(i).edge_end();
            while (first != last) {
                // Iterate through adjacent/incident nodes
                if ((*first).node2().value() == 1){
                    //Adjacent node is on the boundary
                    total_value -= function_g((*first).node2().position());
                }
                ++first;
            }
            b[i] = total_value;
        }
        ++first_b;
    }
    
    mtl::dense_vector<double> u(graph.num_nodes(),1.00);
    CME212::SFML_Viewer viewer;
    viewer.center_view();
    
    // Setup for the conjugate gradient solver:
    GraphSymmetricMatrix GSM(&graph);
    itl::pc::identity<GraphSymmetricMatrix> P(GSM);
    itl::cyclic_iteration<double> iterc(b,1000, 1.e-10, 0, 50);
    itl::visual_iteration<double> iterv(&viewer, &graph, &u, b, 1000, 1.e-10, 0, 50);
    
    // Separate thread for solver itself:
    bool interrupt_sim_thread = false;
    auto sim_thread = std::thread([&](){
        if (!interrupt_sim_thread){
            itl::cg(GSM, u, b, P, iterv);
        }
    });
    
    viewer.event_loop();
    interrupt_sim_thread = true;
    sim_thread.join();
    
  return 0;
}
