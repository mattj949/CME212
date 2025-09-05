/**
 * @file GraphSymmetricMatrix.hpp
 * Implimentation file for treating the Graph as a MTL Matrix
 */
#include <boost/numeric/mtl/mtl.hpp>
#include <boost/numeric/itl/itl.hpp>
#include <cmath>
#include <fstream>

#include "CME212/Color.hpp"
#include "CME212/Util.hpp"
#include "CME212/Point.hpp"
#include "CME212/BoundingBox.hpp"
#include "Graph.hpp"

using GraphType = Graph<int,int>;
using NodeType  = typename GraphType::node_type;
using size_type = unsigned;

/**@class GraphSymmetricMatrix
 * @brief Sparse matrix wrapper class for Graph objects
 */
class GraphSymmetricMatrix {
public:
    /**@brief constructor
     * @param[in,out]   g   Graph we wish to use as our underlying
     * This creates a GraphSymmetricMatix by wrapping an already-existing graph. 
     * */
    GraphSymmetricMatrix(GraphType* g){
        g_ = g;
        size_ = g->num_nodes();
    }
    
    /**@brief Compute the product of a vector with this Matrix
     * @param[in]   v   Vector Reference
     * @tparam      Vector  type
     * Forwards to mult() function
     * @return A vector copy.
     */
    template <typename Vector>
    mtl::vec::mat_cvec_multiplier<GraphSymmetricMatrix, Vector>
    operator*(const Vector& v) const {
        //return mtl::vec::mat_cvec_multiplier<GraphSymmetricMatrix, Vector>
        //(*this, v);
        return {*this, v};
    }
    
    /**@brief Helper function to perform multplication.
     * @pre @a size(v) == size(w)
     * @tparam          VectorIn     Type of input vector
     * @tparam          VectorOut   Type of output vector
     * @tparam          Assign          Type of operator
     * @param[in]       v                      Input vector
     * @param[in,out]   w                      Output vector
     * @param[in]       Assign          Operator
     * This function avoids using copying the resulting vector,
     * which might be large.
     * w = A*v
     */
    template <typename VectorIn, typename VectorOut, typename Assign>
    void mult(const VectorIn& v, VectorOut& w, Assign) const{
        assert(size(v) == size(w));
        
        for(auto first = g_->node_begin(); first != g_->node_end(); ++first){
            size_type i = (*first).index();
            double temp = 0.0;
            auto first_j = (*first).edge_begin();
            auto last_j = (*first).edge_end();
            
            while(first_j != last_j){
                size_type j = (*first_j).node2().index();
                if (i == j && g_->node(i).value() == 1){
                    temp += 1 * v[j];
                } else if (i != j &&
                    (g_->node(i).value() == 1 || g_->node(j).value() == 1)){
                    // Aij is zero, so we do nothing
                } else {
                    temp += Laplacian(i,j) * v[j];
                }
                ++first_j;
            }
            
            // Check missing condition where j == i
            if (g_->node(i).value() == 1){
                temp += 1 * v[i];
            } else {
                temp += Laplacian(i,i) * v[i];
            }
            
            // Done with this row of output vector.
            Assign::apply(w[i], temp);
        }
    }
    
    /**@Brief Laplacian matrix
     * @param[in]       i   Row index
     * @param[in]       j   Column index
     * @pre 0 <= i < num_nodes
     * @pre 0 <= j < num_nodes
     */
    int Laplacian(size_type i, size_type j) const{
        if (i == j){
            return -(int)g_->node(i).degree();
        }
        if(g_->has_edge(g_->node(i), g_->node(j))){
            return 1;
        }
        return 0;
    }
    
    
    /**@brief Get the number of rows
     * @return Number of rows
     */
    std::size_t get_rows() const{
        return size_;
    }
    
    /**@brief Get the number of columns
     * @return Number of rows
     */
    std::size_t get_cols() const{
        return size_;
    }
    
private:
    std::size_t size_;
    GraphType* g_;
    
};

/**@brief Returns total number of elements
 * @param[in]   A      GraphSymmetricMatrix object
 * @return Total number of elements of provided GraphSymmetricMatrix*/
inline std::size_t size(const GraphSymmetricMatrix& A){
    return A.get_rows() * A.get_cols();
}

/**@brief Returns total number of rows
 * @param[in]   A      GraphSymmetricMatrix object
 * @return Total number of rows in provided GraphSymmetricMatrix*/
inline std::size_t num_rows(const GraphSymmetricMatrix& A){
    return A.get_rows();
}

/**@brief Returns total number of columns
 * @param[in]   A      GraphSymmetricMatrix object
 * @return Total number of columns in provided GraphSymmetricMatrix*/
inline std::size_t num_cols(const GraphSymmetricMatrix& A){
    return A.get_cols();
}

/** Remove all the nodes in graph @a g whose posiiton is within Box3D @a bb.
 * @param[in,out] g  The Graph to remove nodes from
 * @param[in]    bb  The BoundingBox, all nodes inside this box will be removed
 * @post For all i, 0 <= i < @a g.num_nodes(),
 *        not bb.contains(g.node(i).position())
 */
void remove_box(GraphType& g, const Box3D& bb) {
    auto first = g.node_begin();
    auto last = g.node_end();
    while (first != last){
        if (bb.contains((*first).position())) {
            // Node is in the box. Remove it.
            g.remove_node(*first);
            // Removing a node invalidates all outstanding node iterators
            // So we must begin again. This is inefficient, but unfortunately
            // I can't do about this unless I rewrite my underlying
            // data structures
            first = g.node_begin();
        } else {
        ++first;
        }
    }
}


/**@class Node Color Functor
 * @brief Allows for the coloring of solutions of our u vector
 */
class NodeColor{
    mtl::dense_vector<double>* u_;
    public:
    
    /**@brief Constructor
     * @param[in]   u_input     Current solution vector
     */
    NodeColor(mtl::dense_vector<double>* u_input) : u_{u_input} {}
    
    /**@brief Operator() which returns a color for a given node's solution.
     * @tparam          NODE    node type
     * @paramp[in]              n          Node
     * @return A CME212:Color object
     */
    template <typename NODE>
    CME212::Color operator()(NODE& n) const {
        return CME212::Color::make_heat(exp(-abs((*u_)[n.index()])));
    }
};


/**@class Position Functor
 * @brief Returns a modified node position with its solution on the z axis
 */
class SolutionNodePosition{
    mtl::dense_vector<double>* u_;
public:
    
    /**@brief Constructor
     * @param[in]   u_input     Current solution vector
     */
    SolutionNodePosition(mtl::dense_vector<double>* u_input) : u_{u_input} {}
    
    /**@brief Operator() which returns a Point with solution on z-axis
     * @tparam          NODE    node type
     * @paramp[in]              n          Node
     * @return A point with x and y unchanged, but with the solution value
     * plotted on the z-axis.
     */
    template <typename NODE>
    Point operator()(const NODE& n){
    return Point(n.position().x, n.position().y, (*u_)[n.index()]);
    }
};


/** Traits that MTL uses to determine properties of our IdentityMatrix. */
namespace mtl {
namespace ashape{

/** Define GraphSymmetricMatrix to be a non-scalar type*/
template<>
struct ashape_aux<GraphSymmetricMatrix> {
    typedef nonscal type;
};
} // end namespace ashape

/** GraphSymmetricMatrix implement the Collection concept
 * with value_type and size_type */
template<>
struct Collection<GraphSymmetricMatrix> {
    typedef double   value_type;
    typedef unsigned size_type;
};
} // end namespace mtl
