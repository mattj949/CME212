/**
 * @file mtl_test.cpp
 * Implimentation file for interfacing with MTL4 and it's linear solvers.
 */

#include <boost/numeric/mtl/mtl.hpp>
#include <boost/numeric/itl/itl.hpp>

/**@class IdentityMatrix
 * @brief Defines an IdentityMatrix that interfaces with MTL
 */
class IdentityMatrix {
public:
    /**@brief Constructor
     * @param   r       Number of rows
     * @param   c       Number of columsn
     * An Identity Matrix is defined to have an equal number
     * of rows and columns
     * */
    IdentityMatrix(int r, int c){
        assert(r==c);
        size = r;
    }

    /**@brief Compute the product of a vector with this identity matrix
     * @param[in]   v   Vector Reference
     * @tparam      Vector  type
     * Forwards to mult() function
     * @return A vector copy.
     */
    template <typename Vector>
    mtl::vec::mat_cvec_multiplier<IdentityMatrix, Vector>
    operator*(const Vector& v) const {
        return {*this,v};
    }
    
    /**@brief Helper function to perform multplication.
     * @pre @a size(v) == size(w)
     * @tparam  VectorIn     Type of input vector
     * @tparam  VectorOut   Type of output vector
     * @tparam  Assign          Type of operator
     * @param   v                      Input vector
     * @param   w                      Output vector
     * @param   Assign          Operator
     * w = I*v
     */
    template <typename VectorIn, typename VectorOut, typename Assign>
    void mult(const VectorIn& v, VectorOut& w, Assign) const{
        Assign::apply(w,v);
    }
    
    std::size_t size;
};


/**@brief Number of elements in the Matrix
 * @param[in]   x   Vector Reference
 * @tparam      Vector
 * @return A copy of the vector parameter
 */
inline std::size_t size(const IdentityMatrix& A){
    return A.size * A.size;
}
    
/**@brief Returns the number of rows in the matrix
 * @param[in]   A   IdentityMatrix reference
 * @return Number of rows.
 */
inline std::size_t num_rows(const IdentityMatrix& A){
    return A.size;
}
    
/**@brief Returns the number of columns in the matrix
 * @param[in]   A   IdentityMatrix reference
 * @return Number of columns.
 */
inline std::size_t num_cols(const IdentityMatrix& A){
    return A.size;
}



/** Traits that MTL uses to determine properties of our IdentityMatrix. */
namespace mtl {
namespace ashape{

/** Define IdentityMatrix to be a non-scalar type*/
template<>
struct ashape_aux<IdentityMatrix> {
    typedef nonscal type;
};
} // end namespace ashape

/** IdentityMatrix implement the Collection concept
 * with value_type and size_type */
template<>
struct Collection<IdentityMatrix> {
    typedef double   value_type;
    typedef unsigned size_type;
};
} // end namespace mtl
