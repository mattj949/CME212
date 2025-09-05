/**
 * @file mtl_test.cpp
 * Test script for interfacing with MTL4 and it's linear solvers.
 */

#include "IdentityMatrix.hpp"
#include <iostream>
#include <boost/numeric/mtl/mtl.hpp>
#include <boost/numeric/itl/itl.hpp>

/**@brief Main function
 * Solves a trivial linear system using MTL's
 * conjugate gradient solver.
 * */
int main()
{
    IdentityMatrix I(1000,1000);
    // Make a non-trivial starting vector x
    mtl::dense_vector<int> x(1000,5);
    x[100] = 999;
    x[800] = 1234;
    mtl::dense_vector<int> b(1000,0);
    
    itl::pc::identity<IdentityMatrix> P(I);
    itl::noisy_iteration<double> iter(b, 500, 1.e-6);
    
    assert(x != b);
    itl::cg(I, x, b, P, iter);
    assert(x == b);
    
  return 0;
}
