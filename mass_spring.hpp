/**
 * @file mass_spring.hpp
 * Implementation of mass-spring system using Graph
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <thread>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>

#include "CME212/Color.hpp"
#include "CME212/Point.hpp"
#include "CME212/Util.hpp"
#include "Graph.hpp"
#include "SpaceSearcher.hpp"

// Gravity in meters/sec^2
static constexpr double grav = 9.81;
static constexpr double damping_constant = 0.002;

/**@struct NodeData
 * @brief An object to hold node-specific data
 *  Allows each of our nodes to hold a number of node-specific attributes.
 *  Easily accessible via Node::value() function in the graph class.
 */
struct NodeData {
      Point vel;       //< Node velocity
      double mass;     //< Node mass
      bool pinned;
      Point pinned_position;
      /**Constructor for NodeData object*/
      NodeData() : vel(0), mass(1.0), pinned(false), pinned_position(0) {}
};

/**@struct EdgeData
 * @brief An object to hold edge-specific data
 *  Allows each of our edges to hold a number of edge-specific attributes.
 *  Easily accessible via Edge::value() function in the graph class.
 */
struct EdgeData {
      double L;     //< Rest length
      double K;     //< Spring constant
      /** Constructor for EdgeData object.
       * Initializes member attributes to some default values*/
      EdgeData() : L(1), K(100) {}
};

// Define the Graph type
using GraphType = Graph<NodeData, EdgeData>;
using Node = typename GraphType::node_type;
using Edge = typename GraphType::edge_type;


/** First helper function for symp_euler_step*/
struct EulerOne{
      double dt;
        
      /**Constructor
       *@param[in]    dt   Time delta */
      EulerOne(double dt): dt{dt} {}
        
      /**@function operator()
       *@brief Updates node's position
       *@param[in]    n   Node */
      void operator()(Node n){
          n.position() += n.value().vel * dt;
      }
};

/** Second helper function for symp_euler_step*/
template <typename F>
struct EulerTwo{
      double t;
      double dt;
      F* force;
        
      /**Constructor
       *@param[in]    it      Current time
       *@param[in]    idt     Time delta
       *@param[in]    iForce  Pointer to force object */
      EulerTwo(double it, double idt, F* iForce){
          t = it;
          dt = idt;
          force = iForce;
      }
        
      /**@function operator()
       *@brief Updates node's velocity
       *@param[in]    n       Node */
      void operator()(Node n){
          n.value().vel += (*force)(n, t) * (dt / n.value().mass);
      }
};

/**@brief Change a graph's nodes according to a step of the symplectic Euler
 *        method with the given node force.
 * @param[in,out] g      Graph
 * @param[in]     t      The current time (useful for time-dependent forces)
 * @param[in]     dt     The time step
 * @param[in]     force  Function object defining the force per node
 * @return the next time step (usually @a t + @a dt)
 *
 * @tparam G is the type of graph to operate with.
 * @tparam F is a function object called as @a force(n, @a t),
 *           where n is a node of the graph and @a t is the current time.
 *           @a force must return a Point representing the force vector on
 *           Node n at time @a t.
 */
template <typename G, typename F>
double symp_euler_step(G& g, double t, double dt, F force) {
      // Compute the t+dt position
      thrust::for_each(thrust::omp::par, g.node_begin(),
                       g.node_end(), EulerOne(dt));
      
      // Compute the t+dt velocity
      thrust::for_each(thrust::seq, g.node_begin(), g.node_end(),
                         EulerTwo<F>(t, dt, &force));
        
      return t + dt;
}


/**@brief New update function which utilizes a constraint object in addition to a force object.
 * @param[in,out] g      Graph
 * @param[in]     t      The current time (useful for time-dependent forces)
 * @param[in]     dt     The time step
 * @param[in]     force  Function object defining the force per node
 * @return the next time step (usually @a t + @a dt)
 *
 * @tparam G is the type of graph to operate with.
 * @tparam F is a function object called as @a force(n, @a t),
 *           where n is a node of the graph and @a t is the current time.
 *           @a force must return a Point representing the force vector on
 *           Node n at time @a t.
 * @tparam C is the type of constraint to apply at each step.
 */
template <typename G, typename F, typename C>
double symp_euler_step(G& g, double t, double dt, F force, C constraint) {
      // Compute the t+dt position
      thrust::for_each(thrust::omp::par, g.node_begin(),
                       g.node_end(), EulerOne(dt));
      
      //Apply constraints
      constraint(g,t);
      
      // Compute the t+dt velocity
      // When done in parallel, the graph's mesh disappears within the first
      // few iterations. Code compiles, runs and finishes just fine, however.
      thrust::for_each(thrust::seq, g.node_begin(), g.node_end(),
                         EulerTwo<F>(t, dt, &force));
        
      return t + dt;
}

//
// Constraints
//

/**@class Constraint
 * @brief A template for constraints
 */
class Constraint {
public:
    /** @function operator()
     * @param[in]     g   Graph
     * @param[in]     t   time
     * Virtual operator that does nothing
     */
    virtual void operator()(GraphType& g, double t){
        (void)g;
        (void)t;
    }
    
    /** Destructor
     * Ensures that derived class destructors are also called */
    virtual ~Constraint() {}
};

/** @class PinConstraint
 * @brief Ensures pinned points maintain the same position.
 */
class PinConstraint : public Constraint {
public:
    /** @function operator()
     * @param[in,out]     g   Graph
     * @param[in]         t   time
     *
     * Iterates through all nodes in the graph  to ensure that the
     * pinned points maintain the same position. Manually resets each
     * pinned point to its pinned location, and sets velocity to zero.
     */
    virtual void operator()(GraphType& g, double t){
        (void)t;
        auto first = g.node_begin();
        auto last = g.node_end();
        while (first != last){
            if ((*first).value().pinned == true){
                (*first).position() = (*first).value().pinned_position;
                (*first).value().vel = Point(0,0,0);
            }
            
            ++first;
        }
    }
};

/** @class PlaneConstraint
 * @brief Ensures that all points stay above the plane z = -0.75.
 */
class PlaneConstraint : public Constraint {
public:
    PlaneConstraint(){
        plane_ = -0.75;
    }
    /** @function operator()
     * @param[in,out]     g   Graph
     * @param[in]         t   time
     * Iterates through all nodes in the graph  to ensure that
     * all nodes stay above the plane z = -0.75. All nodes that fall
     * below this plane are reset to lie on the plane, and their
     * velocities are set to zero.
     */
    virtual void operator()(GraphType& g, double t){
        (void)t;
        auto first = g.node_begin();
        auto last = g.node_end();
        while (first != last){
            if ((*first).position().z < plane_) {
                // "Fix this node"
                (*first).position().z = plane_;
                (*first).value().vel.z = 0.0;
            }
            ++first;
        }
    }
    
private:
    float plane_;
};


/** @class SphereConstraint
 * @brief Mimicks a blockaiding sphere in the graph.
 */
class SphereConstraint : public Constraint {
public:
    SphereConstraint(){
        center_ = Point(0.5,0.5,-0.5);
        radius_ = 0.15;
    }
    
    /** @function operator()
     * @param[in,out]     g   Graph
     * @param[in]         t   time
     * Iterates through all nodes in the graph, and to each applies
     * behavior consistant with a blockaiding sphere. All nodes that
     * find themselves inside the sphere are reset to the closest
     * point on the exterior of the sphere, with their velocity
     * set to zero.
     */
    virtual void operator()(GraphType& g, double t){
        (void)t;
        auto first = g.node_begin();
        auto last = g.node_end();
        while (first != last){
            if (norm((*first).position() - center_) < radius_) {
                // "Fix this node"
                Point radial = (*first).position() - center_;
                float scal_dist = norm(radial);
                radial = radial * radius_/scal_dist;
                
                (*first).position() = radial + center_;
                Point Ri = ((*first).position() - center_) /
                    norm((*first).position() - center_);
                
                (*first).value().vel -=  dot((*first).value().vel,Ri)*Ri;
            }
            ++first;
        }
    }
    
protected:
    Point center_;
    float radius_;
};


/** @class RemovedSphereConstraint
 * @brief Removes all nodes that touch or enter a specified sphere
 *
 */
class RemovedSphereConstraint : public SphereConstraint {
public:
    RemovedSphereConstraint(){
        // Call the base constructor to initialize variables
        SphereConstraint();
    }
    
    /**@function operator()
     * @param[in,out]     g   Graph
     * @param[in]         t   time
     * Iterates through all nodes in the graph, and to each applies
     * behavior consistant with a "black hole" sphere that "eats"
     * a.k.a. removes all nodes that touch it, or find themselves
     * inside of it.
     */
    virtual void operator()(GraphType& g, double t){
        (void)t;
        auto first = g.node_begin();
        auto last = g.node_end();
        while (first != last){
            if (norm((*first).position() - center_) < radius_) {
                // "Fix this node" by removing it
                g.remove_node(*first);
            }
            ++first;
        }
    }
};


/** Helper funtion for SelfCollision*/
struct SelfCollisionHelper{
    double t;
    GraphType* g;
    SpaceSearcher<Node>* s;
    
    /** Constructor.
     *@param[in]    g_in    Pointer to graph
     *@param[in]    s_in    Pointer to SpaceSearcher object
     *@param[in]    it  Current Time */
    SelfCollisionHelper(GraphType* g_in, SpaceSearcher<Node>* s_in, double it){
        t = it;
        g = g_in;
        s = s_in;
    }
    
    /** Operator()
     *@param[in]    n   Node */
    void operator()(Node n){
        const Point& center = n.position();
        double radius2 = std::numeric_limits<double>::max();
        
        // Find closest adjacent node. 
        auto first_edge = n.edge_begin();
        auto last_edge = n.edge_end();
        while (first_edge != last_edge) {
            radius2 = std::min(radius2,
                        normSq((*first_edge).node2().position() - center));
            ++first_edge;
        }
        radius2 *= 0.9;
        
        // Now we need to find all nodes that possibly fall inside of this box
        // Make a box around our point. sqrt(2) ~ 1.4142; with side lengths
        // slightly less than 2 times the radius2 value.
        Box3D bb(center - (radius2/1.4142)*Point(1,1,1),
                 center + (radius2/1.4142)*Point(1,1,1));
        
        auto first_other_node = s->begin(bb);
        auto last_other_node = s->end(bb);
        while (first_other_node != last_other_node) {
            Node n2 = (*first_other_node);
            Point r = center - (*first_other_node).position();
            double l2 = normSq(r);
            if (n != n2 && l2 < radius2) {
                // Remove our velocity component in r
                n.value().vel -= (dot(r, n.value().vel) / 12) * r;
            }
            ++first_other_node;
        }
    }
};

/**@class SelfCollisionConstraint
 * Implements the SelfCollisionConstraint
 */
class SelfCollisionConstraint : public Constraint {
public:
    SelfCollisionConstraint(){}
    
    /** @function operator()
     * @param[in,out]     g   Graph
     * @param[in]         t   time
     * Iterates through all nodes in the graph  to ensure that
     * all nodes stay above the plane z = -0.75. All nodes that fall
     * below this plane are reset to lie on the plane, and their
     * velocities are set to zero.
     */
    virtual void operator()(GraphType& g, double t){
        (void)t;
        //Generate a new SpaceSearcher
        Box3D bigbb(Point(-2,-2,-2), Point(2,2,2));
        auto n2p = [](const Node& n) { return n.position(); };
        SpaceSearcher<Node> searcher(bigbb, g.node_begin(),
                                     g.node_end(), n2p);
        
        thrust::for_each(thrust::omp::par, g.node_begin(), g.node_end(),
                         SelfCollisionHelper(&g, &searcher, t));
    }
    
private:
};


/** @struct CombinedConstraints
 * @brief Functor object to combine constarints
 */
struct CombinedConstraints {
    /** Constructor using a vector of constraints
     */
    CombinedConstraints(std::vector<Constraint*> c){
        my_constraints_ = c;
    }
    
    /**@function ~CombinedConstraints
     * @brief Destructor
     * Delete constraint objects on the heap.
     */
    ~CombinedConstraints(){
        auto first = my_constraints_.begin();
        auto last = my_constraints_.end();
        while (first!= last){
            delete (*first);
            ++first;
        }
    }
    
    /**@function operator()
     * @param[in,out]     g   Graph
     * @param[in]         t   time
     * Iterates through all constraints, applying each in turn.
     */
    void operator()(GraphType& g, double t) {
        (void)t;
        // Apply constraints
        std::vector<Constraint*>::iterator first = my_constraints_.begin();
        std::vector<Constraint*>::iterator last = my_constraints_.end();
        while (first != last) {
            // Apply individual constraint
            (*(*first))(g,t);
            ++first;
        }
  }
    
private:
    std::vector<Constraint*> my_constraints_;
};


/**@function make_combined_constraint
 * @param[in]     one   First Constraint
 * @param[in]     two   Second Constraint
 * @tparam[in]    con1 Type of first constraint
 * @tparam[in]    con2 Type of second constraint
 * @return returns a CombinedConstraint Functor object with
 * two forces.
 *@pre Constraints are both children of the Constraint class
 */
template <typename con1, typename con2>
CombinedConstraints make_combined_constraint(con1 one, con2 two){
    // Copy constraint objects to the heap
    con1* first_constraint = new con1(one);
    con2* second_constraint = new con2(two);
    
    std::vector<Constraint*> Constraints; // Vector of pointers
    Constraints.push_back(first_constraint);
    Constraints.push_back(second_constraint);
    return CombinedConstraints(Constraints);
}

/**@function make_combined_constraint
 * @param[in]     one   First Constraint
 * @param[in]     two   Second Constraint
 * @tparam[in]    con1 Type of first constraint
 * @tparam[in]    con2 Type of second constraint
 * @tparam[in]    con3 Type of third constraint
 * @return returns a CombinedConstraint Functor object with
 * three forces.
 * @pre Constraints are all children of the Constraint class
 */
template <typename con1, typename con2, typename con3>
CombinedConstraints make_combined_constraint(con1 one, con2 two, con3 three){
    // Copy constraint objects to the heap
    con1* first_constraint = new con1(one);
    con2* second_constraint = new con2(two);
    con3* third_constraint = new con3(three);
    
    std::vector<Constraint*> Constraints; // Vector of pointers
    Constraints.push_back(first_constraint);
    Constraints.push_back(second_constraint);
    Constraints.push_back(third_constraint);
    return CombinedConstraints(Constraints);
}


//
// Forces
//

/** @class Force
 * @brief A template for Forces
 * This is a legitimate force, but always returns a zero force.
 */
class Force {
public:
    
    /**@function operator()
     * @brief A zero force.
     * @param[in,out]     n   Node
     * @param[in]         t   time
     * @return A Point representing the zero vector.
     */
    virtual Point operator()(Node n, double t){
        (void)n;
        (void)t;  // No-op cast to silence compiler warnings
        return Point(0,0,0);
        
    }
    
    /** Destructor
     * Ensures that derived class destructors are also called */
    virtual ~Force() {}
};

/** @class GravityForce
 * @brief Applies a gravity force in the -z direction to a node.
 */
class GravityForce : public Force {
public:
    
    /**@function operator()
     * @brief Applies a gravity force in the -z direction.
     * @param[in,out]     n   Node
     * @param[in]         t   time
     * @return Point representing a gravity force vector
     */
    virtual Point operator()(Node n, double t) {
        (void)t; // No-op cast to silence compiler warnings
        return Point(0,0, n.value().mass * -grav);
    }
};

/** @class MassSpringForce
 * @brief Edges now mimick springs, with the appropriate reaction forces.
 */
class MassSpringForce : public Force {
public:
    
    /**@function operator()
     * @brief Applies a spring force.
     * @param[in,out]     n   Node
     * @param[in]         t   time
     * @return Point vector representing the net spring force on node n.
     * This operator iterates through all incident edges to this node,
     * and treats each as if it was a spring. It reads in each "springs"
     * rest length and spring constant, and then calculates the reaction
     * force on node n. Summing across all nodes, it returns the net
     * spring force on node n.
     */
    virtual Point operator()(Node n, double t) {
        (void)t; // No-op cast to silence compiler warnings
        Point force = Point(0,0,0);
        GraphType::IncidentIterator first = n.edge_begin();
        GraphType::IncidentIterator last = n.edge_end();
        Point disp = Point(0,0,0);
        while (first != last){
            disp = n.position() - (*first).node2().position();
            force += -(*first).value().K * disp/norm(disp) *
                            (norm(disp) - (*first).value().L);
            ++first;
        }
        return force;
    }
};

/** @class DampingForce
 * @brief Applies a damping force to a node.
 */
class DampingForce : public Force {
public:
    /**@function operator()
     * @brief Applies a damping force.
     * @param[in,out]     n   Node
     * @param[in]         t   time
     * @return Point representing the damping force on node n.
     * This operator() applies a constant damping force relative to
     * the velocity of the node. Force is always in the opposite
     * direction to the velocity of the node.
     */
    virtual Point operator()(Node n, double t) {
        (void)t; // No-op cast to silence compiler warnings
        return -damping_constant * n.value().vel;
    }
};

/** @struct CombinedForce
 * @brief Creates a combined force from a given series of individual forces.
 */
struct CombinedForce {
    /**@function CombinedForce
     * @brief Default constructor
     */
    CombinedForce(){
    }
    
    /**@function CombinedForce
     * @brief Constructor
     * @param[in]     a   Vector of force object pointers
     * @param[in]     t   time
     * Generates a CombinedForce object using the
     * provided vector of pointers to forces.
     */
    CombinedForce(std::vector<Force*> a){
        my_forces = a;
    }
    
    /**@function ~CombinedForce
     * @brief Destructor
     * Delete force objects on the heap
     */
    ~CombinedForce(){
        auto first = my_forces.begin();
        auto last = my_forces.end();
        while (first!= last){
            delete (*first);
            ++first;
        }
    }
    
    /**@function operator()
     * @brief Combines all forces
     * @param[in,out]     n   Node
     * @param[in]         t   time
     * @return Net force vector on node n
     * This operator() iterates through all forces provided
     * in the CombinedForce constructor, summing each force
     * and returning the net resulting force on node n.
     */
  template <typename NODE>
  Point operator()(NODE n, double t) {
      (void)t;
      // Need constraints to make this act like Problem1Force
      Point outputforce = Point(0,0,0);
      std::vector<Force*>::iterator first = my_forces.begin();
      std::vector<Force*>::iterator last = my_forces.end();
      while (first != last) {
          outputforce += (*(*first))(n,t);
          ++first;
      }
      return outputforce;
  }
    
private:
    std::vector<Force*> my_forces;
};

/**@function make_combined_force
 * @brief Combines two forces.
 * @param[in]     one         First force
 * @param[in]     two         Second force
 * @tparam[in]    force1  Type of first force
 * @tparam[in]    force2  Type of second force
 * @return A CombinedForce object
 * Generates a combined force object using the provided forces.
 */
template <typename force1, typename force2>
CombinedForce make_combined_force(force1 one, force2 two){
    // Copy force objects to the heap
    force1* first_force = new force1(one);
    force2* second_force = new force2(two);
    std::vector<Force*> Forces; // Vector of pointers
    Forces.push_back(first_force);
    Forces.push_back(second_force);
    return CombinedForce(Forces);
}

/**@function make_combined_force
 * @brief Combines three
 * @param[in]     one          First force
 * @param[in]     two          Second force
 * @param[in]     three     Three force
 * @tparam[in]    force1   Type of first force
 * @tparam[in]    force2   Type of second force
 * @tparam[in]    force3   Type of thirdforce
 * @return A CombinedForce object
 * Generates a combined force object using the provided forces.
 */
template <typename force1, typename force2, typename force3>
CombinedForce make_combined_force(force1 one, force2 two, force3 three){
    // Copy force objects to the heap
    force1* first_force = new force1(one);
    force2* second_force = new force2(two);
    force3* third_force = new force3(three);
    
    std::vector<Force*> Forces; // Vector of pointers
    Forces.push_back(first_force);
    Forces.push_back(second_force);
    Forces.push_back(third_force);
    return CombinedForce(Forces);
}

/** @struct Problem1Force
 * @brief Basic mass-spring force plus gravity force.
 */
struct Problem1Force {
  /** Return the force applying to @a n at time @a t.
   *
   * For HW2 #1, this is a combination of mass-spring force and gravity,
   * except that points at (0, 0, 0) and (1, 0, 0) never move. We can
   * model that by returning a zero-valued force. */
    
  /**@function operator()
   * @brief Applies mass-spring forces and gravity forces.
   * @param[in,out]     n   Node
   * @param[in]         t   time
   * @return Net force vector on node n
   * This operator() iterates through all nodes and applies a
   * mass-spring force and a gravity force to each.
   */
  template <typename NODE>
  Point operator()(NODE n, double t) {
    // Points at (0,0,0) and (1,0,0) never move. Return zero force
    if (n.position() == Point(0,0,0) ||
        n.position() == Point(1,0,0)){
        return Point(0,0,0);
    }

    // Each node has a number of incident edges
    // Each edge 
    Point force = Point(0,0, n.value().mass * -grav);
    
    GraphType::IncidentIterator first = n.edge_begin();
    GraphType::IncidentIterator last = n.edge_end();
    Point disp = Point(0,0,0);
    // Changed implementation to work with EdgeData structure
    while (first != last){
        disp = n.position() - (*first).node2().position();
        force += -(*first).value().K * disp/norm(disp) *
                        (norm(disp) - (*first).value().L);
        ++first;
    }
    (void)t;
      return force;
  }
};
