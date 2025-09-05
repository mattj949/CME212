/**
 * @file subgraph.hpp
 * Implimentation file for viewing a subgraph from our Graph
 */


#include <fstream>
#include <iterator>
#include <stdlib.h>

#include "CME212/SFML_Viewer.hpp"
#include "CME212/Util.hpp"

#include "Graph.hpp"

/** An iterator that skips over elements of another iterator based on whether
 * those elements satisfy a predicate.
 *
 * Given an iterator range [@a first, @a last) and a predicate @a pred,
 * this iterator models a filtered range such that all i with
 * @a first <= i < @a last and @a pred(*i) appear in order of the original range.
 */
template <typename Pred, typename It>
class filter_iterator : private equality_comparable<filter_iterator<Pred,It>>
{
 public:
  // Get all of the iterator traits and make them our own
  using value_type        = typename std::iterator_traits<It>::value_type;
  using pointer           = typename std::iterator_traits<It>::pointer;
  using reference         = typename std::iterator_traits<It>::reference;
  using difference_type   = typename std::iterator_traits<It>::difference_type;
  using iterator_category = typename std::input_iterator_tag;

  // Constructor
  filter_iterator(const Pred& p, const It& first, const It& last)
      : p_(p), it_(first), end_(last) {
  }
  /** Dereferencing operator. */
  value_type operator*() const{
    return *it_;
  }
    
  /** Increment operator. */
  filter_iterator& operator++() {
    while (it_ != end_){
        ++it_;
        if (it_ == end_){ // At the end.
            break;
        }
        if (p_(*it_)){ // Predicate is true.
            break;
        }
    }
    return *this;
  }
    
  /** Equality operator. */
  bool operator==(const filter_iterator<Pred,It>& x) const{
    return this->it_ == x.getiterator();
  }
    
  /** Returns the It iterator beneath the filter_iterator. */
  It getiterator() const{
    return this->it_;
  }

 private:
  Pred p_;
  It it_;
  It end_;
};

/** Helper function for constructing filter_iterators. This deduces the type of
 * the predicate function and the iterator so the user doesn't have to write it.
 * This also allows the use of lambda functions as predicates.
 *
 * Usage:
 * // Construct an iterator that filters odd values out and keeps even values.
 * std::vector<int> a = ...;
 * auto it = make_filtered(a.begin(), a.end(), [](int k) {return k % 2 == 0;});
 */
template <typename Pred, typename Iter>
filter_iterator<Pred,Iter> make_filtered(const Iter& it, const Iter& end,
                                         const Pred& p) {
  return filter_iterator<Pred,Iter>(p, it, end);
}

/** Deletes nodes randomly, but with a probability slightly scaled by the euclidian distance away from
 * point <1, 0, -1> . Don't ask why... */
struct MyPredicate {
  template <typename NODE>
  bool operator()(const NODE& n) {
    return (rand() % 100 < (40 * (norm(n.position() - Point(1.0,0.0,-1.0))) ));
  }
};

/** Test predicate for HW1 #4 */
struct SlicePredicate {
  template <typename NODE>
  bool operator()(const NODE& n) {
    return n.position().x < 0;
  }
};
