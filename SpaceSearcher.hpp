#pragma once
/** @file SpaceSearcher.hpp
 * @brief Define the SpaceSearcher class for making efficient spatial searches.
 */

#include <algorithm>
#include <functional>
#include <vector>

#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/sort.h>
#include <thrust/tuple.h>

#include "CME212/BoundingBox.hpp"
#include "CME212/Point.hpp"
#include "CME212/Util.hpp"

#include "MortonCoder.hpp"

/** @class SpaceSearcher
 * @brief Class for making spatial searches, which uses the MortonCoder
 *        class as a backend.
 *
 * Given a range of data items and a mapping between these
 * data items and Points, the SpaceSearcher class can be used to quickly
 * iterate over data items which are contained (or almost conatined) inside
 * any given BoundingBox.
 *
 * See "space_search_test.cpp" for a usage example.
 */
template <typename T, int L = 7>
class SpaceSearcher
{
 private:
  // Implementation types

  /** The number of levels in the MortonCoder. This controls the "accuracy" of
   * the searching iterators (10 -- high accuracy, 1 -- low accuracy), but
   * can also impose more expensive searching.
   */
  static constexpr int NumLevels = L;
  /** Type of MortonCoder. */
  using MortonCoderType = MortonCoder<NumLevels>;
  /** Type of the Morton codes. */
  using code_type = typename MortonCoderType::code_type;
  /** Helper struct: (code_type,T) pair */
  struct morton_pair;

 public:

  ////////////////////////////////////
  // TYPE DEFINITIONS AND CONSTANTS //
  ////////////////////////////////////

  /** The type of values that are stored and returned in the spacial search */
  using value_type = T;

  /** Type of iterators, which iterate over items inside a BoundingBox. */
  struct NeighborhoodIterator;

  /** Synonym for NeighborhoodIterator */
  using iterator       = NeighborhoodIterator;
  using const_iterator = NeighborhoodIterator;

 public:
    
 ///
 /// Helper functors for SpaceSearcher class constructors:
 ///
    
  /** Helper functor to generate Morton Codes */
  struct codehelper : public thrust::unary_function<Point, code_type>{
    MortonCoderType* mc;
        
    /** Constructor takes in a pointer to our Morton Coder
     *@param[in]    input       Pointer to MortonCoderType object */
    codehelper(MortonCoderType* input): mc{input} {}
        
    /** Operator returns the morton_code of point p.
     *@param[in]    p       point object */
    code_type operator()(Point p){
        return mc->code(p);
    }
  };
    
  /** Helper functor which applies provided lambda function to
   * the first constructor to objects of type T, to retrieve their point. */
  template <typename T2Point>
  struct node2point : public thrust::unary_function<T, Point>{
        std::function<Point(T&)> function;
        
    /** Constructor
     * @param[in]   f_in    Function to apply to type T */
    node2point(const T2Point f_in) : function(f_in) {}
        
    /**@function Operator()
     * @brief Applies struct function to objects of type T.
     * @param[in]   in      Reference to an object of type T */
    Point operator()(T& in){
        return function(in);
    }
  };
    
  /** Generates morton_pairs from thrust::tuples*/
  struct helper {
    /**@function Operator()
     * @brief Generates a morton_pair
     * @param[in]    input   Thrust tuple of size 2 with code_type and type T */
    morton_pair operator()(thrust::tuple<code_type, T> input){
        return morton_pair(input);
    }
  };
    
  /////////////////
  // CONSTRUCTOR //
  /////////////////

  /** @brief SpaceSearcher Constructor.
   *
   * For a range of data items of type @a T given by [@a first, @a last)
   * and a function object @a t2p that maps between data items and @a Points, we
   * arrange the data along a space filling curve which allows all of the data
   * contained withing a given bounding box to be iterated over in less than
   * linear time.
   *
   * @param[in] bb      The "parent" bounding box which this SpaceSearcher
   *                      functions within. All data and queries should
   *                      be contained within.
   * @param[in] first Iterator to first data item of type @a T.
   * @param[in] last   Iterator to one past the last data item.
   * @param[in] t2p     A functor that maps data items to @a Points.
   *                      Provides an interface equivalent to
   *                        Point t2p(const T& t) const
   *
   * @pre For all i in [@a first,@a last), @a bb.contains(@a t2p(*i)).
   */
  template <typename TIter, typename T2Point>
  SpaceSearcher(const Box3D& bb,
            TIter first, TIter last, T2Point t2p) : mc_(MortonCoderType(bb)) {

    // Point iterators:
    auto point_first = first;
    auto point_last = last;
    typedef thrust::transform_iterator<node2point<T2Point>,
                                                        TIter> PointIterator;
    PointIterator point_begin = thrust::make_transform_iterator(point_first,
                                                    node2point<T2Point>(t2p));
    PointIterator point_end = thrust::make_transform_iterator(point_last,
                                                    node2point<T2Point>(t2p));
     
    // Code iterators:
    typedef thrust::transform_iterator<codehelper,
                                                PointIterator> CodeIterator;
    auto code_begin = thrust::make_transform_iterator(point_begin,
                                                        codehelper(&mc_));
    auto code_end = thrust::make_transform_iterator(point_end,
                                                      codehelper(&mc_));
      
    // Type of the tuple of these iterators
    typedef thrust::tuple<CodeIterator, TIter> IteratorTuple;
      
    // Type of the Zip Iterator
    typedef thrust::zip_iterator<IteratorTuple> ZipIterator;
      
    // Morton codes and nodes
    auto zip_first = first;
    auto zip_last = last;
    ZipIterator begin_iter(thrust::make_tuple(code_begin, zip_first));
    ZipIterator end_iter(thrust::make_tuple(code_end, zip_last));
      
    // Turns morton codes and nodes into morton_pairs
    // morton_pair constructor takes in a tuple of code_type and T (node)
    auto first_morton = thrust::make_transform_iterator(begin_iter, helper());
    auto last_morton = thrust::make_transform_iterator(end_iter, helper());
      
    // Range Construct
    std::vector<morton_pair> z2_data_(first_morton, last_morton);
    z_data_ = std::move(z2_data_);
      
    sort();
      
    // NOTE: I tried delegating to the second constructor, but then the
    // nodes didn't show up in the viewer... I tried a number of work-arounds
    // but to no avail... bummer.
  }
    
  /** @brief SpaceSearcher Constructor.
   *
   * For a range of data items of type @a T given by [@a tfirst, @a tlast)
   * and a corresponding range of @a Points given by [@a pfirst, @a plast),
   * we arrange the data along a space filling curve which allows all of the
   * data contained withing a given bounding box to be iterated over in less
   * than linear time.
   *
   * @param[in] bb      The "parent" bounding box which this SpaceSearcher
   *                      functions within. All data and queries should
   *                      be contained within.
   * @param[in] tfirst  Iterator to first data item of type T.
   * @param[in] tlast   Iterator to one past the last data item.
   * @param[in] pfirst  Iterator to first Point corresponding to the position
   *                      of the first data item, *tfirst.
   * @param[in] tlast   Iterator to one past the last @a Point.
   *
   * @pre std::distance(tfirst,tlast) == std::distance(pfirst,plast).
   * @pre For all i in [@a pfirst,@a plast), bb.contains(*i).
   */
  template <typename TIter, typename PointIter>
  SpaceSearcher(const Box3D& bb,
                TIter first, TIter last,
                PointIter pfirst, PointIter plast) : mc_(MortonCoderType(bb)){
      
    // Code iterators:
    typedef thrust::transform_iterator<codehelper,
                                                PointIter> CodeIterator;
    auto code_begin = thrust::make_transform_iterator(pfirst,
                                                        codehelper(&mc_));
    auto code_end = thrust::make_transform_iterator(plast,
                                                      codehelper(&mc_));
      
    // Type of the tuple of these iterators
    typedef thrust::tuple<CodeIterator, TIter> IteratorTuple;
      
    // Type of the Zip Iterator
    typedef thrust::zip_iterator<IteratorTuple> ZipIterator;
      
    // Morton codes and nodes
    auto zip_first = first;
    auto zip_last = last;
    ZipIterator begin_iter(thrust::make_tuple(code_begin, zip_first));
    ZipIterator end_iter(thrust::make_tuple(code_end, zip_last));
      
    // Turns morton codes and nodes into morton_pairs
    // morton_pair constructor takes in a tuple of code_type and T (node)
    auto first_morton = thrust::make_transform_iterator(begin_iter, helper());
    auto last_morton = thrust::make_transform_iterator(end_iter, helper());
      
    // Range Construct
    std::vector<morton_pair> z2_data_(first_morton, last_morton);
    z_data_ = std::move(z2_data_);
      
    sort();
  }
    
  /**@function Sort()
   * Uses a parallelized sort algorithm from the thrust library
   * @post  SpaceSearcher's z_data_ object is now sorted
   *        based on code_type values.
   */
  void sort(){
    thrust::sort(thrust::omp::par, z_data_.begin(), z_data_.end());
  }
    

  ///////////////
  // Accessors //
  ///////////////

  /** The bounding box this SpaceSearcher functions within. */
  Box3D bounding_box() const {
    return mc_.bounding_box();
  }

  //////////////
  // Iterator //
  //////////////

  /** @class SpaceSearcher::NeighborhoodIterator
   * @brief NeighborhoodIterator class for data items. A forward iterator.
   *
   * Iterates over data items of type @a T contained
   * within epsilon of a given bounding box.
   */
  struct NeighborhoodIterator {
    using value_type        = T;
    using pointer           = T*;
    using reference         = T&;
    using difference_type   = std::ptrdiff_t;
    using iterator_category = std::forward_iterator_tag;

    // Default constructor
    NeighborhoodIterator() = default;

    // Iterator operators
    const value_type& operator*() const {
      return (*i_).value_;
    }
    NeighborhoodIterator& operator++() {
      ++i_; fix();
      return *this;
    }
    bool operator==(const NeighborhoodIterator& other) const {
      return i_ == other.i_;
    }
    bool operator!=(const NeighborhoodIterator& other) const {
      return !(*this == other);
    }

   private:
    friend SpaceSearcher;
    using MortonIter = typename std::vector<morton_pair>::const_iterator;
    // RI: i_ == end_ || MortonCoderType::is_in_box(*i_, min_, max_)
    MortonIter i_, end_;
    code_type min_, max_;
    NeighborhoodIterator(MortonIter i, MortonIter end,
                         code_type min, code_type max)
        : i_(i), end_(end), min_(min), max_(max) {
      fix();
            
    }
    // @post RI
    void fix() {
      while (i_ < end_) {
        code_type c = MortonCoderType::advance_to_box(*i_, min_, max_);
        if (c == *i_) break;
        i_ = std::lower_bound(i_, end_, c);
      }
    }
  };

  /** Iterator to the first item contained
   *   within some epsilon of a bounding box.
   * @param bb The bounding box to iterate over.
   * @pre bounding_box.contains(bb)
   */
  const_iterator begin(const Box3D& bb) const {
    assert(bounding_box().contains(bb));
    code_type morton_min = mc_.code(bb.min());
    code_type morton_max = mc_.code(bb.max());
    auto mit_end = std::lower_bound(z_data_.begin(), z_data_.end(), morton_max);
    return NeighborhoodIterator(z_data_.begin(), mit_end, morton_min, morton_max);
  }

  /** Iterator to one-past-the-last item contained
   *   within some epsilon of a bounding box.
   * @param bb The bounding box to iterate over.
   * @pre bounding_box.contains(bb)
   */
  const_iterator end(const Box3D& bb) const {
    assert(bounding_box().contains(bb));
    code_type morton_min = mc_.code(bb.min());
    code_type morton_max = mc_.code(bb.max());
    auto mit_end = std::lower_bound(z_data_.begin(), z_data_.end(), morton_max);
    return NeighborhoodIterator(mit_end, mit_end, morton_min, morton_max);
  }

 private:

  // MortonCoder instance associated with this SpaceSearcher.
  MortonCoderType mc_;

  /** A (code_type,value_type) pair that can be used as a MortonCode */
  struct morton_pair {
    code_type code_;
    value_type value_;
      
    /**Cast operator to treat a morton_pair as a code_type in std::algorithms */
    operator const code_type&() const { return code_; }
    
    /** Comparison operator which allows us to use the thrust::sort algorithm
     * @param[in]   b   morton_pair with which to compare codes */
    bool operator<(morton_pair& b){
        return this->code_ < b.code_;
    }
      
    /** Constructor
     * @param[in]   input   A thrust::tuple with types code_type and T. */
    morton_pair(thrust::tuple<code_type, T> input){
        code_ = thrust::get<0>(input);
        value_ = thrust::get<1>(input);
    }
  };

  // Pairs of Morton codes and data items of type T.
  // RI: std::is_sorted(z_data_.begin(), z_data_.end())
  std::vector<morton_pair> z_data_;
};
