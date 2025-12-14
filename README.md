## Context

In this repository we will explore how to solve an example problem in the JAX library
using some advanced programming paradigms. It provides a JAX implementation of an `itertools.permutations` function that is JIT-compatible.

- **`jax_permutations.ipynb`** — Jupyter notebook version  
- **`jax_permutations.py`** — pure Python module version


## Technical Details

- The function computes **all permutations of a sequence of numbers**, matching
  [`itertools.permutations`](https://docs.python.org/3/library/itertools.html#itertools.permutations) with `r=None` from the Python standard library. The goal is to implement this function using the
JAX library in a jit-compatible manner. What this means is that we want most of the computation to
happen in the compiled code, and not in Python during the compilation/tracing process.

- The algorithm is based on index-cycle method in which elements are treated as unique based on their positions, not on their values. It generates permutations in lexicographic order using two helper arrays: 
      - Index: tracks the current ordering of positions.
      - Cycle: acts as counters to determine when to swap or rotate parts of the indices. 
      At each step, the cycle values are decremented to decide whether to swap two indices or to rotate a suffix. The swap advances the current position to its next choice and a rotation happens when a position has exhausted its choices. This continues until all permutations are produced.
- The algorithm is a practical variant of **lexicographic permutation generation** 
  (ref: Knuth, *The Art of Computer Programming*, Vol. 4, Fascicle 2: Generating All Tuples and Permutations).
- The time and space complexity of the algorithm is O(n·n!) where n is the size of the input array. The implementation produces all n! permutations of an array of length n. 
**Time Complexity:** The total runtime for generating n! permutations is O(n⋅n!). Explanation: For each permutation of length n, the runtime is O(n). This is because the runtime majorly depends on three things:  updating the index/cycle array in swap operation which is O(1), updating the index/cycle array in rotation operation which is O(n), and writing out the n elements in an output array which costs O(n). Combining these gives O(n) work per permutation, which results in a total runtime of O(n⋅n!). 
**Space Complexity:** The implementation stores all permutations in an output array of shape (n!,n). Each of the n! rows has length n, so the total storage grows linearly with both the number of permutations and their size. The index and cycle arrays only require O(n) extra space, which is negligible compared to the output. Therefore, the space complexity is O(n⋅n!)
With JAX, the first call incurs a one-time compile cost while subsequent calls for the same n size reuse the compiled executable and pay only executable time.

- It has been implemented in **JAX** for **`@jax.jit`** compatibility.
- The implementation uses **JAX array ops** and **JAX control flow**, so that it can be decorated with `@jax.jit`. 
- Any **meta-level work** that depends only on **static shapes** is done in Python, while **all algorithmic computation** runs inside the compiled program.



## Example

```py
@jax.jit
def jax_permutations(a: jax.Array):
    ...

>>> jax_permutations(jnp.array([1, 2, 3]))
[[1 2 3]
 [1 3 2]
 [2 1 3]
 [2 3 1]
 [3 1 2]
 [3 2 1]]
```
