# JAX Permutations (JIT-Compatible)
# JAX Permutations (JIT-Compatible)

This repository provides a JAX implementation of an `itertools.permutations` function that is JIT-compatible.

- **`jax_permutations.ipynb`** — Jupyter notebook version  
- **`jax_permutations.py`** — pure Python module version


## Brief Description

- The function computes **all permutations of a sequence of numbers**, matching
  [`itertools.permutations`](https://docs.python.org/3/library/itertools.html#itertools.permutations) with `r=None` from the Python standard library.
- The algorithm is based on index-cycle method in which elements are treated as unique based on their positions, not on their values. It generates permutations in lexicographic order using two helper arrays: 
      - Index: tracks the current ordering of positions.
      - Cycle: acts as counters to determine when to swap or rotate parts of the indices. 
      At each step, the cycle values are decremented to decide whether to swap two indices or to rotate a suffix. The swap advances the current position to its next choice and a rotation happens when a position has exhausted its choices. This continues until all permutations are produced.
- The algorithm is a practical variant of **lexicographic permutation generation** 
  (ref: Knuth, *The Art of Computer Programming*, Vol. 4, Fascicle 2: Generating All Tuples and Permutations).
- The time and space complexity of the algorithm is O(n·n!) where n is the size of the input array.
- It has been implemented in **JAX** for **`@jax.jit`** compatibility.
- The implementation uses **JAX array ops** and **JAX control flow**, so that it can be decorated with `@jax.jit`. 
- Any **meta-level work** that depends only on **static shapes** is done in Python, while **all algorithmic computation** runs inside the compiled program.
