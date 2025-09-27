# JAX Permutations (JIT-Compatible)
# JAX Permutations (JIT-Compatible)

This repository provides a JAX implementation of an `itertools.permutations` function that is JIT-compatible.

- **`jax_permutations.ipynb`** — Jupyter notebook version  
- **`jax_permutations.py`** — pure Python module version


## Brief Description

- The function computes **all permutations of a sequence of numbers**, matching
  [`itertools.permutations`](https://docs.python.org/3/library/itertools.html#itertools.permutations) with `r=None` from the Python standard library.
- It has been implemented in **JAX** for **`@jax.jit`** compatibility.
- The implementation uses **JAX array ops** and **JAX control flow**, so that it can be decorated with `@jax.jit`. 
- Any **meta-level work** that depends only on **static shapes** is done in Python, while **all algorithmic computation** runs inside the compiled program.
