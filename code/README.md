# JAX Permutations (JIT-Compatible)

This folder contains two implementations of a jit-compatible `itertools.permutations` function.

- **`jax_permutations.ipynb`** — a Jupyter notebook
- **`jax_permutations.py`** — a pure Python module

## Brief Description

- The function computes **all permutations of a sequence of numbers**, matching
  [`itertools.permutations`](https://docs.python.org/3/library/itertools.html#itertools.permutations) with `r=None` from the Python standard library.
- It has been implemented in **JAX** for **`@jax.jit`** compatibility.
- The implementation uses **JAX array ops** and **JAX control flow**, so that it can be decorated with `@jax.jit`. 
- Any **meta-level work** that depends only on **static shapes** is done in Python, while **all algorithmic computation** runs inside the compiled program.