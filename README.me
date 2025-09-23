## Context

Programming in Catalyst, and more generally in the JAX library used by the Catalyst frontend,
requires certain programming paradigms that may not typically be encountered in Python programs.
Thinking about the ways users (have to) use the software we develop is quite important as
developers. In this task, we will explore how to solve an example problem in the JAX library
using some more advanced programming paradigms.


## Goal

The task consists of implementing a function to compute all permutations of a sequence of numbers.
For our purposes, we use *permutations* as defined by the
[itertools function](https://docs.python.org/3/library/itertools.html#itertools.permutations)
from the Python standard library, with `r=None`. The goal is to implement this function using the
JAX library in a jit-compatible manner. What this means is that we want most of the computation to
happen in the compiled code, and not in Python during the compilation/tracing process.


## Technical details

Requirements:
- The function should generally be written using functions from the JAX library acting on JAX
  arrays, but for computation that happens at compile time (such as shape calculations and Python
  datatype manipulations) other libraries can also be used.
- The function must be runnable when decorated with `jax.jit`.
- Generally, if loops are used to perform computation they must be included in the compiled program.
  Python control flow can be used in the meta-program executed in Python, but shouldn't perform any
  of the algorithmic computation.

Some resources that should be helpful are listed below, but generally everything in the JAX
documentation or even the Catalyst docs may be helpful in solving this task:
- https://docs.jax.dev/en/latest/notebooks/thinking_in_jax.html
- https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html
- https://docs.jax.dev/en/latest/jit-compilation.html
- https://docs.jax.dev/en/latest/control-flow.html
- https://docs.jax.dev/en/latest/jax.numpy.html

Hint: Keep the distinction between static computation in the Python meta-program and compiled
      computation in mind.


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
