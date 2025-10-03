
import math
import jax
import jax.numpy as jnp
from jax import lax

@jax.jit
def jax_permutations(a: jax.Array):

    n = a.shape[0]                                               # Length of input array

    if n == 0:
        return jnp.empty((1, 0), dtype=a.dtype)                  # Edge case(n = 0):When input array is empty, return one empty permutation
    
    index = jnp.arange(n, dtype=jnp.int32)                       # Current ordering of elements in array
    cycle  = jnp.arange(n, 0, -1, dtype=jnp.int32)               # Counter to rotate or swap the indices
    state0 = (jnp.int32(n-1), index, cycle, jnp.bool_(False))    # Initial state: i = n-1, swapped flag = false
    total = math.factorial(int(n))                               # Number of permutations
   
    # --- Inner loop : perform next permutation step
    def while_inner(state):
        i, index, cycle, s = state
        cycle = cycle.at[i].add(-1)                              # Decrement cycle counter at position i
        pred = (cycle[i] == 0)                                   # If cycle[i] == 0, rotate suffix and move left; Else swap and set swapped flag = true
                                                                 
        def rotate(st):                                          # Rotate index[i:] left by one
            i2, index2, cycle2, _ = st
            pos = jnp.arange(n, dtype=jnp.int32)
            src = jnp.where(
                pos < i2,
                pos,
                jnp.where(pos == jnp.int32(n - 1), i2, pos + 1)
            )
            index2 = index2[src]
            cycle2 = cycle2.at[i2].set(jnp.int32(n) - i2)         # Reset cycle at i2
            return (i2-1,                                         # Move left; swapped flag = false
                    index2,
                    cycle2,
                    jnp.bool_(False))
            
        def swap(st):                                             # Swap index[i] with index[-j]
            i2, index2, cycle2, _ = st
            j = cycle2[i2]
            posj = jnp.int32(n) - j          
            vi = index2[i2]
            vj = index2[posj]
            index2 = index2.at[i2].set(vj)
            index2 = index2.at[posj].set(vi)
            return(i2,                                            # Stay at same i; set swapped flag = True
                   index2,
                   cycle2,
                   jnp.bool_(True))
                                                                  # pass the updated state into lax.cond
        return lax.cond(pred, rotate, swap, (i, index, cycle, jnp.bool_(False))) 
    
    
    def inner_cond(state):                                        # Keep searching while i>=0 and dont swap yet
        i, _, _, s = state
        return (i >= 0) & (~s)
    
    # ---- Outer loop: iterate the next permutation step and record results
    out_idx = jnp.empty((total, n), dtype=jnp.int32).at[0].set(jnp.arange(n, dtype=jnp.int32))  # Buffer to hold permutations 

    carry0 = (state0, jnp.bool_(False), jnp.int32(0), out_idx)         # Outer carry: (state, done_flag, k, out_idx)
                                                                       # -state (evolving state), -done (algorithm termination flag)
                                                                       # -k (no. of permutations so far), out_idx (Output buffer)
    def outer_cond(carry):
        _, done, k, _ = carry
        return (~done) & (k < jnp.int32(total - 1))                    # Continue until algorithm signals done and until all rows are filled

    def while_outer(carry):
        st, _, k, out = carry
        i2, idx2, cyc2, swapped = lax.while_loop(inner_cond, while_inner, st) # Inner loop to produce the next permutation
        done = (~swapped) & (i2 < 0)                                   # When 'done' is true(no swap occured and i has fallen below 0), terminate the permutations
        k1 = k + jnp.int32(1)                                          # update k for next permutation indices
        out = out.at[k1].set(idx2)
        next_state = (jnp.int32(n - 1), idx2, cyc2, jnp.bool_(False))  # Reset i and swapped flag; keep updated index and cycle
        return (next_state, done, k1, out)

    _, _, _, out_idx = lax.while_loop(outer_cond, while_outer, carry0) # Drive the outer loop

    return a[out_idx]                                                  # Map index permutations to input array values

def main():
    x = jnp.array([1,2,3])
    y = jax_permutations(x)
    print(y)

if __name__ == "__main__":
    main()

