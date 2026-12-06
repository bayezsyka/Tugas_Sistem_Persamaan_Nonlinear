# Numerical Methods for Nonlinear Systems

A Python and NumPy exercise that compares four iterative methods on a two-variable nonlinear system: Jacobi and Seidel fixed-point iteration, Newton-Raphson, and Broyden's method. The script prints each iteration and summarizes the final estimates and iteration counts.

## Run locally

With Python 3 and NumPy installed, run:

```sh
python Metnum.py
```

The equations and starting values are defined in [`Metnum.py`](Metnum.py). With the supplied starting values, Jacobi produces `nan`; the other three methods converge near `(2, 3)`.
