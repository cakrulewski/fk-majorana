# Fermionic Hamiltonians in One Dimension

Can gradient descent rediscover the interacting classification of fermionic topological phases?

**[See the interactive summary here](https://cakrulewski.github.io/majorana-learning/)**.

A single copy of the Majorana chain with time-reversal symmetry cannot be deformed to a trivial chain without
closing the energy gap or breaking the symmetry. Without interactions, the same is true for any
number of copies. Fidkowski and Kitaev showed that interactions change this: a stack of *eight*
chains becomes trivial.

Here, we use differentiable programming to recover this result. We give the computer the symmetry class
and a starting point and let it search for the interactions and for the path between the two phases.

## Results

- **Eight chains.** Starting from random couplings, training finds a gapped, symmetric path for 8 chains.
  For fewer chains, no path of this kind exists: the decoupled end is always degenerate.
- **The best interaction.** Training finds Fidkowski and Kitaev's interaction $W$, up to a change of
  basis. We prove that no quartic interaction of the same norm on eight Majoranas has a larger gap.
- **A better path.** The learned path has an adiabatic time 2.6 times shorter than Fidkowski and
  Kitaev's, and 2.1 times shorter than a later path by Verresen, Moessner, and Pollmann. In a simulation
  of the Schrödinger equation, it reaches 99% fidelity 2.3 times faster than either, with the speed
  adapted to each path. This is assuming the sum of squared coefficients in the Hamiltonian is fixed;
  with other norms the improvement is smaller, between 1.2 and 2 times.
- **Other symmetries.** For seven symmetry groups $E_{\ell,k}$ (as defined by Debray--Krulewski--Stehouwer),
  training finds the number of copies needed to open a gap. In all six cases that need interactions, the
  simplest interaction it finds has the same pattern of terms as $W$.

The classification (i.e. the number of copies required to make the system trivializable) is known,
and what we explore here is how much of it machine learning can find with little guidance. Finding a gap 
or trivializing path is constructive, putting an upper bound on classifications, while failing to find one 
is only evidence and not a proof that no path exists.

## Notebooks

In reading order:

1. `majorana_operators`: setting up Majorana operators as matrices.
2. `quartic_interactions`: the allowed interactions, and Fidkowski and Kitaev's $W$.
3. `learning_gaps`: learning an interaction with a large gap.
4. `identifying_W`: showing that the learned interaction is $W$ in another basis, and that its gap
   is the largest possible.
5. `fk_path`: Fidkowski and Kitaev's path from the trivial to the nontrivial phase.
6. `learning_paths`: learning a better path, and testing it with the Schrödinger equation.
7. `learning_paths_2`: learning the path with an unknown end and an unknown number of chains.
8. `symmetric_interactions`: learning the number of copies needed for other symmetry groups.

Functions shared between notebooks are in `fk.py`.

## Running the notebooks

```
pip install torch matplotlib jupyter
jupyter lab
```

Open the notebooks from this folder, so that they can find `fk.py`. A GPU is not needed.

## References

- L. Fidkowski and A. Kitaev, *The effects of interactions on the topological classification of free
  fermion systems*, [10.1103/PhysRevB.81.134509](https://doi.org/10.1103/PhysRevB.81.134509)
- R. Queiroz, E. Khalaf and A. Stern, *Dimensional hierarchy of fermionic interacting topological
  phases*, [10.1103/PhysRevLett.117.206405](https://doi.org/10.1103/PhysRevLett.117.206405)
- A. Debray, C. Krulewski and L. Stehouwer, *Unraveling the Bott spiral*,
  [arXiv:2605.00316](https://arxiv.org/abs/2605.00316)
- A. T. Rezakhani, W.-J. Kuo, A. Hamma, D. A. Lidar and P. Zanardi, *Quantum adiabatic
  brachistochrone*, [arXiv:0905.2376](https://arxiv.org/abs/0905.2376)
- C. De Grandi, V. Gritsev and A. Polkovnikov, *Quench dynamics near a quantum critical point:
  application to the sine-Gordon model*, [arXiv:0910.0876](https://arxiv.org/abs/0910.0876)
- R. Verresen, R. Moessner and F. Pollmann, *One-dimensional symmetry protected topological phases and
  their transitions*, [PhysRevB.96.165124](https://doi.org/10.1103/PhysRevB.96.165124)