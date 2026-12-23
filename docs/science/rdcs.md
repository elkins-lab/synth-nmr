# Residual Dipolar Couplings (RDCs)

Before the late 1990s, NMR structures were determined almost exclusively using predominantly *local* restraints: NOEs (short distances) and J-Couplings (local dihedrals).

While these were sufficient for small, rigid globular proteins, they often failed to properly orient distinct domains relative to one another in multi-domain proteins or loose complexes. The lack of long-range, *global* orientational information was a severe limitation.

## The Dipolar Coupling Problem

The **Dipolar Coupling** is the direct magnetic interaction between two nuclear spins through space. Unlike the NOE (which is a relaxation effect *caused* by the dipolar interaction), the Dipolar Coupling itself is a massive energetic interaction (often $10,000 - 20,000 \text{ Hz}$ for a directly bonded N-H pair).

$$
D_{IS} \propto \frac{\gamma_I \gamma_S}{r_{IS}^3} (3\cos^2\theta - 1)
$$

Where $\theta$ is the angle the internuclear vector (e.g., the N-H bond) makes with the external magnetic field ($B_0$).

**The problem**: In a normal isotropic solution, proteins tumble randomly and uniformly in all directions. The time-average of $(3\cos^2\theta - 1)$ over all angles in a sphere is exactly **zero**. The massive dipolar couplings completely average out and disappear from the spectrum.

## The Breakthrough: Weak Alignment by Ad Bax

In 1997, **Ad Bax** and Nico Tjandra introduced a revolutionary concept: **Residual Dipolar Couplings** (RDCs).

They realized that if you placed the protein into a dilute, anisotropic liquid crystalline medium (like a dilute solution of bicelles or phage particles), the protein would no longer tumble perfectly randomly. Because of steric or electrostatic interactions with the oriented medium, the protein would adopt a very slight preference to align in a specific direction relative to the magnetic field.

Because the tumbling is no longer perfectly isotropic, the time-average of $(3\cos^2\theta - 1)$ is no longer zero, but a very small fraction of its static value (e.g., $10 - 20 \text{ Hz}$).

These smaller, **Residual** Dipolar Couplings can be easily measured as small splittings in the $J$-coupling peaks of a standard 2D HSQC spectrum.

Crucially, **RDCs provide global orientational restraints**. Every measured N-H RDC tells the researcher exactly what angle that specific peptide bond makes relative to the *single, global alignment frame* of the entire molecule, solving the domain-orientation problem definitively.

## The Alignment Tensor

To predict an RDC for a specific bond vector from a 3D structure, you must know the orientation of the **Alignment Tensor**—the mathematical description of how the protein globally prefers to align in the medium.

The tensor is described by two main scalar parameters defining its magnitude and shape:
-   **$D_a$ (Axial Component)**: The magnitude of the alignment (in Hz).
-   **$R$ (Rhombicity)**: The asymmetry of the alignment tensor ($R \in [0, 0.66]$).

$$
D_{\text{pred}}(\theta, \phi) = D_a \left[ (3\cos^2\theta - 1) + \frac{3}{2} R (\sin^2\theta \cos 2\phi) \right]
$$

---

## `synth-nmr` Implementation

`synth-nmr` calculates the theoretical RDCs for the backbone Amide N-H vectors by mapping the Cartesian coordinates onto a simulated alignment tensor.

### Function: `calculate_rdcs`

```python
from synth_nmr import calculate_rdcs

# For a given theoretical alignment tensor (determined experimentally or estimated),
# simulate what the residual dipolar couplings should be.
rdcs = calculate_rdcs(
    structure,
    Da=10.0, # Axial magnitude (Hz)
    R=0.5    # Rhombicity parameter
)

print(rdcs[15]) # Output: -4.2 Hz
```

In automated structure pipelines, these calculated values are compared against experimentally measured splittings to refine the global fold of the generated structures.

## The Inverse Problem: Fitting the Alignment Tensor

`calculate_rdcs` runs forwards: it assumes a tensor and predicts couplings. An experimentalist has the opposite problem. They have *measured* RDCs and a structure, and they want the tensor that best explains the measurements. The quality of that best fit is a test of the structure itself, because no tensor can make a wrong fold agree with the data.

### A Linear Problem in Disguise

The RDC depends non-linearly on the tensor's orientation and shape, but it is **linear in the elements of the tensor written in the molecule's own frame** (Losonczi et al., 1999). For a unit bond vector $\mathbf{v} = (x, y, z)$:

$$
D = \mathbf{v}^\mathsf{T} \mathbf{A}\, \mathbf{v}
$$

$\mathbf{A}$ is symmetric and traceless ($A_{zz} = -A_{xx} - A_{yy}$), so it has five independent elements. Expanding gives one linear equation per measured RDC:

$$
D_i = A_{xx}(x_i^2 - z_i^2) + A_{yy}(y_i^2 - z_i^2) + 2A_{xy}\,x_i y_i + 2A_{xz}\,x_i z_i + 2A_{yz}\,y_i z_i
$$

Stacking $N$ of these gives $\mathbf{M}\mathbf{a} = \mathbf{D}$, where $\mathbf{M}$ is the $N \times 5$ matrix of direction-cosine terms and $\mathbf{a}$ holds the five elements. It is solved by least squares through the singular value decomposition of $\mathbf{M}$. No starting guess or iterative search is needed, and the solution is the global optimum.

$\mathbf{A}$ is the Saupe order matrix scaled by the bond's dipolar coupling constant, so it is in Hz. That is why the fit needs no bond length or gyromagnetic ratios.

### From the Tensor to $D_a$, $R$ and Orientation

Diagonalising $\mathbf{A}$ gives its principal values and principal axes. Writing the forward equation above in this form shows that, in the principal axis system,

$$
A_{zz} = 2D_a, \qquad A_{xx} = -D_a\left(1 - \tfrac{3}{2}R\right), \qquad A_{yy} = -D_a\left(1 + \tfrac{3}{2}R\right)
$$

so, with the axes ordered $|A_{xx}| \le |A_{yy}| \le |A_{zz}|$,

$$
D_a = \frac{A_{zz}}{2}, \qquad R = \frac{A_{xx} - A_{yy}}{3 D_a}
$$

The eigenvectors give the orientation of the principal axes in the molecule, reported as a rotation matrix and as ZYZ Euler angles. Because each axis and its negative describe the same tensor, four sets of Euler angles are equally valid. When $R = 0$ the $x$ and $y$ axes are not defined. When $R = 2/3$ the $y$ and $z$ principal values are equal and opposite, so the sign of $D_a$ is not defined either.

### How Good Is the Fit?

The **Q-factor** (Cornilescu et al., 1998) compares the misfit to the size of the data:

$$
Q = \frac{\mathrm{rms}(D_{\text{exp}} - D_{\text{calc}})}{\mathrm{rms}(D_{\text{exp}})}
$$

As a rough guide, well-refined structures give $Q$ of about 0.2 or less against independent data, and values above about 0.4 commonly point to a poor structure, a mis-assignment or internal motion. The Pearson correlation $r$ and the RMSD in Hz are reported as well.

Two cautions apply:

- **Five RDCs fit anything.** With five equations and five unknowns the fit is always exact ($Q = 0$), which says nothing about the structure. Fewer than five cannot determine the tensor at all, and `fit_alignment_tensor` refuses them. In practice one wants many times more RDCs than parameters.
- **Geometry matters.** If the bond vectors are all parallel, or all lie in one plane, some combination of tensor elements is unconstrained and the fit is refused. Vectors clustered near one direction, as in a single straight helix, give a fit that is technically determined but poorly conditioned. The reported `condition_number` (largest over smallest singular value of $\mathbf{M}$) flags this: the tensor can then be badly wrong even when $Q$ looks good.

### Function: `fit_alignment_tensor`

```python
from synth_nmr import fit_alignment_tensor

# measured: {residue_id: RDC in Hz}, e.g. parsed from a BMRB entry
fit = fit_alignment_tensor(structure, measured)

print(fit.Da, fit.R)          # axial component (Hz) and rhombicity
print(fit.euler_angles)       # orientation of the principal axes (degrees, ZYZ)
print(fit.q_factor)           # goodness of fit
print(fit.back_calculated)    # {residue_id: RDC predicted by the fitted tensor}
```

The fit uses the same residue selection and the same tensor convention as `calculate_rdcs`, so the two round-trip. RDCs generated by `calculate_rdcs` with a given $D_a$ and $R$ fit back to those values, and rotating the structure into the fitted principal axis frame with `fit.rotation.T` and calling `calculate_rdcs(structure, fit.Da, fit.R)` reproduces `fit.back_calculated`.

### References

- Losonczi, J. A., Andrec, M., Fischer, M. W. F. & Prestegard, J. H. (1999). Order matrix analysis of residual dipolar couplings using singular value decomposition. *J. Magn. Reson.* 138, 334–342.
- Cornilescu, G., Marquardt, J. L., Ottiger, M. & Bax, A. (1998). Validation of protein structure from anisotropic carbonyl chemical shifts in a dilute liquid crystalline phase. *J. Am. Chem. Soc.* 120, 6836–6837.
