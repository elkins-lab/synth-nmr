# Pseudocontact Shifts (Paramagnetic NMR)

NOEs and J-couplings are short-range: an NOE fades beyond about 5–6 Å, and a J-coupling reports on a few bonds. RDCs give orientations but no distances. None of these can say where a ligand sits on a large protein, or how far apart two domains are, when the answer is tens of ångströms.

An unpaired electron solves this. Its magnetic moment is about 658 times that of a proton, so its influence on nearby nuclei reaches much further than any nucleus–nucleus interaction. Most proteins have no unpaired electrons, so one is attached on purpose: a **lanthanide ion** held by a binding peptide or a chemical tag on a cysteine, or a **nitroxide spin label**.

## Two Paramagnetic Effects

-   **Pseudocontact shifts (PCS)** come from a paramagnetic centre whose magnetic susceptibility is *anisotropic*: its time-averaged electron moment is larger along some directions than others. Most lanthanides (Tb³⁺, Dy³⁺, Tm³⁺, Yb³⁺ and others) are like this. The dipolar field of that anisotropic moment shifts every nearby nucleus by an amount that depends on its distance *and direction* from the centre. PCS are measurable 40 Å or more away.
-   **Paramagnetic relaxation enhancements (PRE)** come from any unpaired electron, including isotropic ones such as Gd³⁺ or a nitroxide. They broaden peaks rather than shifting them, with a steep $1/r^6$ distance dependence.

`synth-nmr` currently predicts PCS.

## The Pseudocontact Shift

A PCS is measured as the difference between two spectra of the same sample: one with a paramagnetic lanthanide bound, and a diamagnetic reference with a similar ion that has no unpaired electrons (La³⁺, Lu³⁺ or Y³⁺):

$$
\Delta\delta^{\text{PCS}} = \delta^{\text{para}} - \delta^{\text{dia}}
$$

In the point-dipole approximation (McConnell & Robertson, 1958; Bertini, Luchinat & Parigi, 2002), a nucleus at distance $r$ from the paramagnetic centre, at polar angles $\theta$ and $\phi$ in the principal axis frame of the susceptibility tensor, is shifted by

$$
\Delta\delta^{\text{PCS}} = \frac{1}{12\pi r^3} \left[ \Delta\chi_{\text{ax}} \left(3\cos^2\theta - 1\right) + \frac{3}{2}\, \Delta\chi_{\text{rh}} \sin^2\theta \cos 2\phi \right]
$$

where

-   $\Delta\chi_{\text{ax}} = \chi_{zz} - \tfrac{1}{2}(\chi_{xx} + \chi_{yy})$ is the **axial** anisotropy of the magnetic susceptibility tensor $\boldsymbol{\chi}$,
-   $\Delta\chi_{\text{rh}} = \chi_{xx} - \chi_{yy}$ is its **rhombic** anisotropy,
-   $r$, $\theta$ and $\phi$ locate the nucleus relative to the paramagnetic centre.

With $\Delta\chi$ in m³ (SI) and $r$ in m, the shift is dimensionless; multiplied by $10^6$ it is in ppm. Lanthanide $\Delta\chi$ values are a few to a few tens of $10^{-32}\ \text{m}^3$, which is why the literature, and `synth-nmr`, quote them in that unit. Gd³⁺ is isotropic ($\Delta\chi = 0$) and so produces PREs but no PCS.

### The Same Shape as an RDC

The angular part is identical to the RDC equation (see [RDCs](rdcs.md)). Both are a traceless tensor projected onto a direction: for an RDC the internuclear bond vector, for a PCS the vector from the metal to the nucleus. The two differ in that the PCS also carries the $1/r^3$ distance factor, so it reports position as well as orientation.

As for RDCs, the angular form can be written as a tensor product that needs no angles:

$$
\Delta\delta^{\text{PCS}} = \frac{\mathbf{r}^{\mathsf{T}} \boldsymbol{\Delta\chi}\, \mathbf{r}}{4\pi r^5}
$$

where $\boldsymbol{\Delta\chi}$ is the traceless part of $\boldsymbol{\chi}$. In its principal axis frame it is diagonal, with $\Delta\chi_{zz} = \tfrac{2}{3}\Delta\chi_{\text{ax}}$, $\Delta\chi_{xx} = -\tfrac{1}{3}\Delta\chi_{\text{ax}} + \tfrac{1}{2}\Delta\chi_{\text{rh}}$ and $\Delta\chi_{yy} = -\tfrac{1}{3}\Delta\chi_{\text{ax}} - \tfrac{1}{2}\Delta\chi_{\text{rh}}$. `synth-nmr` evaluates this form, which has no special cases at the poles.

### Reading a PCS

-   **Sign.** With the convention above, a positive $\Delta\chi_{\text{ax}}$ shifts nuclei along the principal $z$ axis to *higher* ppm and nuclei in the equatorial plane to *lower* ppm. The sign of $3\cos^2\theta - 1$ changes at the **magic angle**, $\theta = 54.7°$, so the PCS forms two positive lobes along $\pm z$ and a negative band around the equator. A wrong sign convention flips every lobe and silently places the metal in the wrong place, so it is worth checking against a known case.
-   **Distance.** A PCS falls off as $1/r^3$: halving the distance multiplies it by eight. The slow decay is what makes PCS long-range.
-   **Nucleus type.** The PCS in ppm depends only on position, not on which nucleus is observed. An amide $^1$H and its $^{15}$N, about 1 Å apart, receive almost the same PCS in ppm, so in an $^1$H–$^{15}$N HSQC each peak moves along a line of slope one (in ppm). This makes PCS easy to assign.

### Limitations of the Point-Dipole Model

The equation treats the unpaired electron as a point at the metal. Within a few ångströms of the metal, the electron's spread over the coordinating ligands matters, and **contact shifts** (from unpaired spin density reaching the nucleus through bonds) add to the PCS. Peaks close to the metal are also broadened beyond detection by paramagnetic relaxation. PCS are therefore most useful, and most reliable, from about 10 Å outwards.

The model also leaves out residual anisotropic chemical shifts and the partial alignment that a strongly anisotropic lanthanide induces in the magnetic field. Both are small corrections in most protein work.

---

## `synth-nmr` Implementation

### Function: `calculate_pcs`

```python
from synth_nmr import calculate_pcs

pcs = calculate_pcs(
    structure,
    metal_position=[12.4, -3.1, 8.7],  # Angstrom, in the structure's frame
    delta_chi_ax=20.0,                 # x 10^-32 m^3
    delta_chi_rh=6.0,                  # x 10^-32 m^3
    euler_angles=(30.0, 60.0, 90.0),   # ZYZ, degrees
)

print(pcs["A"][42]["H"])  # PCS of residue 42's amide proton, in ppm
```

-   **Units.** Coordinates and `metal_position` are in Å, `delta_chi_ax` and `delta_chi_rh` are in $10^{-32}\ \text{m}^3$, and the result is in ppm.
-   **Orientation.** `euler_angles` gives the orientation of the $\Delta\chi$ tensor's principal axes in the structure's frame, as ZYZ Euler angles $(\alpha, \beta, \gamma)$ in degrees. The rotation $R_z(\alpha) R_y(\beta) R_z(\gamma)$ has the principal $x$, $y$ and $z$ axes as its columns. This is the same convention as `AlignmentTensorFit.euler_angles` from [RDC fitting](rdcs.md#the-inverse-problem-fitting-the-alignment-tensor). The default $(0, 0, 0)$ puts the principal axes along the coordinate axes.
-   **Atoms.** By default the amide `H` and `N` are reported, the nuclei of an HSQC. Pass `atom_names` to choose others; any atom can be included.
-   **Output.** The result is nested as `{chain_id: {res_id: {atom_name: ppm}}}`, the layout of `predict_chemical_shifts`, so a PCS can be added to a predicted diamagnetic shift to simulate the paramagnetic spectrum.

### References

-   McConnell, H. M. & Robertson, R. E. (1958). Isotropic nuclear resonance shifts. *J. Chem. Phys.* 29, 1361–1365.
-   Bertini, I., Luchinat, C. & Parigi, G. (2002). Magnetic susceptibility in paramagnetic NMR. *Prog. Nucl. Magn. Reson. Spectrosc.* 40, 249–273.
-   Otting, G. (2010). Protein NMR using paramagnetic ions. *Annu. Rev. Biophys.* 39, 387–405.
