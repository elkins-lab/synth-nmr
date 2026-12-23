# Paramagnetic NMR: Pseudocontact Shifts and PREs

NOEs and J-couplings are short-range: an NOE fades beyond about 5–6 Å, and a J-coupling reports on a few bonds. RDCs give orientations but no distances. None of these can say where a ligand sits on a large protein, or how far apart two domains are, when the answer is tens of ångströms.

An unpaired electron solves this. Its magnetic moment is about 658 times that of a proton, so its influence on nearby nuclei reaches much further than any nucleus–nucleus interaction. Most proteins have no unpaired electrons, so one is attached on purpose: a **lanthanide ion** held by a binding peptide or a chemical tag on a cysteine, or a **nitroxide spin label**.

## Two Paramagnetic Effects

-   **Pseudocontact shifts (PCS)** come from a paramagnetic centre whose magnetic susceptibility is *anisotropic*: its time-averaged electron moment is larger along some directions than others. Most lanthanides (Tb³⁺, Dy³⁺, Tm³⁺, Yb³⁺ and others) are like this. The dipolar field of that anisotropic moment shifts every nearby nucleus by an amount that depends on its distance *and direction* from the centre. PCS are measurable 40 Å or more away.
-   **Paramagnetic relaxation enhancements (PRE)** come from any unpaired electron, including isotropic ones such as Gd³⁺ or a nitroxide. They broaden peaks rather than shifting them, with a steep $1/r^6$ distance dependence.

`synth-nmr` predicts both.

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

## Paramagnetic Relaxation Enhancement

An unpaired electron also *relaxes* nearby nuclei. Its magnetic moment fluctuates as the protein tumbles and as the electron spin itself relaxes, and the fluctuating dipolar field speeds up the relaxation of every nucleus around it. This is the same mechanism as the NOE (see [NOEs](noes.md)), but because the electron's moment is so large, the effect reaches about 25 Å for a nitroxide, and further for Gd³⁺ or Mn²⁺, instead of 5–6 Å.

Unlike a PCS, a PRE does not need an anisotropic electron. A nitroxide spin label or Gd³⁺ gives large PREs and no PCS. The PRE is measured as the difference between the relaxation rates of a paramagnetic sample and a diamagnetic reference, for a nitroxide usually the same sample after the label is reduced with ascorbate:

$$
\Gamma_2 = R_2^{\text{para}} - R_2^{\text{dia}}, \qquad \Gamma_1 = R_1^{\text{para}} - R_1^{\text{dia}}
$$

### The Solomon–Bloembergen Equations

For a nucleus $I$ at distance $r$ from an electron spin $S$, the dipolar contribution is (Solomon, 1955; Bloembergen, 1957)

$$
\Gamma_1 = \frac{2}{15} \frac{K}{r^6} \left[ 3J(\omega_I) + 7J(\omega_S) \right]
$$

$$
\Gamma_2 = \frac{1}{15} \frac{K}{r^6} \left[ 4J(0) + 3J(\omega_I) + 13J(\omega_S) \right]
$$

with

$$
K = \left(\frac{\mu_0}{4\pi}\right)^2 \gamma_I^2\, g^2 \mu_B^2\, S(S+1), \qquad J(\omega) = \frac{\tau_c}{1 + \omega^2 \tau_c^2}
$$

where

-   $\mu_0$ is the vacuum permeability, $\gamma_I$ the gyromagnetic ratio of the nucleus, $g$ the electron g-factor and $\mu_B$ the Bohr magneton,
-   $S$ is the electron spin quantum number: $\tfrac{1}{2}$ for a nitroxide, $\tfrac{7}{2}$ for Gd³⁺,
-   $\omega_I$ and $\omega_S = g\mu_B B_0/\hbar$ are the nuclear and electron Larmor frequencies,
-   $\tau_c$ is the effective correlation time of the electron–nucleus vector, $1/\tau_c = 1/\tau_r + 1/\tau_s$, combining the protein's rotational correlation time $\tau_r$ and the electron spin relaxation time $\tau_s$.

For a nitroxide, $\tau_s$ (hundreds of ns) is much longer than $\tau_r$ (a few to tens of ns), so $\tau_c \approx \tau_r$.

### Reading a PRE

-   **Why $\Gamma_2$ is measured.** For a protein, $\omega_S \tau_c$ is in the thousands, so the $J(\omega_S)$ terms vanish. $\Gamma_2$ keeps the $4J(0) = 4\tau_c$ term, which grows with molecular size and does not fall with field. $\Gamma_1$ has only $J(\omega)$ terms and becomes small. Dropping the electron term gives the form of Battiste & Wagner (2000), $\Gamma_2 = K'/r^6 \left[4\tau_c + 3\tau_c/(1 + \omega_H^2\tau_c^2)\right]$ with $K' = K/15 = 1.23 \times 10^{-32}\ \text{cm}^6\,\text{s}^{-2}$ for a nitroxide and an amide proton.
-   **Distance.** The $1/r^6$ dependence is steep: a nucleus at 10 Å is relaxed 64 times faster than one at 20 Å. Close to a nitroxide on a mid-sized protein (within roughly 12 Å), amide peaks broaden beyond detection, so those distances are only bounded.
-   **Sensitivity to minor states.** Because of the $1/r^6$ weighting, a conformation that brings a nucleus close to the label dominates the average PRE even if it is populated only a few percent of the time. This makes PREs a probe of transient, lowly populated states, but it also means a single static structure can be a poor model.

### Limitations

The equations treat the electron as a point with one correlation time. A nitroxide label sits on a flexible tether about 6 Å beyond the C-beta of its cysteine and samples many positions; the measured PRE is an average of $r^{-6}$ over them. The contact term (unpaired spin density reaching the nucleus through bonds) is left out, as is Curie-spin relaxation, which matters for fast-relaxing lanthanides at high field but not for nitroxides or Gd³⁺.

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

### Function: `calculate_pre`

```python
from synth_nmr import calculate_pre, spin_label_position

# A rough position for an MTSL label on Cys 57: its C-beta.
label = spin_label_position(structure, res_id=57, chain_id="A")

gamma2 = calculate_pre(
    structure,
    label_position=label,  # Angstrom
    tau_c_ns=8.0,          # effective correlation time, ns
    field_mhz=600.0,       # proton Larmor frequency, MHz
)

print(gamma2["A"][23]["H"])  # Gamma_2 of residue 23's amide proton, in s^-1
```

-   **Units.** Coordinates in Å, `tau_c_ns` in ns, `field_mhz` as the proton Larmor frequency in MHz (as in `calculate_relaxation_rates`), and the result in s⁻¹.
-   **Which rate.** `rate="gamma2"` (default) or `rate="gamma1"`.
-   **The electron.** `spin` (default ½) and `g_factor` (default 2.0023). Use `spin=3.5` for Gd³⁺.
-   **Atoms.** By default the amide `H`. Pass `atom_names` for others; each atom's gyromagnetic ratio comes from its element, and H, N and C are supported.
-   **Label position.** `spin_label_position` returns an atom of the labelled residue, C-beta by default (use `atom_name="CA"` for glycine). This is a stand-in for the real electron position, which lies about 6 Å further out and moves, so predictions close to the label are the least reliable. For better estimates, model the label explicitly and pass its coordinates.

### References

-   McConnell, H. M. & Robertson, R. E. (1958). Isotropic nuclear resonance shifts. *J. Chem. Phys.* 29, 1361–1365.
-   Bertini, I., Luchinat, C. & Parigi, G. (2002). Magnetic susceptibility in paramagnetic NMR. *Prog. Nucl. Magn. Reson. Spectrosc.* 40, 249–273.
-   Solomon, I. (1955). Relaxation processes in a system of two spins. *Phys. Rev.* 99, 559–565.
-   Bloembergen, N. (1957). Proton relaxation times in paramagnetic solutions. *J. Chem. Phys.* 27, 572–573.
-   Battiste, J. L. & Wagner, G. (2000). Utilization of site-directed spin labeling and high-resolution heteronuclear nuclear magnetic resonance for global fold determination of large proteins with limited nuclear Overhauser effect data. *Biochemistry* 39, 5355–5365.
-   Clore, G. M. & Iwahara, J. (2009). Theory, practice, and applications of paramagnetic relaxation enhancement for the characterization of transient low-population states of biological macromolecules and their complexes. *Chem. Rev.* 109, 4108–4139.
-   Otting, G. (2010). Protein NMR using paramagnetic ions. *Annu. Rev. Biophys.* 39, 387–405.
