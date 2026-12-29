# Discrete diffusion Monte Carlo for Compton and resonance scattering: plan

Status: **D0 and D1 done 2026-10-28, D2 and D3 done 2026-10-29, D4 done 2026-10-30, R0 approved, R1 done and R2 done 2026-10-30 (the frequency lattice, `<ddmc> line = lya`, guide Sections "What R1 built" and "What R2 built"; `MRWResonanceAcceleration` removed), R3 done 2026-10-31 (spherical polar: the face-area rates, the polar axis, the scattering column's overflow; the core bin's kinetic exit and its edge criterion; the hot Jupiter within the analog scatter at a 21 percent saving; guide Section "What R3 built"), all on branch `ddmc`; the XRB count that decides the split-face rates and D5 is in: on the hires snapshot at threshold 3, 132 million diffusion cells, 13 percent of the mesh, 0.9 percent of them at level jumps (no split-face rates), and 67 percent of the scatterings in cells at least 3 deep, a ceiling near 2.8 on the whole run.**  The 2026-10-06
outline is folded in below with the changes of Section 2.  Order decided: the Compton
phases D0 to D3 first (they build the lattice, the interface and the block machinery that
both scatterings share, where an exact reference exists), the XRB phases D4 and D5 as a
separate decision after D3, and the resonance phases R0 to R3 from D3 on.  D0
(`ddmc_guide.tex`): the formulas derived with their units; ghost zones verified to hold
the neighbors' primitives across block faces and levels before the Monte Carlo arrays
are built; the per-cycle time budget found not to be a stop today (a photon that
exhausts `dtp` is scattered in place every pass).  The six decisions of the guide's
Section 14 were settled with the user the same day: both emergence distributions built;
level-jump faces are boundary faces (split-face rates as follow-up); threshold on the
smallest width, one key; periodic faces as boundary faces; the `ddmcp` column only when
enabled; and a held status for photons that exhaust the cycle budget is wanted as a
general feature of dynamic runs, outside the lattice's hook list, so it is a separate
item and not a phase here.  D1 (`src/monte_carlo/ddmc.cpp`, hooks in the Cartesian and
spherical-polar pushers; the guide's Section 13 lists where the build departs from the
design): gray Thomson scattering, free-free or gray absorption over the dwell, both
interface directions, the moments and force by the face-hop estimators, block-face hops
and conversions, the counters and the report line.  Tests, against the analog run of the
same deck (`tst/montecarlo/sphere_compton/ddmc_cube.py`, `sphere_compton.py --ddmc`,
`disk_atmosphere.py --ddmc`): the cube that fills the mesh reproduces the lattice's exact
first-passage solution in the mean path and the dwell count to the statistics at 8, 16
and 32 cells; the Thomson sphere agrees in the mean escape path to 0.5 percent at 16 and
32 cells across for cell depths 2 to 16 and to 2 to 3 percent at 8 cells across, the
distributions within the Kolmogorov scale; absorption agrees under both methods; the
cube's moments agree per cell to 5 percent in the energy density with the lattice's
expected shape and to a percent on average in the flux and force, chi F / c equal to
the deposited force in both runs; a dwell costs what a scattering costs, so the gain is
the scatterings a dwell stands for (100 at depth 10, 7 to 19 on the gridded spheres).
The test that mattered: the D0 conversion probability was half the right value and the
sphere alone could not tell that from discretization; the cube could (Section 2.2).
Default threshold set to 3 (refused below 2).  The disk atmosphere against Feautrier (the end-to-end gate, spherical polar,
polarized, free-free emission and absorption): the ladder of 1, 4 and 16 million
photons passes with the lattice as without it, grazing Q/I -0.0395 +- 0.0090 against
-0.0401 (norm order 0.49); the moments agree layer by layer within the interval-scatter errors, the deep
fluxes and forces being noise in both runs.  Two things that test taught, both built:
a walker with an absorption opacity forms its rates from the total extinction at its
energy (the table holds the pure Thomson rates), and a photon emitted in a diffusion
cell flies its first flight before it can be converted.  The wiki page Discrete
Diffusion was written 2026-10-29.

D2 (Compton energy and free-free, 2026-10-29): the dwell draws the walker's energy from
the Kompaneets table at y = theta times the scatterings the dwell stands for, in chunks
of the table's y range, and its free-free survival from the same table; `kgreens_file`
is read from `<ddmc>` or `<randomwalk>`; a cell with theta above 0.03 is not a diffusion
cell; a photon whose x lies outside the table or whose free-free sink is too strong is
not converted, and a walker whose dwell takes it there is released (both counted).  The
Compton sphere (1e5 photons, x0 1, theta 2e-3 unless said) passes the Green's-function
gate on the lattice as on the analog run at tau 15 (8 cells), 40 (8 and 16 cells) and
100 (32 cells), at x0 0.1 and 3, with free-free at a radius where it absorbs 14 percent
(escaping weight 0.8606 against 0.8602 analog and 0.8579 theory), and the two agree in
the spectrum within 0.5 to 1.8 times the two-sample scale; at tau 100 the analog's 4.8e8
scatterings become 4.8e6 plus 1.6e7 dwells.  Two things the test taught, both built: a
bound on x theta at which walkers are released and photons are not converted (the
random walk's 0.05) is a boundary in energy between 20-scattering dwells and single
scatterings, and the uneven steps across it deplete the walkers' side (6 percent low in
the mean energy at theta 0.01, the spectrum empty above x = 5), so the lattice has no
such bound and relies on the table's x range and the cell's theta; and the leakage
rates and y take the walker's scattering opacity, the thermally averaged Klein-Nishina
value under Compton, which the analog run uses, without which the paths run 7 to 12
percent long at theta 0.01 to 0.02.  With both, the lattice agrees with the analog run
at theta 0.01 and 0.02 to 0.5 percent in the mean energy and 1 to 1.4 times the
two-sample scale in the spectrum, while both sit 2 to 3 percent above the Thomson
Kompaneets theory of the driver (the exact kernel's hardening, not the lattice's).

D3 (blocks, ranks, refinement, 2026-10-29): the block hop and the level-jump rule were
already built in D1, so D3 added the report's level-jump counts (`ddmc_jump`, the faces of
each cell that lead to another level; diffusion cells with such a face; emergences
through them) and the mask built with `<ddmc> report = true` alone, so a run that cannot
enable the lattice (the XRB under the general pusher) still counts its reach.  The test
driver `ddmc_blocks.py` passes: the Thomson sphere over 8 and 64 blocks on 1, 4 and 16
ranks conserves photons and agrees with the 8-block one-rank run within 1.1 times the
two-sample scale; one rank plain against `test_repack = local` and `mesh` gives
byte-identical lists; with a static level-1 block inside the sphere the lattice agrees
with the analog run on the same mesh within 0.7 times the scale (318 of 6511 diffusion
cells touch the jump, and 121 thousand of 229 thousand emergences go through it, the
number the split-face rates would save).  The test found a generator bug, not an
exchange bug: `mc_sphere_isoth` kept the origin cell's indices in globals that every
block's setup overwrote, so with 27 or 64 blocks the point source was born with the last
block's indices and 20 to 50 percent of the photons died on arrival in both pushers;
fixed in `InitializePhoton`.  The decision run is three decks in the user's hands (the
hires snapshot is 114 GB): the `d01_emis2` deck with `<ddmc> report = true`, 1000 photons
and `tau` of 2, 3 and 4, whose report line gives the diffusion cells and the share at
level jumps; the split-face rates are built if that share is above about a fifth.
D4 (moving medium, 2026-10-30): the design note's hop transform (a W(mu) direction
drawn at the hop, the energy taken to the lab and into the neighbor's frame) with the
walker at rest in the lab failed the moving Compton sphere outright: at beta 0.1 the
escape paths were 2.1 times the analog's in a uniform flow and 1.8 times in a homologous
expansion (`--profile homologous`, added to `mc_sphere_isoth` and the sphere driver), since
nothing carried the walkers with the fluid.  Built instead, each step forced by a
measurement: the walker drifts with its cell's fluid during a dwell at the velocity
interpolated linearly across the cell, and crosses a face the drift reaches
(`DDMCAdvect`; into a diffusion cell as a walker owed nothing, `ddmcp = 8 + f` across a
block face; otherwise an emergence isotropic outward in the comoving frame), depositing
no flux because the dwell's boosted isotropic field already carries the advective flux;
over a dwell the energy loses exp(-c t div(beta) / 3), the work done on an expanding
fluid, with the divergence stored in the rate table (`DDMC_RATE_DIV`); a hop keeps the
walker's comoving energy and its offset from the center (the design's hop transform
double counts the adiabatic loss by 1.42 / tau_cell and on its own gives only that
fraction of it; a hop that recentred the walker set a drifting walker back a quarter
cell per hop, 8 to 18 percent slow in the interface-free cube, which `ddmc_cube.py
--beta [--profile homologous]` now runs); and the conversion test at a face reads the
photon's cosine and energy in the diffusion cell's frame and returns photons isotropic
in that frame (the lab-frame test left the energies 3 to 8 percent low).  Result against
analog at beta 0.1: paths within 1 percent in both flows, mean energy +1.7 percent
(uniform) and -3.4 percent (expansion), spectra 2.6 and 4.3 times the two-sample scale
(the static lattice gives 0.6 to 1.2); at beta 0.3 paths within 1.2 percent, energy
+2.8 and -10.7 percent.  The cube's exact check, the static sphere and the D3 block
tests are unchanged.  The remaining error is first order in beta at the interface.
The hires count (2026-10-30, one Riker node, 749 GB resident, three decks at
thresholds 2, 3 and 4): 157, 132 and 116 million diffusion cells of the 1015 million on
the mesh (15, 13 and 11 percent), with 1.49, 1.22 and 1.06 million of them at level
jumps, under 1 percent, so the split-face rates are not built; the histogram of the
same run puts 61 percent of the scatterings in cells at least 4 deep and about 67
percent at least 3 deep, so with a dwell costing about a twentieth of the scatterings
it stands for the ceiling on the XRB run is a factor near 2.8.  (A first run on a
128-cubed snapshot of the same name gave 7 percent of the mesh, 3 percent at jumps and
80 percent of the scatterings.)  Next: the resonance phases, D5 deferred.

## 1. Why this and not the in-cell step

The random walk confined to one cell (`compton_mrw_plan.md`, `mrw_guide.tex`) is exact
for the diffusion equation inside a very thick cell and pays a dead zone at every face.
On the hires XRB the `accel_report` histogram put 9 percent of the scatterings in cells
thick enough to step in at the threshold and 60 percent in cells of one to sixteen mean
free paths across their half-width; the step replaced 6 percent of the scatterings and
saved nothing.  Discrete diffusion Monte Carlo (DDMC; Densmore, Urbatsch, Evans & Buksas
2007; frequency dependence in Densmore, Thompson & Urbatsch 2012; the resonant-line form
in Smith, Tsang, Bromm & Milosavljevic 2018) works cell by cell at optical depths of a
few, needs no cell-crossing approximation because crossing cells is what the walk is,
keeps every cell's own temperature, density and velocity, and costs per cell traversed
rather than per scattering.  That is the regime the XRB's work sits in, and it is the
only method that reaches the resonant-line problem (`mc_hotjupiter`), where a core
photon scatters 1e4 to 1e6 times in one cell.  The region step of the random-walk plan
(its Section 6.7) is superseded.

## 2. Review of the 2026-10-06 outline: what changes and why

### 2.1 Energy by the Kompaneets Green's function over the dwell, not by a lattice

The outline made (cell, energy group) one lattice with Chang-Cooper rates between
adjacent groups.  That is the form Smith et al. need for Lyman alpha, where the spatial
leakage depends on the frequency bin through the line profile.  For Compton scattering
below the Klein-Nishina regime the extinction is Thomson and gray: the spatial leakage
rates do not depend on the photon's energy at all, so space and energy decouple.  The
dwell in a cell is then drawn from the gray leakage rates alone, and the energy after a
dwell of comoving path c t at the cell's theta is drawn from the Kompaneets Green's
function at y = theta n_e sigma_T c t, with the free-free survival from the same table.
This is exactly what `MRWStep` already does (`kgreens->Quantile(xi, y, lam, u)` and
`kgreens->Survival(xi, y, lam)`): the validated `KompaneetsTable` is reused unchanged,
no energy groups exist, and the open question of the group energy at the interface
disappears.

Cost is the reason beyond simplicity.  On the group lattice a photon takes about
y / (Delta s)^2 frequency hops per dwell (a random walk in ln x with unit diffusion
coefficient per unit y); on the XRB a deep photon gains y of order 1 in a dwell, so at
the 0.05 group spacing of the solver's grid that is hundreds of lattice events for what
is one table lookup.  Smith et al.'s "matching condition" between the cell size and the
bin width (their equation 37) is the same cost made explicit; it does not arise here.

Where the guards of the Green's function fail (theta > 0.03, x theta > 0.05, x outside
the table, free-free sink too strong; the corona of the XRB), the walker declines into
transport as `MRWTrigger` does now; the report counts the declines.  A Klein-Nishina
energy dependence of the leakage, if it is ever wanted above 50 keV, is a per-group rate
table added later; the XRB bands end at 10 keV.

### 2.2 The interface needs the asymptotic-limit probabilities in both directions

The outline said a transport photon entering a thick cell "becomes a diffusion
particle" and a leaking walker "emerges on the face".  At a threshold of a few
optical depths the accuracy of DDMC rests on the asymptotic diffusion-limit boundary
condition (Habetler & Matkowsky, as used by Densmore 2007), in both directions:

- A transport photon crossing into a diffusion cell n with direction cosine mu to the
  face normal converts with probability P = (4 / (3 chi_n Delta_n + 6 lambda))
  (1 + 3 mu / 2), lambda = 0.7104, and is otherwise returned to the cell it came from
  with an isotropic inward direction (Smith et al. 2018 equation 18, Densmore 2007;
  derived in `ddmc_guide.tex` Section 8 from the same finite difference as the boundary
  leakage rate, so the two are consistent, with the equilibrium check that fixes the
  factor).  The D0 draft had a 2, from counting the hemisphere twice: built that way the
  lattice lost energy at every interface and the Thomson sphere escaped 5 to 13 percent
  too fast at every resolution, while a cube with no interface reproduced its exact
  lattice solution; with the 4 the sphere agrees with the analog run to a percent
  (D1, 2026-10-28).
- A walker leaking through a face into a transport cell emerges at a uniform point
  on the face with its outward direction drawn either from the asymptotic
  distribution, W(mu) proportional to mu + (3/2) mu^2 on the outward hemisphere, the
  flux-weighted emergent intensity of the diffusion limit, or isotropically, which is
  what Densmore 2007, Abdikamalov 2012 and Smith 2018 all do.  Both are built
  (`<ddmc> emergence`) and the disk atmosphere against Feautrier decides the default in
  D1, since the emergent intensity versus mu is the observable that sees the choice.
- The leakage rate into a transport cell is the boundary form with the extrapolation
  length, per unit path: k_f = (2 D_c / Delta_c) / (Delta_c + 2 lambda / chi_c) with
  D = 1 / (3 chi).  The outline wrote the denominator as Delta_c + 2 lambda D_c, a
  factor three short in the extrapolation distance (2 lambda / chi = 6 lambda D).  D0
  writes every formula with its units.

### 2.3 What the XRB histogram says the gain can be

DDMC removes the dead zone but not the thin cells.  The analog histogram
(`compton_mrw_plan.md`, XRB first pass) has 27 percent of the scatterings in cells of
optical half-width below 1 and 15 percent at 1 to 2.  With the threshold on the full
width at 4 (half-width 2), the 42 percent of scatterings in thinner cells stay analog
and the ceiling on the speedup is about 2.4; at the Smith et al. minimum of 2 (half
width 1), 27 percent stay and the ceiling is 3.7.  The hops inside the lattice are
nearly free next to a scattering (no geodesic steps, no tetrad, one table lookup per
dwell), so the ceiling is the number to expect, before the load balancer's part.  That
is a real but modest saving on a transport that the measured-cost partition already cut
from 980 s to about 380 s.  It is the go/no-go for D4 and D5, measured again in D3 with
the DDMC's own report before either is started; the resonant line is where the method
pays by orders of magnitude (Section 4).

### 2.4 Neighbor data and refinement boundaries, which the outline did not mention

The leakage rate through a face needs the neighbor cell's extinction and width.  The
block's `rho`, `tgas` and `species` arrays are allocated with ghost zones and filled
from the hydro primitives over `FillBounds`, which spans the ghosts; the hydro's own
boundary functions fill those, including prolongation across levels.  D0 verifies on a
two-block run (and at a level jump) that the ghost values of `species` match the
neighbor's active cells after a snapshot read, since a static run from `grid_from_file`
applies the boundaries once at startup.  The neighbor's width comes from `pcoord`,
which also covers the ghosts.

The XRB snapshot has eight levels of static refinement.  At a face whose neighbor is at
another level one coarse face touches four fine cells that do not align with it.
Densmore 2007 handles unequal neighbors by splitting the face and weighting the
sub-face rates by area; that is the complete treatment.  The first build does the
simple exact thing instead: a face to another level is a transport interface in both
directions (a walker reaching it emerges through it with W(mu), a transport photon
crossing it into a thick cell converts by P), whatever the neighbor's thickness.  The
report counts hops stopped at level jumps; the split-face rates are the follow-up only
if that count is large.  This is why block and rank crossings come in D3 and not at
the end.

### 2.5 Walker bookkeeping: the photon with a flag, at the cell center

A walker is a `Photon` with a new integer column `ddmcp` (0 transport, 1
diffusing), its position set to the cell center and its direction unused.  Then
`PackAll`, the block exchange, the outputs, the load balancer's payload and the restart
record carry it unchanged, `UpdateZone` and the boundary functions work on the center,
and a hop into a cell on another block is the existing BUFFERED path landing in the
neighbor's face cell.  The alternative, a separate list, would duplicate all of that.
The block loop needs one guard: `TransferPhotonsOnBlock` scatters every photon that
returns from `Move` as EVOLVING, so a walker that returns on the cycle
budget must be skipped there.  (D0 also records how a transport photon that exhausts
`dtp` is held between cycles today, since the pushers leave it EVOLVING with
`dtp <= 0`; the walker follows the same path.)

### 2.6 Accuracy is first order in the cell size, and the dwell is Markov

The lattice reproduces the diffusion equation to first order in the cell size, and the
exponential dwell replaces a first-passage time that is not exponential.  Both errors
shrink with resolution, not with the threshold, so every verification gate is run at
two or three resolutions (the sphere over 8^3, 16^3 and 32^3 cells) and the acceptance
is convergence toward the analog result at the rate of the cell size, not agreement at
one resolution.  The disk atmosphere against Feautrier is the test of the interface
angular distribution, which no sphere test sees.

### 2.7 What a walker loses

Direction (the pressure tensor inside a diffusion cell is isotropic by construction and
the flux is the net leakage, so the scattering moments `Jnu*` in deep cells lose their
angular content, as they should for the diffusion solution), and polarization (emerging
unpolarized, as the random walk does).  Images and spectra are unaffected: a photon
escapes as a transport photon with a direction.  The energy density and the source
terms use the time-spent estimator, which is `UpdateMomentsMRW` and
`UpdateSourceTerms` as they stand.

### 2.8 The random walk and the resonance stub

With DDMC on, the random walk never fires: its threshold (20 and above) lies above the
DDMC threshold, and a walker in a thick cell has no position to walk from.  The two
keys stay independent; the wiki says they do not combine.  The resonance-line
acceleration in `PhotonPusher::MRWResonanceAcceleration` (a sphere step with the
Dijkstra et al. 2006 frequency solution and an escape-time fit, spherical polar only,
threshold hard-coded at 1000) is retired when R2 passes, the way the legacy random
walk was.

### 2.9 Containment (constraint set 2026-10-28)

The feature is self-contained in the way the random walk is: off by default, switched
by `<ddmc> enable`, byte-identical lists and moments with it off against a build before
it existed (the `port_equivalence.py` standard), and the physics in one file,
`ddmc.cpp` with `ddmc.hpp`, as an alternative branch in the photon mover.  The
difference from the random walk is that a walker is a persistent state, not
a step, which costs these hooks and no others outside the file:

- Pushers: a branch at the top of the per-photon loop that runs the lattice walk while
  `ddmcp` is set, and the conversion test after `UpdateZone` enters a new cell; both
  invalidate the general pusher's cached metric and connection, like the random-walk
  branch.
- `Photon`: the integer column `ddmcp`, registered only when the feature is on.
- `TransferPhotonsOnBlock`: the guard that skips the scatter for a walker.
- `SetupBlockFromFluid`: one call that builds the per-cell rate table, with the
  level-jump test from the block's neighbor information.
- `montecarlo.cpp`: the `<ddmc>` keys, the counters and the report lines.

Mesh boundaries need no code: a lattice face on the domain edge is a transport
interface, so the ordinary boundary function sees a photon.  A hop to another block
lands the walker at the cell center and the BUFFERED exchange carries it with its
flag.  D0 checks every design choice against this list; anything that needs a hook
beyond it is a decision for the user.

### 2.10 Literature

No published DDMC for Compton scattering or the Kompaneets equation was found
(search of 2026-10-28).  The nearest relatives: Densmore, Thompson & Urbatsch 2012
(frequency-dependent DDMC: gray diffusion below a frequency threshold, transport
above); Wollaeger et al. 2013 (SuperNu: multigroup DDMC with Doppler shifts between
groups in an expanding medium, the closest moving-medium precedent); Abdikamalov et al.
2012 (energy-dependent DDMC for neutrinos); Cleveland & Gentile 2014 (teleportation
error in frequency-dependent hybrids).  Smith et al. 2018 is the resonant-line method
and the only published frequency-lattice DDMC for a scattering line.

## 3. The method in this code

Everything is a cell-center quantity in the cell's comoving frame; under the general
pusher the frame is the cell-center tetrad and lengths are proper widths along the
cell's edges, which `CellGeometry` and `MRWFrame` already supply.

- **Lattice and rates.**  Per cell, per transport cycle, in `SetupBlockFromFluid` after
  the number densities (rebuilt on restart and redistribution, so nothing is carried):
  the Thomson extinction chi = n_e sigma_T, the full widths Delta_m, the cell optical
  depth tau_cell = chi min_m Delta_m, and six face leakage rates per unit comoving path,
  k_f = (2 D_c / Delta_c) / (Delta_c + Delta_n D_c / D_n) into a diffusion neighbor and
  k_f = (2 D_c / Delta_c) / (Delta_c + 2 lambda / chi_c) into a transport neighbor or
  across a level jump, with D = 1 / (3 chi).  Stored as `ddmc_rate(7, k, j, i)` with the
  total.  Gray, so one table per cell.
- **Dwell.**  Path c t = -ln(xi) / k_tot, capped by the cycle budget `dtp`, by the
  Kompaneets table's y range and by `accel_pmax`-style survival if wanted; the channel
  by the k_f proportions.  A capped dwell leaves the walker in its cell.
- **Energy and absorption.**  y = theta n_e sigma_T c t at the cell's theta; new energy
  from `Quantile(xi, y, lam, u)`, weight times `Survival(xi, y, lam)` (free-free) or
  exp(-kappa_a c t) (gray absorption that is not free-free); `abs_method = prob` draws
  absorption from the survival instead.  The scatterings replaced, n_e sigma_T c t, go
  to `nscp` and the report.
- **Moments and source terms** (required: fluxes and radiation forces must come out of
  diffusion cells, unlike the random walk's, which deposits zero comoving flux and no
  force in walked cells).  Energy density by the time-spent estimator per dwell,
  `UpdateMomentsMRW(pphot, ct, mean energy, beta_tet, gam, ip)`.  Comoving flux by the
  face-hop estimator: each hop through a face adds plus or minus w E to that face's
  counter; the net over `tint` divided by the face area is the flux through the face,
  and the cell-centered flux is the mean of the cell's two faces per direction, which is
  the discrete Fick flux of the lattice and needs no model.  Pressure E/3 on the
  diagonal in the comoving frame, the diffusion closure.  Radiation force: the momentum
  deposited in the gas is chi F / c, equal to minus the gradient of E/3 by Fick's law,
  so each hop deposits plus or minus w E chi Delta_i / (2 c) into `MCRS1..3` of both
  cells sharing the face, each with its own chi and width; `MCRF1..3` from the same
  counters.  Energy exchange `MCRS0` from the weight times the energy change over the
  dwell plus the absorbed energy, through `UpdateSourceTerms` as now.  Lab and
  coordinate moments by the existing frame transformations of (E, F, P), the flux a
  tetrad-frame vector under the general pusher.  The held-back per-walker
  contributions of `sourceterms_error` accumulate over a walker's hops in a cell
  unchanged.  Known limits: the flux in a thick cell is the difference of two large hop
  counts (as the analog flux there is the residual of near-isotropic flights); the
  scattering-binned `Jnu` moments see only the energy before and after a dwell.
  Fick's law applied to the energy-density estimator is a test cross-check, not the
  product, since it fails in interface cells.
- **Interface.**  Section 2.2.  Thresholds: a cell is a diffusion cell when tau_cell
  exceeds `<ddmc> tau`; one key, the asymmetry between entering and leaving carried by
  the probabilities, a second key only if the tests ask for it.
- **Moving medium** (as built in D4; the 2026-10-06 version had a frame change at
  each hop and no advection, which the moving sphere rejected).  Rates in the comoving
  frame of each cell.  The walker is carried by its fluid during a dwell, at the
  velocity interpolated linearly across the cell, and crosses a face the drift reaches
  (into a diffusion cell as a walker, otherwise emerging isotropic outward in the
  comoving frame), depositing no flux, since the boosted isotropic field of the dwell
  carries the advective flux; a hop is a translation by one cell that keeps the
  walker's offset.  Over a dwell the energy loses exp(-c t div(beta) / 3), the work on
  an expanding fluid, and keeps its value at a hop; the conversion test at a face is
  made in the diffusion cell's frame.  The dwell's lab time is gamma times the comoving
  time.  Design note Section "A moving medium" and its D4 section.
- **Curved spacetime.**  Proper widths and theta in the tetrad frame per cell; the dwell's
  proper time to coordinate time by u^t as `MRWStep` does (`gam * ct / lapse`); the hop
  transform through the two cells' tetrads with the sampled face direction.  The
  walker's coordinate position is the cell center.
- **Time.**  The waiting times are physical; the cycle budget is a stop; a walker
  stays diffusive across cycles; the moments normalize by `tint` as now.
- **Where it lives.**  A branch at the top of each pusher's per-photon loop: if
  `ddmcp`, hop until it emerges, buffered, absorbed or out of budget, then continue the loop
  or return; the conversion test sits where a transport photon's `UpdateZone` enters a
  new cell.  `TransferPhotonsOnBlock` skips the scatter for `ddmcp` walkers.

## 4. Compton or resonance first

Compton first, as proposed, but with a narrow Compton scope and the resonance work
starting from D3, not after D6.  The reasons:

- The gray leakage decouples space from energy, so the lattice, the interface, the
  thresholds and the block machinery, which is most of the code and all of the risk, are
  built and validated without any frequency complication, against an exact reference
  (the Kompaneets Green's function on the uniform sphere) with a test suite that exists
  (`tst/montecarlo/sphere_compton`).  The resonant line has only asymptotic references
  (Harrington and Neufeld for the slab, Dijkstra et al. 2006 for the sphere) and its own
  analog kernel.
- The energy update reuses a validated table; the resonance needs a frequency lattice
  whose leakage couples to the spatial leakage, a Fokker-Planck form that holds only in
  the wings, a core bin wider than the core, a frequency hybrid that Smith et al. did not
  implement, and a treatment of velocity gradients that they flag as their weak point.
  The published reference lowers the design risk of the resonance work, not its size.
- The payoff ranking is the reverse: the XRB ceiling is a factor 2.4 to 3.7 (Section
  2.3); Smith et al. report 1e2 to 1e6 on resonant lines, and the hot Jupiter's cost is
  set by the handful of core photons `scattering_histogram.py` shows.  So D4 and D5 are a
  decision taken on D3's report, and the resonance phases start once D3 passes.

## 5. Phases

Each phase ends with its tests passing and a status block here; a phase that fails its
gate stops the plan at that point for a decision rather than continuing.

### D0. Design note (no code)

Write `doc/monte_carlo/ddmc_guide.tex` in the pattern of `mrw_guide.tex`: every formula
of Section 3 with its units in this code's conventions (comoving extinction per cm,
`l_cgs`, `vel_cgs`, the general pusher's coordinate components, the proper widths of
`CellGeometry`), the two interface probabilities and the emergence distribution checked
against Densmore 2007 and Smith et al. 2018 equation by equation, the moving-medium hop,
the GR time conversion, and the walker's life cycle through `Move`, `UpdateZone`, the
boundary functions, the block exchange and the block loop (with the EVOLVING-on-budget
guard of Section 2.5).  Verify and record: the ghost values of `species` and `tgas`
after a snapshot read match the neighbors' active cells across a block face and a level
jump; how an exhausted `dtp` is held between cycles.  Decide and record the key names
(Section 6).  Gate: the user approves the note.

### D1. Gray DDMC in flat cells, one block, static

Build: the `ddmcp` column, the per-cell rate table, the dwell and leakage draw, the
interface in both directions, the moments, the counters and the report, in the Cartesian
and spherical-polar pushers (a spherical-polar cell is the box `CellGeometry` already
makes of it).  Tests, each against the analog run of the same deck and at three
resolutions:

- Thomson sphere (`mc_sphere_isoth` at tiny theta, point source), tau 20, 40, 100 over
  8^3, 16^3, 32^3 cells: escape-path CDF quantiles and escaping fraction; the error
  falling with the cell size.
- The same with gray absorption (`abs_method = weight` and `prob`): absorbed fraction.
- Disk atmosphere against Feautrier (`tst/montecarlo/disk_atmosphere`): the emergent
  intensity versus mu, which tests W(mu) and the conversion probability; and its
  moments, where the flux is the same through every layer and the force is minus the
  pressure gradient, against the analog `mcsrc` and `mccom` outputs and their
  `--empirical` errors: the face-hop flux and the force through the diffusion layers,
  Fick's law from the energy density as the cross-check.
- Threshold scan at 2, 3, 5, 10 on the sphere: accuracy and the fraction of scatterings
  replaced; sets the default.
- Cost: wall time and scatterings replaced versus the analog run; the per-hop cost.

Gate: analog agreement converging with resolution; Feautrier within the analog errors at
the default threshold; a measured per-hop cost.

### D2. Compton energy and free-free

Build: the Green's-function dwell update, the survival, the decline guards and their
counts.  The table file is read as `kgreens_file` from either `<ddmc>` or `<randomwalk>`
(decided 2026-10-29), so the lattice runs with the walk off; the constructor's refusal of
`scattering = compton` under `<ddmc>` is lifted.  Tests: the Compton sphere of
`sphere_compton.py` (tau 15, 40, 100; x0 0.1, 1, 3; with and without free-free) against
the Green's function and the analog run at the three resolutions: the per-y separation
test, the escaping spectrum against the convolution, the survival; the `mc_isoth`
Thomson regression unchanged.  Gate: the random-walk plan's Phase E standard, at every
resolution, with the error converging.

### D3. Blocks, ranks, refinement

Build: the BUFFERED hop across block faces, the level-jump interface of Section 2.4,
the counters in the exchange, the report's level-jump count.  Tests: the gridded sphere
over 8 and 64 blocks on 1, 4 and 16 ranks bitwise against itself on one rank where the
code promises that (statistically otherwise); photon conservation
`nesc + nabs + ndes + nrem == ntot` on every run; the sphere with a static refinement
block added; `repack_equivalence.py` with `<loadbalancing> test_repack` on a DDMC deck.
Then the **decision run**: the XRB short deck (`d01_emis2` snapshot, flat-spacetime
DDMC is not possible there, so this run is the analog deck with the DDMC report only,
counting what the lattice would reach at each threshold given the level-jump rule) and
the ceiling of Section 2.3 recomputed from it.  Gate: tests pass; the user decides on
D4 and D5 against the resonance phases.

### D4. Moving medium

Build: per-cell comoving rates (already, since the rates are comoving), the hop
transform of Section 3.  Tests: the moving sphere of the random-walk plan (beta 0.01,
0.1, 0.3): lab-frame spectrum and escaping fraction against analog; the Doppler hop
against a run with the hop shift switched off, to see its size.  Gate: analog agreement
within errors at beta 0.1, the beta 0.3 deviation recorded.

Done 2026-10-30, not as written.  The hop transform as designed was measured and
rejected (see the status block and the design note's D4 section): the build is the
drift of the walker with its fluid, the adiabatic energy change over a dwell, no frame
change at a hop, and the interface test in the diffusion cell's frame.

### D5. Kerr-Schild and the general pusher; the XRB

Status (2026-12-14): items 1 to 4 built, G1 and G2 passed, G3 measured (below: the
Kerr-Schild transport passes against its flat control; the shell's free-free soft end is
the lattice's residence excess in the boundary cell times the absorption there, the
albedo floor `<ddmc> albedo_min` built and shown not to be its remedy, the margin
`<ddmc> margin` of analog cells against an escape boundary built, default 1, and shown
to close the soft end on the flat and Kerr-Schild shells; the hop redshift built as
the four-acceleration term with the half-cell terms, verified per photon to 0.01
percent; the frame rebuilt at the photon, found to carry a spurious velocity on coarse
cells, now holds the cell's u^i and renormalizes u^t at the photon, and the lattice's
velocity differences no longer read a boundary condition's ghost, both applied
2026-12-15 and gated on the thick shell); item 5 and gates G4 and G5 open.  The constructor admits `<ddmc> enable` under the general
pusher in any spacetime and refuses it with polarization.

What items 3 and 4 built.  `MonteCarloBlock::DDMCCellVelocity` and `DDMCCellGammaBeta`
are the one reading of the fluid velocity the walk, the advective crossing and the hop
deposit take: from `vel` in a flat build, and in a relativistic build from four new
slots of the rate table (`DDMC_RATE_U` to `+3`, the coordinate four-velocity at the cell
center by `FluidFourVelocity`, over the ghosts; `DDMC_RATE_SQRTG`, sqrt(-g) there), the
divergence slot holding the expansion scalar (sqrt(-g) u^i),i / sqrt(-g) by a centered
difference.  The drift of a dwell is u^i ct per unit of coordinate on every axis (the
flat spherical scale factors apply to the legacy pusher only).  `DDMCComovingEnergy`
takes `FrequencyShiftComoving` under the general pusher or in GR, and the frame
transforms at conversion, release, emergence and the face test run under
`DDMCFrames()`, `boosts || tetrads`, since the general pusher's lab storage differs from
the comoving one with the fluid at rest.  `GeneralPusher::Move` has the Cartesian
pusher's do-while over flights with `DDMCBeforeFlight`; `FaceStep` records the face it
aims at (`face_axis_`, `face_up_`), and when the face step was the one taken and the
geodesic did cross it (`AcrossFace`), `DDMCFaceTest` runs on that face before
`UpdateZone`, a lattice event clearing the metric and connection caches.  A step shorter
than the face step that still leaves the cell (curvature) crosses without the test, as
an edge crossing does.  `mc_sphere_isoth` sets the primitive four-velocity and the
pressure in units of rho c^2 under GR and `tgas_cgs` to c^2 over the gas constant;
`ddmc_cube.py --general-pusher [--stepsize]` runs the cube under the general pusher.

G1 (2026-12-13, `--coord=minkowski -g`, general pusher at `stepsize` 0.1 of the cell
crossing, against the Cartesian pusher's binary of the same tree, 1e5 photons, one
rank).  The cube (8 cells, half-width depth 40): mean escape path 1083.8 +- 5.0 against
the exact lattice's 1091.5 and the Cartesian lattice's 1083.6; with a uniform flow at
beta 0.1, 341.9 against 342.0, energy ratio to analog 0.9925 on both.  The gridded
sphere (16 cells, tau 40, Compton at theta 2e-3, x0 1): the general-pusher lattice
against the Cartesian lattice, max CDF difference in units of the two-sample
Kolmogorov scale, spectrum and escape path: static 0.7 and 0.9, uniform beta 0.1 0.6
and 0.8, homologous beta 0.1 0.7 and 1.3; mean escaping energy ratios 0.9968, 0.9983,
0.9983.  Against its own analog run the general-pusher lattice is where the Cartesian
one is: energy ratio 0.9974 (Cartesian 0.9996) static, 1.0183 (1.0172) uniform, 0.9686
(0.9703) homologous; the paths within 1 percent at the median.  The legacy pushers and
the general pusher with the lattice off are bitwise (the sphere lattice and analog
inputs of D4 and the snake atmosphere).  Cost: the general pusher's dwell is 0.48 us
against 0.34 (cube), its analog scattering 1.46 us against 0.24, so the lattice's
speedup is larger there (147 against 34 on the cube).  Found on the way: the general
pusher never set the pusher's `dl` member (the step's displacement, which the escape
hooks of `mc_sphere_isoth` and `mc_lya_lattice` sum), so under it the hooks summed a
stale value; it now holds the step's lab path, `step` times the energy, and the user
work of a step runs before the face test, as in the Cartesian pusher, so a converting
step is counted.  One scattering in 2e6 of a general-pusher lattice run falls in a floor
cell outside the sphere; not pursued.

What item 1 built.  Under the general pusher the rate table holds the cell geometry
(`DDMC_NRATE` is 26 slots there, `DDMC_NRATE_LEGACY` 11 otherwise): `DDMCCellGeometry`
takes the metric at the cell center, the proper volume sqrt(det gamma_ij) dx1 dx2 dx3,
the proper area of each face from the induced 2-metric at the face center, the depth
along an axis as the volume over the mean of its two face areas (`DDMC_RATE_W`, in cm)
and the face factor A_f W_a / V (`DDMC_RATE_G`), and from the normal observer's tetrad
there the fluid's gamma and beta on the legs (`DDMC_RATE_GT`, `DDMC_RATE_BT`; in a flat
build `vel` through the coordinate tetrad, as `MRWFrame` forms it).  `DDMCCellWidths` and
`DDMCFaceFactors` read those slots under the general pusher and keep their formulas under
the legacy pushers, so the rate of a face is 2 A_f / (3 V (chi_c Delta_c + chi_n
Delta_n)) in both forms; `DDMCCellTetradVelocity` is the velocity the dwell's moments and
the hop deposit take, the coordinate drift unchanged.

G2 (2026-12-13, `inputs/mc/athinput.sphere_compton_sph`: the sphere in flat spherical
polar coordinates, 16 radial cells from 5e8 to 1e10 cm, 12 in theta between reflecting
walls at 0.2 and pi - 0.2, 4 in phi, Compton at theta 2e-3 and tau 60, the source a
shell behind the reflecting inner edge; one binary, the legacy spherical pusher against
`general_pusher = true` at `stepsize` 0.2, 4e4 photons).  All four runs pass
`sphere_compton.py` against the Green's function.  Lattice against lattice: max CDF
difference 0.8 (spectrum) and 0.9 (escape path) times the two-sample Kolmogorov scale,
mean escaping energy ratio 1.0024; each lattice against its own analog run 1.3 and 1.6
(legacy, energy ratio 0.9946) and 0.9 and 0.7 (general, 0.9985).  Cost: analog 80 s
legacy against 185 s general, lattice 18 s against 35 s.  Found on the way, in the
legacy spherical pusher: a reflecting Monte Carlo boundary did not reflect.  The boundary
function flips a spherical component of the direction, and the pusher then overwrote
all three from its unchanged Cartesian copy, so a photon at a reflecting wall was turned
and turned back forever (21 million steps into one flight when caught; every earlier
spherical-polar input had its transport photons at escape or periodic boundaries only).
The pusher now brings the spherical components to the face before a crossing that leaves
the block, and after it the Cartesian direction follows them when the boundary function
changed them; a crossing inside the block is bitwise what it was.  The Lyman alpha
sphere in spherical polar coordinates, whose inner edge and theta walls reflect, passes
its moving check against analog with the fix (`lya_lattice.py --checks moving
--geometry-moving rsphere`: 0.6 to 1.5 Kolmogorov scales at 1, 3 and 10 Doppler widths,
the red fractions within 2.2 sigma).  One photon in 4e4 of
the legacy analog run arrives from a block exchange with phi exactly 2 pi and is
destroyed as off the block; not pursued.

What item 2 built.  `PhotonPusher::DDMCFaceNormal(photon, axis)` is the unit normal of
a face of constant x^axis in the comoving frame at the photon, the frame
`TransformToComoving` projects into with the fluid of the photon's cell: the face's
covector delta^axis_mu on the tetrad legs, e_(a)^axis, its spatial part normalized;
under the legacy pushers it is the leg of the axis.  `DirectionAboutNormal(n, axis,
sign, mu, phi)` draws the direction with cosine sign mu about n, the azimuth counted from
the projection of the next coordinate axis so that for n along a leg it is bitwise
`FaceDirection`.  The emergence (`DDMCEmerge`, advective too) and the face test's cosine
and return direction (`DDMCFaceTest`, the normal taken with the diffusion cell's indices
lent, as the transform is) use them under the general pusher; the legacy pushers keep
`FaceDirection`.  The flat-spacetime refusal is lifted.  Regression: the legacy runs
(sphere analog and lattice, the spherical-polar lattice of G2) and the general-pusher
lattice in static Minkowski and static flat spherical polar are bitwise; the G1 flows
rerun with item 2 against the Cartesian lattice: uniform 0.6 and 0.8 scales (energy
ratio 0.9983, as before), homologous 1.0 and 1.9 (0.9955 against 0.9983 with item 1
alone; the runs share a seed and the shift is one standard error of the mean).  Found
on the way: `UpdateMomentsMRW` and the lab part of `DDMCHopDeposit` deposited only when
the lab moments were written (`mom_flag_lab`), while the analog deposit is gated by
`need_lab_moments`, which also covers a comoving output derived from the lab array; so
a run writing `mccom` alone had the dwells of a lattice or random-walk run missing from
its comoving moments (0.3 percent of the analog's energy density on the shell of G3).
Both now take `need_lab_moments`.

What G3 found and what changed (2026-12-14).  The shell (`$TMPDIR/g3/athinput.g3`):
`mc_isoth_gr` in Kerr-Schild coordinates, 8 radial cells from 5.95 to 6, 8 in theta over
the full range (polar boundaries), 8 in phi, blocks of 8 x 4 x 4 on 4 ranks, an absorbing
inner and an escaping outer boundary, T = 1e7 K, the density for an electron-scattering
depth of 30 across the shell (3.75 per cell), free-free emission between 0.3 and 20 kT,
`general_pusher` at `stepsize` 0.1 with `varystep`; lattice against analog on the same
binary in four cases: Compton with free-free absorption at a = 0 and a = 0.9 (2e6
photons), Compton without absorption and Thomson with free-free absorption (5e5, a = 0).
Measured (`compare_g3.py`): the escaping luminosity and weight per injected photon, the
weighted spectrum in ln E (the largest CDF difference in units of the two-sample
Kolmogorov scale), the energy density per radial cell in the normal and comoving frames
(`mclab`, `mccom`, the error from the angular scatter), the report's counts; and the
control of the same shell moved to r = 1000, where gravity is 1e-3.

- The fluid-frame depth.  The first runs had the lattice's energy density 8 to 9 percent
  low in every case with the lists agreeing (Thomson without absorption: luminosity 1.005,
  energy density 0.917 of analog, the dwells standing for 1.726e8 scatterings against the
  analog's 1.886e8).  The rates took the depth on the normal observer's slice
  (`DDMC_RATE_W`, the proper volume over the mean face area), while the diffusion runs
  in the fluid's frame, where the distance between two faces is that depth times the
  ratio of the coordinate's gradient on the slice to its gradient on the comoving
  tetrad's spatial legs: the Lorentz factor between the fluid and the normal observer
  for a face the fluid moves across, 1.0607 for the static fluid at r = 6, and the rate
  goes as 1 / (W (chi W + 2 lambda)).  `DDMCCellGeometry` now fills `DDMC_RATE_WF` too
  (slots 26 to 28, `DDMC_NRATE` 29); the rates, `DDMCCellWidths`, `DDMCRates` and the
  line's rates read it under the general pusher, and the hop deposit keeps the slice
  depth with the coordinate volume.  After: energy density 1.025, scatterings 1.930e8
  (2.3 percent above analog), luminosity 1.0025.  In a flat static build the two depths
  are equal, so nothing flat moved.
- The volume and the areas by quadrature.  `DDMCCellGeometry` took the spatial metric's
  determinant at the cell center and at each face center; it now integrates them over
  the cell and each face by two-point Gauss quadrature along each coordinate (exact for
  the r^2 of a spherical cell, whose center value is a quarter low in the first cell from
  the origin, 3.6 percent in the second).  On the shell and on the G2 sphere (inner edge
  at 5e8 cm) nothing moved beyond the noise.
- The conversion order (the "Nan/Inf in UpdateMomentsMRW" warnings, 3 to 9 photons in
  2e6 at a = 0.9 only, none at a = 0).  `DDMCConvert` moved the photon to the cell
  center and then projected its wavevector into the comoving frame, so the projection
  used coordinate components that belong to another point: near the polar axis k^phi
  grows as 1 / sin(theta), and with the a sin^2(theta) off-diagonal metric the comoving
  energy came out negative (the three were at theta 0.0005 to 0.0014 and pi - 0.0005),
  which the Kompaneets draw turned into NaN.  The projection is now made where the
  photon is, then the walker is moved; the face test already did it in that order.  No
  warnings in the final runs.

G3 (final binary, `$TMPDIR/g3/L_*_f` against `A_*`):

| case | luminosity | escaping weight | spectrum (scales) | E_rad interior | E_rad shell | analog s / lattice s |
|---|---|---|---|---|---|---|
| Compton + ff, a = 0 | 1.0014 +- 0.0030 | 0.944 | 14.6 | 1.050 to 1.059 | 1.062 | 572 / 12.7 |
| Compton + ff, a = 0.9 | 1.0007 +- 0.0029 | 0.943 | 14.6 | 1.048 to 1.057 | 1.057 | 562 / 12.8 |
| Compton, no absorption | 1.015 +- 0.006 | 1.006 +- 0.005 | 2.4 | 1.011 to 1.021 | 1.022 | 142 / 2.6 |
| Thomson + ff | 0.974 +- 0.005 | 0.945 +- 0.006 | 4.3 | 1.007 to 1.019 | 1.022 | 111 / 1.7 |
| Thomson + ff at r = 1000 | 0.976 +- 0.005 | 0.953 +- 0.006 | 3.6 | 1.010 to 1.018 | 1.020 | |

The comoving energy density is within 0.1 percent of the normal-frame one in every
case; the two edge cells (against the absorbing and the escaping boundary) are 5 to 9
percent high, the time-spent estimator's interface excess as on the Lyman alpha slab;
a = 0.9 is a = 0 to the noise.  The flat control at r = 1000 reproduces the Thomson case
in every number, so the Kerr-Schild transport (the depths, the frames, the face normals,
the off-diagonal metric) adds nothing the flat lattice does not have.  Where the gate
fails, the Compton spectra at 14.6 scales and the Thomson escaping weight at 0.945, it is
the same in flat space: the lattice over-absorbs where free-free absorption dominates the
extinction.  The escaping weight by band, lattice over analog (`binratio.py`), Thomson at
r = 6 and r = 1000: 0.79 and 0.80 at 0.2 to 0.3 keV, 0.86 and 0.88 at 0.3 to 0.5, 0.97
and 0.93 at 0.5 to 0.7, 0.97 at 0.7 to 1, 1.00 +- 0.01 above; the photon counts per band
are equal (absorption by weight), the weight is not.  The shell's albedo, from the code's free-free formula at its 6.1e20 electrons per cm^3
and 1e7 K, is 0.79 at 0.2 keV, 0.90 at 0.3, 0.96 at 0.5, 0.98 at 0.7 and 0.993 at 1
keV; the emitted photons (0.3 keV and up) all lie above 0.8.  Where the deficit comes
from (`$TMPDIR/g3sph`, the same shell in flat spherical polar coordinates under
`mc_sphere_isoth`, reflecting theta walls, legacy and general pusher, 5e5 photons): with
the generator's mask leaving the outermost radial cell a transport cell, neither
pusher's lattice shows a deficit (legacy 1.08 +- 0.05 and 0.99 +- 0.02 in the two
softest bands, general 1.06 and 0.97, total 0.989 and 0.978); with that cell admitted
to the lattice, both do (legacy 0.92, 0.86, 0.93, general 0.95, 0.89, 0.90 at 0.2 to
0.3, 0.3 to 0.5 and 0.5 to 0.7 keV, total 0.956).  Under Compton the same photons are
instead upscattered and the luminosity is conserved to 0.1 percent: 0.6 at 0.2 to 0.3
keV, 1.03 at 2 to 5 keV, mean escaping energy 1.06.  The sphere tests never saw this
because their source is monochromatic at x0 = 1 and their mask keeps the surface cells
analog (the Cartesian sphere of G3's density run with free-free emission, `$TMPDIR/g3flat`,
agrees with analog to 2 percent in every band).

The albedo floor, built and measured (2026-12-14, `$TMPDIR/albedo`).  `<ddmc>
albedo_min` (default 0, off; refused with `line = lya`): a photon whose
single-scattering albedo at its energy in the cell, scattering over scattering plus
absorption from the opacity functions with the cell's indices lent to them
(`DDMCAlbedoOK`), is below the floor is not converted at a flight start or at a face
(counted as declined, beside the Kompaneets guards), and a walker that a hop or a dwell
brings to a cell or an energy below it is released where it is (counted apart); the
report prints both counts.  The sphere driver takes `--albedo-min`.  Measured on the flat
shell under both pushers against the same analog run: at 0.5 and 0.8 the floor declines
nothing and the lists are bitwise with the floor off; at 0.95 it declines 1.25e7
conversions (every scattering below 0.42 keV) and the 0.3 to 0.5 keV band rises from
0.86 to 0.945 (the part of the band below the floor's energy) while 0.5 to 0.7 stays at
0.92 and 0.7 to 1 at 0.97.  On the Kerr-Schild shell at 0.8 the Thomson bands are
unchanged and the Compton 0.1 to 0.3 keV bands too (0.01 and 0.61).  On the Compton
sphere of `sphere_compton.py` (free-free at the default radius, 100 000 photons) the
floor at 0.8 and 0.95 declines nothing and the three lattice runs are identical; the
driver's survival gate fails there for the analog run as well, since the free-free
parameter 8.8e-6 absorbs nothing and the gate's error is the weight's zero variance,
which is the driver's defect at negligible absorption and not the lattice's.

So the deficit is not a low-albedo effect, and the floor is not its remedy.  The
measured deficit per band is 2.5 to 4 times (1 - albedo) at a cell depth of 3.75 (0.14 at
0.3 to 0.5 keV where 1 - albedo is 0.04, 0.07 at 0.5 to 0.7 where it is 0.017, 0.03 at
0.7 to 1 where it is 0.007, the same under both pushers and in Kerr-Schild), and at a
cell depth of 7.5 (the shell over 4 cells, `sph_leg_nx4`, against the same analog run) it
is 7 to 20 times (1 - albedo): 0.69, 0.79, 0.88 and 0.94 in the four bands from 0.3 to
1.5 keV.  That is absorption during the lattice's excess residence in the cell against
the escape face: a photon that scatters near the face is moved to the cell's center at
its conversion and dwells at the diffusion rate, an excess path over the analog escaper
that grows with the square of the cell depth, and the weight lost on it is (1 - albedo)
times that path.  Without absorption the same excess is the 5 to 9 percent by which the
edge cells' energy density is high, and it costs the luminosity nothing because every
photon escapes in the end; with absorption it is a deficit in the escaping flux at every
energy at which the boundary cell absorbs, 3 percent at an albedo of 0.99 for a cell
3.75 deep and 12 percent for one 7.5 deep.  A floor would have to sit at 0.996 to hold
it to 1 percent, which keeps the whole spectrum below kT analog, so the floor is kept
only for its own regime, an albedo low enough that the analog photon is absorbed in a
scattering or two, where it costs nothing and is exact; it does not touch the shell.
The remedy the measurement supports is a margin: the cell against an escape boundary
is not a diffusion cell.  With the outermost cell analog the shell is right at a depth of
3.75 (above) and at 7.5 (`sph_leg_nx4_margin`: 0.99, 0.98, 0.995 at 0.3 to 1 keV; the
hard bands are 2.5 to 4 percent low there with the photon counts 2 percent low, the
lattice absorbing more at the inner absorbing face than analog at 4 cells across, the
coarse lattice's own discretization and not a free-free effect).

The margin is built (2026-12-14) as `<ddmc> margin`, default 1: a cell within that
many cells of a face of its block that is a mesh boundary whose Monte Carlo condition is
escape is a transport cell (`DDMCMarginCell`, from `BuildDDMCRates` beside
the generator's mask, so the ghosts across a same-level face get the answer their owner
gives).  The margin is counted from the block's own faces, so a margin wider than a
block is refused at start-up; `Mesh` keeps its root level and root block counts
private, so a count from the global cell index would have needed a friend declaration
for `MonteCarloBlock`.  An absorbing or destroying boundary is not counted, which
departs from the proposal: the two boundary functions differ only in the status they
set, a photon that reaches either is lost whether it walked or flew, so the dwell and the
escape are not in competition there, and the lattice's excess residence can misjudge
only the split between heating in the boundary cell and loss at the face; counting them
would have made the deep absorbing base of the disk atmosphere analog at the cost of the
whole speed-up.  A direction with one cell is skipped.  The cube and Lyman alpha drivers set the margin to
0, since their references are the whole lattice; `sphere_compton.py` takes the default
(its outermost cell was already masked by the radius).  Measured against the same
analog runs as G3, the margin against the all-lattice run (margin 0, the outermost cell
on the lattice): the flat shell under the legacy pusher 0.3 to 0.5 keV 0.86 to 1.006,
0.5 to 0.7 0.93 to 0.975, 0.7 to 1 0.97 to 0.973 (errors 0.014 to 0.02; statistically
the same as the run that masked the outermost cell by the radius, 0.99, 0.99, 0.99);
the general pusher 0.89 to 0.99, 0.90 to 0.95 (2.9 sigma; the radius-masked run gave
0.95 too), 0.98 to 0.97; the shell over 4 cells (depth 7.5) 0.66, 0.69, 0.79, 0.88 to
1.13, 1.005, 0.995, 0.96 at 0.2 to 1 keV, the bands from 1 to 8 keV 0.96 to 0.99 as in
the mask run, the coarse lattice's inner face; the Kerr-Schild Thomson shell 0.80,
0.87, 0.95, 0.96 to 1.02, 0.98, 1.01, 0.95 (errors 0.014 to 0.03); the Kerr-Schild
Compton shell 0.1 to 0.2 keV 0.018 to 0.80, 0.2 to 0.3 keV 0.60 to 0.95, 0.3 to 1 keV
0.97 to 0.99 (the 0.05 to 0.2 keV bands hold 1 percent of the photons; the hard bands 3
to 15 keV are 1.02 to 1.04, 2 to 3 sigma, the dwell's energy excursion of the third
mechanism below).  Cost: the margin takes one cell layer from the lattice, 224 of 256
on the shell; the shell runs are 8.6, 21.5 and 14.6 s legacy at 8 cells, general at 8
and legacy at 4, against 78 and 268 s analog, and the Kerr-Schild Thomson and Compton
shells 33 and 182 CPU seconds against 444 and 2286 analog.  With the margin at its
default, the G2 sphere (margin 0 in its input file), the gate sphere runs and the cube
test are bitwise or PASS as before.  The remaining 2 to 4 percent of the 0.7 to 3 keV
bands at a cell depth of 7.5 is the lattice's own discretization at 4 cells across, not
the boundary's.
Under Compton a third mechanism remains in the 0.1 to 0.3 keV bands (0.01 and 0.6, the
emitted spectrum starting at 0.3 keV): the analog escapers there are photons
downscattered on their last scatterings before escape, and the dwell draws its energy
with the table's survival averaged over the whole dwell, so the walker that reaches a low
energy at the end of a dwell carries the absorption of a walker that spent the dwell
there.  The floor does not reach it (the Kompaneets guard already declines those
photons); it is small in the luminosity (the bands hold 1 percent of the photons) and
is recorded, not pursued.

Found on the way, on the G2 sphere (flat spherical polar, the moments of `$TMPDIR/g2m`):
the general pusher's lattice is 4 to 8 percent low in energy density in the three
innermost cells (r over the cell width 1.3 to 3.3) against the legacy lattice, while the
two analog runs agree there (0.999 to 1.009) and the two lattices agree from the fourth
cell out; the report shows 223k face conversions against the legacy's 239k and 72k
flight-start conversions against 59k.  `DDMCFaceTest` runs only on the face step's own
crossing; a step that leaves the cell by curvature, shorter than the straight-line face
step, crosses untested into the diffusion neighbor and converts at its next scattering,
from the center.  The quadrature did not change it.  In Cartesian Kerr-Schild the
deflection over a step is 1e-4 of a cell at r = 6, and on the shell r over the width is
1000, so neither sees it; the fix, if wanted, is to undo a step that ends outside its
cell and redo it to the crossed face (the straight-line fraction), making every crossing
a face step.  A known limit of item 4 until then.

The hop redshift (built 2026-12-14, `<ddmc> hop_redshift`, default true, under the
general pusher in general relativity).  A hop keeps the walker's comoving energy, which
in curved spacetime ignores the redshift between the two cells' fluid frames (1e-4
across a thin shell cell, a percent per cell in the XRB).  The rule first written here,
to conserve E_inf = -u_t e over a hop, is right for a static fluid only: for a fluid on
geodesics (a Keplerian disk) -u_t varies between orbits while the isotropic mean of the
comoving energy does not change at first order, so that rule would redshift a photon
diffusing across a Keplerian disk by about d ln(-u_t), 6 percent from r = 4 to 6.  The
general first-order statement is the acceleration term of the comoving-frame energy
equation, d ln e = -a_i dx^i over the hop's displacement, a_i the covariant spatial
four-acceleration of the frame the walk reads, which is d_i ln(lapse) for a static
fluid (where it reduces to the E_inf rule) and zero for a geodesic fluid.
`DDMCBuildAcceleration` forms a_i = u^j d_j u_i - (1/2) u^m u^n d_i g_mn at every cell
of the table from the covariant four-velocities the table now holds (slots 29 to 32)
and the metric's derivative over a small step (slots 33 to 35); the Christoffel
contraction collapses to the second term by the symmetry of u^j u^l, the flow is taken
as stationary (a snapshot cannot supply u^t d_t u_i; the convective term vanishes for a
static or axisymmetric circular flow and the metric term carries the gravity), and
without boosts the frame is the normal observer, whose acceleration is the lapse
gradient.  On the Kerr-Schild shell the static value is 1/(r(r-2)), the exact
four-acceleration of a static observer in Schwarzschild, to six digits, and the
Keplerian value (`mc_isoth_gr` gained `<problem> keplerian = true`, circular orbits at
sqrt(M)/(r^(3/2) + a sqrt(M)) with u^t from the full metric) is 17 times smaller a
cell off the equator with a_phi zero.  A hop takes the mean of the two cells'
accelerations over the center-to-center displacement (`DDMCHop`, before the position is
moved, so a walker crossing a block face carries the shifted energy); a walker's energy
is referred to its cell's center, so `DDMCShiftEnergy` carries the photon's energy from
where it scattered to the center at a conversion, from the face to the neighbor's
center at a face conversion, and from the center to where the photon is set down at an
emergence or a release.  An advective crossing keeps the energy: the fluid's own
worldline carries only the adiabatic term, which the dwell applies.

Verified per photon on the thick shell (r = 4 to 6, 8 cells, Thomson only, absorbing
inside, the energy at infinity stamped at the first move into a user column of a
scratch build and read back at escape): with the exact static frame at every position
the analog conserves it to 0.06 percent rms (the integrator) and the lattice with the
rule to 0.075 percent rms with a bias of 0.01 percent.  The gate under that frame
(2e6 photons, 4 ranks): the lattice's escaping mean energy is 0.9993 +- 0.0011 of the
analog's and every band from 0.2 to 15 keV sits at the same 1.04 (the lattice escapes
4 percent more weight, the inner absorbing face's discretization, energy-blind);
without the rule the mean is 1.023 and the bands climb from 1.00 at 0.2 keV to 1.32 at
8 to 15 keV, the redshift's signature on a falling spectrum (3.6 to 3.9 percent in the
mean with the stock frame, the ratio 0.8165 over the mean of sqrt(1 - 2/r_birth) of the
escapers).  On the Keplerian shell (r = 12 to 16) the rule
moves the escaping mean energy by 0.2 percent and both lattices are within 0.6 percent
of analog.

Found on the way, and the reason the gate had to be made with the exact frame: the
fluid frame rebuilt at the photon's position (`FluidFourVelocity`) takes the cell's
normal-frame primitive velocity uu^i with the metric at the photon, and uu^i = u^i +
beta^i u^t varies across a cell even for a fluid at rest (beta^r = 2M/r/(1 + 2M/r) in
Kerr-Schild), so the frame off the center moves relative to the fluid by d(uu)/dr
times the offset: 0.7 to 1.5 percent of c at the faces of the thick shell's cells
(0.25 M wide at r = 4 to 6).  Every transform made off the center is Doppler-shifted
by that velocity: the analog run random-walks each photon's energy at infinity by 11
percent rms over its 900 scatterings (median unbiased, the same at stepsize 0.1 and
0.02), and the lattice by 6 percent with a +1.5 percent median bias, because its
frame events are at faces, where the spurious velocity has one sign (outward at an
outer face) and the directions are one-sided.  The escaping mean energy of the stock
runs is therefore 1.8 percent high for the lattice against the stepsize 0.02 analog
and 1.3 percent of the analog's escapers lie below the physical floor.  The thin G3
shell (cells 0.00625 wide) cannot see it; the XRB, with cells 0.1 to 0.3 M wide
where beta^r varies by order unity per M, would broaden every scattering by several
percent.  The cure, applied 2026-12-15: `GetVelocity` stores the cell's coordinate
spatial four-velocity u^i = uu^i - gamma alpha g^{0i} with the metric at the center
(`CellMetric`, where the primitives live), and `FluidFourVelocity` holds u^i fixed
across the cell and solves u^t from u.u = -1 with the metric at the photon (the root
continuous across the ergosphere; the normal observer at x stands in where the stored
u^i admits no timelike frame there), which is exact for a fluid at rest and piecewise
constant for a moving one.  With it the stock analog run conserves each photon's
energy at infinity to 0.06 percent rms, as the exact frame did.  The lattice did not
at first: 3.5 percent of its photons came out 10 to 40 percent low, on paths identical
to the exact frame's, because the same binary with the exact frame forced in the
ghost cells alone restored it.  A ghost beyond a face that is not a block face holds
the boundary condition's extrapolation of the primitives (uu^i copied from the edge
cell, so u^i there is -0.025 to -0.054 at the thick shell's inner ghosts and +0.02
at the outer), and the rate build's centered differences read it: the divergence
slot of the boundary cell saw an expansion of 0.05 per M and every dwell there lost
energy to the adiabatic term, and the acceleration's convective term would read it
in a flow.  `DDMCRealCell` (an active cell or a ghost across a same-level block face,
the rule pass 1 already applied to membership) and `DDMCDifferenceCells` (the two
neighbors where both hold fluid, else the cell and the one that does) now serve the
divergence in both branches and the convective term, so the differences are
one-sided at the lattice's boundary faces.  After both: the lattice conserves the
energy at infinity to 0.075 percent rms per photon with the stock frame, the thick
shell gate without the exact frame gives 0.9995 +- 0.0011 in the escaping mean
energy with every band from 0.2 to 15 keV at 1.03 to 1.04 and 1.0233 with the bands
climbing to 1.31 when the rule is off, and the thin G3 shell is statistically
unchanged (1.0027 +- 0.0037 in the mean energy, the bands within their errors of
the earlier run).  The one-sided difference reaches the flat branch too: on the flow
cube (`ddmc_cube.py --beta --profile homologous`, 16 cells, mb 8) the ghost beyond a
mesh face holds the edge cell's velocity, so the centered difference gave the edge
cells half the expansion along that axis, and the one-sided one gives them the
interior's value (checked by a print: 2.4e-11 per cm at the edge and at the center);
the lattice's escaping mean energy against analog moves from 0.983 to 0.974 at beta
0.1 and from 0.944 to 0.930 at 0.3, paths unchanged within 0.3 percent, so the
lattice's cold bias in an expansion was partly hidden by the error and the cube's
energy gate of 0.02 now fails at beta 0.1 (the static cube passes, pull +1.7).  Also
found: a
reflecting inner Monte Carlo boundary under the general pusher on this shell sent
photons through the polar boundary with energies above the source's (the known polar
runaway) and the run stalled; the gate keeps the absorbing boundary.

G4 (2026-12-15, `$TMPDIR/g4`, the tree `$TMPDIR/xrbtree` built from
`athinput.xrb_count_tau3` with `nout = 4`, 1e6 photons, 48 ranks, the Kompaneets table
with the free-free survival, `tau` 3, margin and hop redshift at their defaults; the
snapshot's 464 blocks on 8 levels).  The lattice stands in for 80 percent of the
scatterings (1.9e8 in 7.3e6 dwells against 1.5e8 left analog, of the analog run's
7.2e8), with 4.4e6 hops, 2.2e6 advective crossings, 0.56e6 face conversions and 0.1e6
at flight start, 0.6e6 emergences (48 000 through level jumps), 0.93e6 conversions
declined by the Kompaneets guards, no budget stops and no clamped probabilities; the
transport wall time falls from 480 s to 393 s, 1.22 times, against the count's ceiling
of 5 in scatterings; at `tau` 2 it rises to 556 s (11.3e6 dwells, the cells of depth 2
to 3 costing more on the lattice than analog).  The time is not in the scatterings the
lattice removes: a scattering in a cell of depth 10 is a flight of a tenth of a cell,
one or two steps of the integrator, and the 1.5e8 left are in cells of half-width depth
0.06 to 2, where a flight crosses whole cells at ten steps each and the face test runs
at every entry into a diffusion cell; the remaining steps plus the lattice's own events
(a dwell with its Kompaneets draw, a conversion with its frame transforms) hold the
time, as the random walk found on the hires count.  The profile (2026-12-15, gprof on a
`-pg` copy of the tree, `$TMPDIR/xrbprof`, the same input file at 2 intervals of 2e5
photons on 48 ranks, `$TMPDIR/g4/profL` and `profA`, per-rank profiles summed) settles
it.  The transport is the general pusher's integration in both runs: `GeneralPusher::Move`
and its children are 1114 s of CPU in the lattice run and 1149 s in the analog one, the
lattice's own functions (the face test, the flight-start conversion, the walk with its
Kompaneets draws, the hops) 35 s, and the scatterings themselves 23 s in the analog run.
The analog run takes 1.08e9 RK4 steps for 8.2e7 scatterings, the lattice run 1.01e9 for
1.7e7: the 6.5e7 scatterings the lattice removes cost 7.3e7 steps, about one each, since a
flight in a cell ten mean free paths deep is a tenth of a cell and one step, while the
other 1.0e9 steps, 2500 per photon at 1.1 microseconds each, are flights across thin
cells at ten steps per cell (`stepsize` 0.1 with `varystep`).  The lattice's ceiling on
this snapshot is therefore the share of steps in diffusion cells, 7 percent, not the
share of scatterings, 80 percent; the profiled pair's transport wall times are 75.3 s
and 78.9 s, 1.05, and the 1.22 of the full runs is within the run-to-run spread of the
slowest rank.  The hires count's ceiling of 2.8 was a ceiling in scatterings and is
expected to fall the same way, so G5 is a check of accuracy, not of speed.  Within a
step, the metric's inverse and its derivative (`FillInverseDerivative` 333 s, the
metric and inverse evaluations about 300 s more) are most of the cost, the opacities
(Compton and free-free, once per step) about 75 s.  Setup is 45 s of wall time on
either run: the Compton cross-section table built whole on every rank
(`GenerateComptonTable`, 7 s of CPU per rank, 346 s in all), the rate build run twice per
block and in the analog run too, since `report = true` builds the mask (393 s, most of it
the general pusher's two-point quadrature of the metric in `DDMCCellGeometry` over every
ghost cell), and `GRUser`'s metric arrays, whose `CartesianKerrSchild` reads `<coord> a`
and `m` from the parameter input by string at each of its 5.7e8 calls (120 s).  The
levers for these runs are therefore the step count (the first-order `stepsize`
dependence is what holds the step at 0.1 of a cell; a second-order extinction along the
step would let it grow, and a straight-line step far from the hole, where the metric is
flat to the step's accuracy, would skip the metric derivatives), not the lattice.
The setup was cut the same day: the MonteCarlo constructor builds the Compton table once,
each rank computing a share of its rows and gathering the rest; `mc_readhdf_gr` reads
`a` and `m` once in `InitUserMeshData`; and the rates are built once, after the
problem generator's hook (at startup and on a block's arrival) or after
`SetupBlockFromFluid` in a dynamic run.  `SetupBlockFromFluid` had built them before
`GetVelocity`, so a dynamic run's divergence and general-relativistic frame were the
previous cycle's; a static run rebuilt them after the hook and was unaffected.  The
cut also exposed `MonteCarloBlock::nphrun` left uninitialized where a problem generator
supplies the emission (`mc_sphere_isoth`), which put garbage in the run's `ntot` and
the photon list's header once the heap layout changed; the constructor now zeroes it.
Checks: the Thomson and Compton cubes (`mc_sphere_isoth`, one rank) and the thick
Kerr-Schild shell (one rank) bitwise against the binary before the change, the table
from four ranks bitwise against the serial one, and the X-ray binary on 48 ranks with
the same lattice (4 428 488 diffusion cells) and the same table, its setup 37 to 40 s
before and 10 to 11 s after.  The step-size lever was then measured (2026-12-15,
`$TMPDIR/stepconv`, the profiled input file with one interval of 2e5 photons, analog,
one seed, 48 ranks, `stepsize` 0.4, 0.2, 0.1, 0.05 and 0.025): escapers 101 161,
101 342, 101 185, 101 124 and 101 147 (binomial error about 220), the absorbed and
removed counts as flat, the escaper counts in each band from 0.1 to 30 keV flat to
about 1 percent, and a straight-line fit putting 0.1 within 0.01 percent of the
zero-step limit (chi-squared 0.6 on 3 degrees of freedom).  This snapshot has no
measurable step-size dependence, so the trapezoid extinction has nothing to remove
here; the transport wall time was 20, 26, 34, 54 and 88 s, so `stepsize` 0.4 is
1.7 times faster than 0.1 at no measured cost, the face stops bounding the gain.
The hires count's linear trend (`compton_mrw_plan.md`, 2026-10-17, about 9 percent
between 0.05 and 0.5) was measured before the general pusher's fluid frame was taken
from the cell's u^i and has not been repeated; that repeat on the cluster (the short
hires input file at 0.05, 0.1 and 0.5, one seed) decides whether any step-size
dependence remains and whether the step can be raised in production.  The step's own
cost was cut next (2026-12-16, `$TMPDIR/rhsbench`, `$TMPDIR/rhschk`): each RK4 substep
filled the 16 entries of g^{ab} and the 64 of its derivative and contracted them with k,
while in Cartesian Kerr-Schild g^{ab} = eta^{ab} - f l^a l^b puts every contraction
through the one scalar L = l^a k_a, so `MCCoord::GeodesicRHS` (the former body of
`GeneralPusher::SubStep`, kept as the default for every other coordinate class, and
called by `RK4Step` directly, `SubStep` being removed) is
overridden in `MCKerrSchildCartesian` by the contracted form, and the `std::hypot` in
`PointQuantities` became a plain sum of squares (its overflow guard cost a third of the
point evaluation).  A substep went from 132 ns to 37 ns in a standalone benchmark,
agreeing to 4.5e-16.  Checks: the spherical Kerr-Schild thick shell, which keeps the
default path, bitwise against the binary before; `poltest.py` passes (Cartesian
Kerr-Schild); the XRB on 48 ranks, five alternating analog pairs at 2e5 photons, escapers
101 189 against 101 220 in the mean (error about 100), wall time 23.2 to 29.9 s before and
16.5 to 22.4 s after (medians 23.7 and 17.0, 1.39 times), and the lattice pair 43.7 s
against 27.9 s (1.56 times) with escapers 102 921 and 102 919.  The bands (`band_luminosity.py`, lattice over analog
with the error from both runs' four-output scatter): total 0.94 +- 0.04, 0.1 to 0.3
keV 0.86 +- 0.08, 0.3 to 1 keV 0.90 +- 0.05, 1 to 3 keV 0.94 +- 0.05, 3 to 10 keV 1.06
+- 0.28; every band within 2 sigma of the scatter, which is the gate, but the scatter
is the input file's: with `weights = emission` and the energy drawn flat in log E over
0.01 to 30 kT, 223 of the analog run's 1.8e6 escapers carry 27 percent of its weight
(effective samples 150 to 500 per output of 2.5e5), and below a cut at the top 0.01
percent of weights the lattice is 4 to 11 percent high at 0.1 to 3 keV at 2 to 3 sigma
of the per-photon errors while the uncut bands are 6 to 16 percent low; the escaper
counts, which the tail does not touch, put the lattice 4 percent above analog at 0.3 to
3 keV (0.2 percent errors), the sign and size of the thick shell's extra escapers.
Whether the lattice's spectrum differs from the analog's by more than the extra
escapers is not decided at this photon count; the gate's statement is met.  A run of
both with `weights = equal` was no help: the photons then sit where the emission is,
the absorbed interior, 0.2 percent escape (7200 of 4e6), and the lattice runs it in 29
s against the analog's 849 s, 29 times, which says where the lattice pays and that the
emission-weighted run's photons are born mostly where it does not.

What the survey found.  The walk is nearer covariant than the sketch above assumed.
The lab time of a dwell, `gam * ct`, and the drift, `gam * beta * ct`, are `u^t ct`
and `u^i ct` in coordinate components, which is the general-relativistic statement
already; the walker's energy is comoving; the frame transforms the lattice calls
(`TransformToComoving`, `TransformToCoordinate`, `FrequencyShiftComoving`) have GR
branches that the general pusher's transport already exercises.  What is written for
flat space:

1. The widths.  `DDMCCellWidths` takes coordinate widths and `DDMCFaceFactors` patches
   the spherical-polar cell by hand.  In Kerr-Schild the spatial metric is off-diagonal
   at order 2M/r, so the proper length of a cell's edge (what `MRWFrame` calls `W`) and
   the perpendicular distance between its two faces differ by tens of percent near the
   horizon, and the edge length is the wrong depth for leakage.
2. The directions at faces.  `DDMCEmerge`, the return branch of `DDMCFaceTest` and its
   cosine take the face's coordinate axis for its normal.  In a Gram-Schmidt tetrad
   only one of the three face normals is a leg.
3. The fluid data.  `DDMCComovingEnergy`, the drift interpolation of `DDMCWalk` and the
   advective crossing read `vel` as (gamma, gamma beta); GR builds hold `uprim` and
   assemble the four-velocity on demand.  The divergence slot is the flat div(beta).
4. The hooks.  `GeneralPusher::Move` calls nothing of the lattice; `FaceStep` does not
   say which face it aims at; the constructor refuses `<ddmc> enable` under the general
   pusher.
5. Polarization.  A conversion zeroes the Stokes columns; the general pusher carries
   the coherency tensor.

Build, in this order, each item gated before the next:

- **The cell frame** (item 1).  Under the general pusher `BuildDDMCRates` builds, for
  every cell including the ghosts, the normal observer's tetrad at the cell center, the
  lapse, the fluid four-velocity in coordinate components and on the tetrad legs (gamma
  and beta_tet, as `MRWFrame` forms them), the proper volume sqrt(gamma_ij) dx1 dx2 dx3
  and the proper area of each face from the induced metric at the face center.  The
  depth along a face pair is the volume over the mean face area, and a face's rate is
  2 A_f / (3 V (chi_c Delta_c + chi_n Delta_n)), the finite-volume form that
  `DDMCFaceFactors` writes by hand for the spherical cell.  The legacy pushers keep
  their routines, so every flat result stays bitwise; the two forms agree to second
  order in the cell size, which a gate checks.  The rate table gains the frame
  quantities the walk needs per dwell (gamma, beta_tet, u^mu, lapse) so that nothing
  is evaluated per dwell that the build can hold.
- **Face normals** (item 2).  `DDMCFaceNormal(cell, face, frame)`: the face's covector
  carried to the comoving tetrad, its spatial part normalized; `DirectionAboutNormal`
  draws a direction with the given cosine and azimuth about it.  The emergence, the
  return and the conversion cosine use them under the general pusher; under the legacy
  pushers the normal is the axis and `FaceDirection` is unchanged.  Under the general
  pusher the direction goes to coordinates through `TetradToCoordinate` with the
  comoving tetrad at the photon, the same route `DDMCLeave` takes now.
- **The fluid through the frame** (item 3).  The comoving energy of a transport photon
  by `FrequencyShiftComoving`; the drift in coordinate units with u^i interpolated
  across the cell, the face reached in coordinates (the flat code's `scale` becomes the
  identity in that form, and the legacy spherical case keeps its orthonormal reading);
  the divergence slot holds the expansion scalar, a centered difference of sqrt(-g) u^i
  over sqrt(-g); the dwell's moments through `UpdateMomentsMRW` with the frame's
  beta_tet and gamma; the coordinate time of a dwell u^t ct, the budget u^t dtp.
- **The hooks** (item 4).  `DDMCBeforeFlight` at the top of the per-photon loop in the
  do-while form of the Cartesian pusher; `FaceStep` records the face and side it aims
  at, and `DDMCFaceTest` runs on that face before `UpdateZone` when the face step was
  the one taken; a lattice event invalidates the metric and connection caches; the
  constructor's refusal is lifted.
- **Polarization** (item 5): refused with the lattice under the general pusher in
  this phase; the tensor reset at a conversion is D6's.

Tests, all against analog on the same binary unless said otherwise, the tools of
`tst/montecarlo/sphere_compton/`:

- G1, flat space through the GR machinery: `mc_sphere_isoth` built with
  `--coord=minkowski -g` (the generator sets the four-velocity there, a small edit);
  `ddmc_cube.py` (the exact first-passage check) and `sphere_compton.py` static and at
  beta 0.1, uniform and homologous, with the Cartesian pusher's numbers as the
  reference: paths within 1 percent, energies within the 2 to 3 percent D4 measured.
- G2, the finite-volume rates against the legacy ones: the sphere in spherical polar
  under the general pusher (`--coord=spherical_polar`, `general_pusher = true`, flat)
  against the legacy spherical pusher, both lattice, same input: spectra and escape
  fractions within the sampling scale.
- G3, curved spacetime: a shell of `mc_isoth_gr` at R = 6 with Thomson or Compton
  scattering added at an electron-scattering depth of 30 across it, a = 0 and a = 0.9
  (the off-diagonal metric), free-free emission inside: the escaping luminosity,
  spectrum and the energy density in the shell, lattice against analog; the report's
  counts.  The shell reaches the poles, where the general pusher loses 0.02 percent of
  photons on both sides of the comparison; the theta range is not restricted.
- G4, the XRB on this host: `mc_readhdf_gr` on the 128-cubed snapshot
  `edd_survey.full.00600.athdf` (464 blocks, 8 levels, 7 GB; the decision run put 80
  percent of its scatterings in lattice cells), 1e6 photons, 48 ranks, `nout = 4`:
  the four bands of `band_luminosity.py`, the escape and absorption counts and the
  cost ratio, lattice against analog.  Gate: bands within the output scatter; the
  speedup recorded against the 2.8 ceiling of the hires count.
- G5, the hires XRB against `d01_emis2` at the production thresholds on the cluster
  (the user's run): bands within the analog output scatter, the image, escape and
  absorption counts, the cost ratio with the measured-cost partition on.

Record: the guide's Section "Curved spacetime" rewritten to what was built, a "What D5
built" section with the measurements, the `CLAUDE.md` discrete-diffusion entry; the
wiki page is D6's.

### D6. Production features

Free-free photons born inside diffusion cells as walkers; weight window and roulette
on the lattice (`WeightWindow` on the cell, `RouletteOrAbsorb` after survival); dynamic
runs (the held rates, the restart record carrying `ddmcp` through `PackForRestart`,
and the budget stop once the held status exists as a feature of dynamic runs in
general, which is a separate item decided 2026-10-28 and not part of this phase); the
wiki page.  Tests: `mc_hotjupiter`-style dynamic cadence on a
Compton deck; one-rank bitwise restart.

### R0. Resonance design note

Append to `ddmc_guide.tex`: the frequency lattice in x with bin widths, the bin-averaged
Voigt extinction (Smith et al. equations 12 to 14, or quadrature of `XsecVoigt`), the
spatial leakage per (cell, bin), the frequency leakage k_x between neighboring bins
(their equation 11), the core bin at or above twice the core-wing transition, the
frequency hybrid: a (cell, bin) with tau below threshold is transport, a walker
leaking into it emerges with its frequency drawn in the bin, a transport photon
entering a thick (cell, bin) converts by P; the Doppler and temperature rescaling at a
hop by the sampled-direction transform of D4; what the Fokker-Planck form drops (core
redistribution, recoil, detailed balance) and where that matters for the hot Jupiter.
The per-(cell, bin) rate table and its memory (nbin times the gray table).  Gate: user
approval.

Written 2026-10-30 as Section "R0: the resonance line, design note" of the guide, with
six decisions put to the user: one comoving-frequency grid for the mesh set by
`line_temp` (not Smith's per-cell Doppler grid); the hop keeps the comoving frequency
and the velocity gradient acts over the dwell (D4's rule, not their equations 19 and
20); entry into the lattice in frequency by scattering, no interface probability at
frequency faces; Smith's core bin rather than a redistribution matrix; the hot Jupiter
Lyman alpha runs stay on the legacy spherical-polar pusher (their decks already do);
the line code in a new `ddmc_line.cpp`.  Keys proposed in `<ddmc>`: `line`,
`line_temp`, `xmax`, `dx`, `core_width`.  Also found: the hot Jupiter's core-skipping
hook runs on walkers through `UserWorkInMove` and must be off with the lattice, and
the hot Jupiter snapshots on disk are ionization-only, so the lattice's reach there
is measured in R3 on a wind snapshot.

### R1. Static line

Build: the frequency lattice on the D1 and D3 machinery, the resonance opacity per bin.
Tests: the Neufeld slab (`J(x)` of Harrington 1973 and Neufeld 1990) and the uniform
sphere against Dijkstra et al. 2006 and against the analog kernel at matched a tau_0;
the time-dependent pulse of Smith et al. section 5; resolution in x and z scanned
together per their matching condition.  Gate: analog agreement converging with both
resolutions.

Built 2026-10-30 (guide Section "What R1 built"): `src/monte_carlo/ddmc_line.cpp` on
a `ddmc.cpp` refactored to one membership test (`DDMCIsNode`), bitwise on the gray
runs; keys `line`, `line_temp`, `xmax`, `dx`, `core_width` in `<ddmc>`; the report
adds the nodes, the frequency hops, emergences and returns.  Departures from R0:
the frequency interface has the conversion probability sqrt(2 pi) / (2 dx) with the
rest reflected about the bin edge, and a frequency emergence lands at the crossed
edge plus a step's overshoot (without them the spectra were 5 to 7 percent low where
the node band ends on the peak; `freq_interface_toy.py` is the one-dimensional check
that chose the pair); a virtual bin beyond each end of the grid; a frequency hop draws
the energy in the new bin; `nscp` saturates; the analog sampler's `u_0` follows
Laursen et al. 2009 (the old 0.96 x cost 94 percent of a run).  Tests
(`tst/montecarlo/lya_lattice/lya_lattice.py`, 4000 photons, 32 cells, dx on the
matching line): slab against Neufeld and sphere against Dijkstra at a tau_0 = 1e5 to
1e7, medians within 0.1 bin and Kolmogorov distances 0.016 to 0.027 (scale 0.016);
against the analog kernel on the slab at tau_0 = 1e6 and 10 K with the band edge at
1.1, 0.7 and 0.5 of the peak, within 1.1 times the two-sample scale, 1000 to 5000
times cheaper; the resolution scan converging, with the finding that the node band
narrows as cells shrink (x_edge ~ tau_cell^1/2) and the cost returns once the band
ends inside the peak (31000 analog scatterings per photon at 64 cells).  The pulse
test of Smith et al. section 5 is not run (static runs only).  `mc_lya_lattice`'s
medium is the cells whose centers lie inside the radius, the rest at 1e-20 of the
density with the deck's floors below it (the default `dfloor`, 3.5e-18 cgs, made the
empty cells diffusion cells).

### R2. Moving line, and retiring the stub

Build: the hop rescaling.  Tests: an expanding shell against analog; the red and blue
peak asymmetry, which Smith et al. could not reproduce with a core bin that blocks
leakage across the line center, measured against analog so the limitation is known
here.  Then `MRWResonanceAcceleration` is removed.  Gate: the asymmetry error recorded
and judged.

Built 2026-10-30 (guide Section "What R2 built"): no hop rescaling (D4's drift and
adiabatic shift already act on the walker's comoving energy and R1 made a shift across
a bin edge a frequency crossing); the one rule added is that the core bin takes no
adiabatic shift, since a core scattering redraws the frequency and erases it (with the
shift the lattice was 8 percent redder than analog at one Doppler width; without, 4).
`MRWResonanceAcceleration`, its escape-time sampler and `UpdateMomentsAcceleration`
removed; `<randomwalk> enable` with `scattering = resonance` refused.  Tests
(`lya_lattice.py --checks moving`, the sphere at tau_0 = 1e6 and 10 K, 4000 photons,
lattice at 16 and 32 cells against analog): a uniform flow (frame bookkeeping, no
drift) agrees to 1.2 scales; the homologous expansion at 3 and 10 Doppler widths to
0.9 to 1.5 scales in the spectrum, at 1 Doppler width to 2.0 to 2.6 with the red
fraction 0.01 to 0.02 high and the mean x one Doppler width redder out of 13; paths
within 5 percent except 13 percent long at 16 cells in the strongest flow.  The
one-dimensional toy `freq_drift_toy.py` (the lattice's rules against the kinetic walk
with the real wing kernel x' = x - 1/x + N(0,1), no spatial transport) reproduces the
code's departure at a moderate drift and finds no rule variant that removes it
(keeping the walker's offset at a frequency hop, D4's spatial rule, is redder, so the
uniform redraw stays); the departure is the lattice's discretization, judged
acceptable for the hot Jupiter's lattice region, where the flow is below the thermal
width.  Asymmetry: the drift in the wing bins and its erasure in the core carry the
red/blue asymmetry, and the core bin does not block it.

### R3. The hot Jupiter

Tests: `mc_hotjupiter` against its analog run at equal photon count: the Lyman alpha
emergent spectrum and transmission, the photoionization coupling unchanged
(`ruser_meshblock_data[1]`), the cost and `scattering_histogram.py`.  Gate: agreement
within the analog scatter and the speedup recorded; the wiki page updated.

Status (2026-10-31): done; the record is the guide's Section "What R3 built".  The
phase was mostly the lattice in spherical polar coordinates, which the hot Jupiter
needs and which no test had exercised: `lya_lattice.py --checks rsphere` (a second
build, `--path-spherical`) found a polar-axis defect (`DDMCPoleFace`), the overflow of
the scattering column past `INT_MAX` (now saturating), and the leakage rates in the box
form, wrong for a curved cell (`DDMCFaceFactors`); with them the spherical sphere
agrees with Dijkstra et al. to 0.01 bin at 1e6 and 1e7, and the spherical expansion
with its analog run to 0.5 to 1.3 scales.  The core bin's exit into a non-node bin is
the kinetic rate (a visit table at setup, `DDMCLineCoreVisit`; the harmonic rate made
the core-only slab's path 1.5 times the analog one), and the core bin is a node only
where the cell is thick at the core's edge, not on the bin's average.  The hot Jupiter
(2000 recombination photons, equal weights, which the comparison needs: the emission
weights span fifteen decades and two analog seeds then differ as much as the lattice)
agrees with both analog seeds within the two-sample scale with the transmission equal,
the lattice holding one percent of the cells and 30 percent of the scatterings, at
1220 CPU seconds against 1552.  The snapshot's base is at the edge of the lattice's
regime (a cell must be about 7e4 deep at line center for the core bin at 8000 K);
a denser base would gain more.  The photoionization coupling was not exercised
(`nion = 0`).  Deferred: a graded bin width next to the core (the harmonic
core-to-node rate at a wide `dx` misstates the core residence), the core bin's memory
of its entry side, the emergence and reconversion at periodic mesh faces, and an
angular decomposition of the spherical test mesh (its radial shells serialize the
ranks).

### R4. The core edge inside the Doppler core

Why: on the production hot Jupiter deck (stellar Lyman alpha and photoionization,
equal weights, the analytic 7000 K atmosphere, `~/mc_test/hot_jupiter/combo`) the
lattice of R3 holds no cell at all: a cell must be thick at $|x| = 3.3$, and the base
is $7\times10^4$ deep at line center, 1.3 at the core's edge.  Yet 84 percent of the
run's scatterings are made in cells more than 4000 mean free paths across at the
photon's frequency, and 68 percent by one photon of a thousand (330\,000
scatterings, 157 of the 157 wall seconds of the cycle; 96 percent of the photons
never scatter).  The deep photon sits in the Doppler core of a cell that is thick
at $|x| < 2.7$ and thin outside, and the single global core bin cannot hold it.

Design (the toy is `tst/montecarlo/lya_lattice/core_edge_toy.py`, kinetic core visits
against a hybrid walk, frequency only):

- Each cell gets its own core edge $x_c$ (`ddmc_line_xc`, reference Doppler units):
  the largest $|x|$ at which $k(x)\,W \ge$ `tau`, by bisection on the Voigt
  extinction, capped at `core_width`; a cell whose edge in its own Doppler units is
  below `<ddmc> core_min` (default 2, where a kinetic visit is 260 scatterings) is
  not a diffusion cell.  The wing bins are unchanged and are nodes only where the
  full core is (the extinction falls outward, so a partial core has no wing nodes).
  The core node is the band $|x| < x_c$ of the core bin; `DDMCLineNode(cell, e)`
  tests the energy against it and the bin-level test keeps its meaning.
- The core walker's extinction for the scatterings a dwell stands for is the mean of
  $k$ over the node (flat $J$ within a thick core), its exit through either frequency
  face the kinetic rate $k/(2N)$ with $N(x_{\rm loc}, s)$ from a two-dimensional
  visit table over the local edge and the Doppler scale (the R3 table was one row,
  $x_{\rm loc} = 3.3\,s$), bilinear in $\log N$.  The emergence frequency is the
  edge plus an overshoot drawn from the quantiles of the exit overshoots of the same
  visits: the toy's exits land at a mean 0.19 to 0.23 Doppler widths beyond the edge
  for $x_c$ of 1.5 to 2.5 (near exponential, $d_{99} \approx 0.95$) and 0.31 to 0.46
  with a heavier tail at 3.0 to 3.3, where the Lorentzian exits join; the R3 rule, a
  uniform fraction of a Rayleigh step (mean 0.63), places the photon three times too
  far out, into a cell $e^{-2 x_c d}$ thinner.  An entry into the node from a
  scattering is admitted with probability 1 (Kac: the mean sojourn from the
  stationary entrance distribution is $1/p_{\rm out}$, so the stationary exit rate
  balances the kinetic entries exactly).
- The visit table is written to `<ddmc> visit_file` after its build and read from it
  when the header (line temperature, core width, core minimum, visits, grids) matches,
  so that the setup, 40 s today and about twice that with the second dimension, is
  paid once per deck.
- The core node's spatial leakage: the R3 code diffused the core walker with the
  bin-mean $k$, which is $e^{x_c^2}/(2 x_c^2)$ too large at the edge frequencies
  that carry the flux (a factor 20 at $x_c$ 2.6, 700 at 3.3; the slab and sphere
  tests cannot see it, their core mean free path being $10^{-6}$ of the medium).
  With $J$ flat across the node, each face's rate is the average over the node of
  the per-frequency rate $2/(3W(k(x)W + k_n(x)W_n))$ (Simpson in $x = x_c\cos\theta$,
  64 intervals, which resolves the $e^{x^2}$ rise at the edge), the neighbor's
  node or the boundary form by frequency; the frequency of a hop is drawn in
  proportion to that face's per-frequency rate and then tested against the
  neighbor's node (hop or emerge at that frequency), the force deposit at a hop
  uses $k$ at that frequency, an advective crossing draws uniformly in the node,
  and the conversion of a transport photon at a face uses $k$ at its own frequency.
- The report counts the cells with a partial core edge and their mean edge.

Tests and gates: `core_edge_toy.py` (the visit lengths and exit law, and the hybrid
walk's scatterings and visits to reach $|x| \ge X$ against the kinetic walk, within
the sampling scale for the quantile exit and the measured failure of the Rayleigh
rule); the lya_lattice checks unchanged (slab, sphere, rsphere, analog, moving);
a new `coreedge` check, the slab at $\tau_0$ of $10^4$ and $10^5$ against its analog run
at 8 and 32 cells, where every cell has a partial edge; the production deck's Lyman
alpha type against its analog run (spectrum, transmission, the scattering
histogram, the per-photon lifetimes) and the saving.  Gate: the slab within the
analog scatter; the hot Jupiter within the two-sample scale with the longest-lived
photon no longer setting the cycle's wall time.

Status (2026-11-22): built; the record is the guide's Section "What R4 built".  The
visit table is a stationary chain per point (200 visits and 1e6 scatterings, or 20 000
visits), its exits kept as 65 tail-weighted quantiles, cached in `<ddmc> visit_file`;
the core walker's spatial rates are the node averages.  `coreedge` passes at tau0 1e4
and 1e5 (x within 1.3 scales, paths within 1.4, 20 to 400 times cheaper); the slab and
sphere checks are unchanged; the production hot Jupiter's Lyman alpha type agrees with
its analog run to K = 0.001 at 20 000 photons with the transport wall time 6.4 s against
377 (the longest-lived photon 6 s against 345).  Open: the entry-exit correlation of
short visits (5 to 10 percent at an edge of 1.5), the 1.2 ms per scattering of the
analog hot Jupiter deck (a profile is in hand), the table's cost above x_loc of 5.

The radiation force, measured (2026-11-22, after R4).  The production hot Jupiter has
no power on it: its 20 000-photon lattice and analog runs agree in every lattice cell
(11 524 cells with a force; pulls mean 0.00, rms 0.67) but the force there is noise in
both, the net flux through the deep atmosphere being the 90 photons in 20 000 that reach
the inner boundary.  The slab of `coreedge` is where every photon crosses the lattice
(`$TMPDIR/force_slab`, `mcsrc` and `mclab` outputs, an HDF5 build of `mc_lya_lattice`;
`scratchpad/force/cmp_slab.py`).  Two things came out of it.  (1) With the source on a
cell face, as the test's mesh puts it, the lattice moves the source half a cell: a
converting photon is placed at the cell's center, so the lattice's source sits at the
center of the cell that holds the origin, the escape split goes 0.516/0.484 and the
source cell's flux is zero; a mesh shifted by half a cell (source at a cell center)
removes all of it, and that is the geometry the force comparison uses.  (2) The lattice's
flux was 8 percent low in the cells beside the source and 1.5 percent low across the
slab while the analog's was flat to 0.1 percent: the move from the scattering point to
the center at a birth conversion was never deposited, and the photons that enter a
diffusion cell through a face and convert lose the displacement from that side.
`DDMCConvert` now deposits that move in the flux (`DDMCHopDeposit` with the move as the
sign times the half-width) and the flux is conservative to 0.1 percent.  It deposits no
force: charged at a hop's extinction, the core's harmonic mean on the frequency lattice,
the move made the slab's force 1.6 times the analog one (the flux and force of the slab
outside the core are carried by wing photons at a far smaller extinction, and the
converting photon reached its scattering point as one of them, its force on that leg
already in its flight's deposit); without it the force agrees.  Result at 400 000
lattice and 40 000 analog photons on the shifted slab at tau0 1e6: the half-slab force
integrals 0.99 +- 0.08 and 0.95 +- 0.07 of the analog's (the error the analog run's),
the 32 per-cell pulls mean 0.15 and rms 1.09 (so `RadforceF_err` is right on the
lattice), the lattice's force equal to -dE/dx/3 of its own energy density cell by cell,
the outermost cell 2.6 sigma high (a boundary-cell effect, as the cube's), the energy
density 1.00 to 1.07 of the analog's across the slab and 1.12 in the edge cells.  The
change touches the moments only (no random number is drawn), so the list-based tests
are unaffected; the gray moment comparisons of D1 (the atmosphere's flux) were not
rerun.  The gate is `lya_lattice.py --checks force` (needs an `-hdf5` build): the slab at
`--tau-force` (1e4) shifted by half a cell, the lattice at 100 000 photons against the
analog run at 10 000, from the `mclab` and `mcsrc` outputs; the lattice's flux flat
within each half to `--gate-flux` (0.02; it is exactly flat by construction once the
conversion's move is deposited, and 8 percent off without it), the half-slab force
integrals within `--gate-analog` sigma, the per-cell pulls' rms below `--gate-pull`
(2); first run: pulls -0.48 and -0.65 on the halves, rms 0.94, each run's force over
its own -dE/dx/3 0.83 to 1.06 per half.  The boundary cell, against an analog run of
160 000 photons: the lattice's edge cells are high in force by 13 to 20 percent (pulls
2.7 and 1.9, the same sign at both edges) and in energy density by 14 percent against 2
to 5 in the interior, the force following the lattice's own pressure gradient; at `tau`
6 the excess is 6 to 8 percent in the force and 11 to 13 in the energy density, the
whole slab's energy 1.01 of the analog's instead of 1.04, at 1.7 times the cost.  So it
is the lattice's first-order edge effect at its threshold depth, as the cube's, and not
the estimator; nothing to fix, `tau` is the knob.

## 6. Keys and the wiki

A block of its own, `<ddmc>`: `enable`, `tau` (the cell threshold on the full width,
default from D1), `report`, and in R1 `line`, `line_temp`, `xmax`, `dx`, `core_width`.  Nothing is read
from `<montecarlo>` or `<randomwalk>`.  The report lines follow the random walk's
(`accel_report`): conversions each way, hops, scatterings replaced, budget stops,
declines by reason, level-jump stops, the histogram of scatterings by cell thickness.
A wiki page Discrete Diffusion (beside Random Walk Acceleration) is proposed for
approval when D1 passes, with the keys, the report, what a walker loses (Section 2.7)
and the rule that the two accelerations do not combine.

## 7. What exists to reuse

- `KompaneetsTable` (`kgreens.cpp`) with its `Quantile` and `Survival`, the guards of
  `MRWTrigger`, `UpdateMomentsMRW`, the decline counters and `accel_report`.
- `CellGeometry` and `MRWFrame`: the cell as a box in the comoving or tetrad frame.
- `TransformToComoving`, `TransformToCoordinate`, `LorentzTransformFrequencyShift`.
- The BUFFERED exchange, `PackAll`, the load-balancing payload, `PackForRestart`.
- `tst/montecarlo/sphere_compton` with `sphere_theory.py`, `band_luminosity.py`,
  `disk_atmosphere.py`, the XRB decks and `d01_emis2`, `scattering_histogram.py`.
- `XsecVoigt`, `ResonanceLineOpacity`, `ScatterResonanceLine`, `mc_hotjupiter`.

## 8. References

Densmore, J. D., Urbatsch, T. J., Evans, T. M., Buksas, M. W. 2007, J. Comput. Phys.
222, 485.  Densmore, J. D., Thompson, K. G., Urbatsch, T. J. 2012, J. Comput. Phys. 231,
6924.  Smith, A., Tsang, B. T.-H., Bromm, V., Milosavljevic, M. 2018, MNRAS 479, 2065
(arXiv:1709.10187).  Wollaeger, R. T., van Rossum, D. R., et al. 2013, ApJS 209, 36.
Abdikamalov, E. et al. 2012, ApJ 755, 111.  Cleveland, M. A., Gentile, N. 2014,
J. Comput. Theor. Transp. 43, 6.  Gentile, N. A. 2001, J. Comput. Phys. 172, 543.
Habetler, G. J., Matkowsky, B. J. 1975, J. Math. Phys. 16, 846.  Harrington, J. P. 1973,
MNRAS 162, 43.  Neufeld, D. A. 1990, ApJ 350, 216.  Dijkstra, M., Haiman, Z., Spaans,
M. 2006, ApJ 649, 14.
