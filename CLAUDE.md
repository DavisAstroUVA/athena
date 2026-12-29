# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

This is a fork of **Athena++**, a C++ GRMHD (General Relativistic Magnetohydrodynamics) code with AMR (Adaptive Mesh Refinement). This fork adds a **Monte Carlo radiation transport** module (`src/monte_carlo/`) for post-processing or coupled radiation-MHD simulations. The user documentation of the module is the GitHub wiki of this repository, maintained in the clone at `/home/swd8g/wiki/athena.wiki` (one Markdown file per page, pushed with git); it is the reference for keys, outputs, tools and methods, and this file keeps the rules for working on the code and pointers to the pages. `doc/monte_carlo/` holds the project records: plans with status blocks, measurements and decisions. Input keys live in the block of the feature they belong to (`<montecarlo>` for the run itself, `<sampling>`, `<loadbalancing>`, `<randomwalk>`, `<opacitytable>`, the `<output[n]>` block of the output they configure); a key read from a new place leaves its old location in the relocation table of `CheckRelocatedKeys` in `montecarlo.cpp`, which refuses an input file that still sets it there, and that table is dropped once the input files have moved. Any change to the input keys, the outputs, the tools or a method is a change to the wiki: say which pages need updating and propose the text for approval before editing them. All developer additions live on `main`; work happens on short-lived feature branches that are squash-merged through pull requests and then deleted, so start every new branch from a freshly pulled `main`, never from an already merged branch.

## Build system

Athena++ uses a two-step configure-then-make build, not CMake.

**Configure** (generates `Makefile` and `src/defs.hpp` from templates):
```bash
python configure.py --prob=<problem_generator> [options]
```

Key configure flags:
- `--prob=<name>` — selects `src/pgen/<name>.cpp` as the problem generator
- `--coord=<cartesian|cylindrical|spherical_polar|kerr-schild|...>` — coordinate system
- `-mc` — enable Monte Carlo radiation transport
- `-b` — enable magnetic fields
- `-g` — enable general relativity
- `-mpi` — enable MPI
- `-omp` — enable OpenMP
- `-hdf5` — enable HDF5 output
- `-debug` — enable debug flags (`-g -O0`)
- `-gsl` — use GSL for random numbers instead of `<random>`

**Build:**
```bash
make -j<N>
```

**IMPORTANT — after editing any header, run `make clean` before `make`.** The Makefile
tracks no header dependencies. This is a deliberate upstream Athena++ choice and is kept
here for consistency, so it is not a bug to fix; it is a rule to follow. A plain `make`
after a header edit rebuilds only the `.cpp` files that changed, and the result is one of:

- a **link error** naming an undefined symbol or a vtable, if the change altered a class's
  virtual functions — annoying but obvious; or
- a **silently mismatched binary**, if the change altered a type's size or layout. Half the
  objects then use the old layout and half the new, so reads of a member return another
  member's bytes. This presents as impossible behavior — a flag that is true where it is
  set and false where it is read, through the same pointer — and is easy to spend a long
  time misdiagnosing as a logic error.

Anything that changes a layout counts, including a one-word edit like giving an enum a
different underlying type. If a build behaves inexplicably, check `ls -l obj/ src/**/*.hpp`
for objects older than a header before debugging further.

**Run:**
```bash
bin/athena -i inputs/mc/athinput.<problem>
```

Example full workflow for a Monte Carlo disk simulation:
```bash
python configure.py --prob=mc_disksim --coord=spherical_polar -mc -mpi -hdf5
make -j8
mpirun -n <N> bin/athena -i inputs/mc/athinput.mciso
```

## Testing

**Regression tests** (standard Athena++ test suite):
```bash
cd tst/regression
python run_tests.py                        # run all tests
python run_tests.py scripts/tests/hydro    # run a specific test directory
```

**Monte Carlo convergence tests** (custom, in `tst/montecarlo/`):
```bash
cd tst/montecarlo/thomson_polarized_spectrum
python convergence.py <iseed> <nmin> <nstep> <step> [--mcranks N] [--path /path/to/athena]

cd tst/montecarlo/boosts
python convergence.py <iseed> <nmin> <nstep> <step> [--vel 0.1] [--scat] [--path /path/to/athena]

# parallel transport of the polarization tensor; refines on step size, not photon number
cd tst/montecarlo/snake_polarization
python convergence_dd.py <iseed> <nstep> [--beta 0.3] [--polcirc 0.0] [--path /path/to/athena]

# single-photon polarized transport regression, PASS/FAIL
# needs: python configure.py --prob=mc_poltest --coord=gr_user -g -mc && make
cd tst/montecarlo/poltest
python poltest.py [--workdir DIR] [--path /path/to/athena]

# polarized Thomson atmosphere in snake coordinates vs Feautrier; --beta 0 is the control
# needs: python configure.py --prob=mc_snake_atm --coord=gr_user -g -mc && make
cd tst/montecarlo/snake_thomson_spectrum
python convergence_dd.py <iseed> <nmin> <nstep> <step> [--beta 0.3] [--mcranks N]

# single-photon polarization in spherical polar, PASS/FAIL: transport order, the comoving
# round trip at a scatter (radial, polar and azimuthal drift), output referencing, the
# photon list's wavevector basis, and transversality of the tensor against its wavevector
# needs: python configure.py --prob=mc_sphpol --coord=spherical_polar -mc && make
cd tst/montecarlo/spherical_polarization
python sphpol.py [--workdir DIR] [--path /path/to/athena]

# Compton scattering in a uniform sphere vs the Kompaneets Green's function (point source;
# --absorption freefree adds the free-free survival; --accel turns the random walk on)
# needs: python configure.py --prob=mc_sphere_isoth -mc && make
cd tst/montecarlo/sphere_compton
python sphere_compton.py --run --workdir DIR [--tau 15 --x0 1 --theta 2e-3] [--template ../../../inputs/mc/athinput.sphere_compton_grid --nx 8] [--accel --kgreens TABLE.bin] [--beta 0.1 --profile uniform|homologous --compare-to ANALOGDIR]

# stratified disk atmosphere in spherical polar vs Feautrier, either pusher; the end-to-end
# gate.  Bins its own photon lists with a height mask (see the module docstring for why).
# needs: python configure.py --prob=mc_isoth --coord=spherical_polar -mc -mpi && make
cd tst/montecarlo/disk_atmosphere
python disk_atmosphere.py [--general-pusher] [--nphot N] [--nstep 3] [--mcranks N] [--path /path/to/athena]

# table opacities: the module path against a binary built before it existed
# (byte-identical lists), table_storage = cell against global, and the table path against
# free-free on a free-free table (boxes over a grid of T and rho; a Thomson atmosphere)
# needs: python configure.py --prob=mc_readhdf -mc -hdf5 && make (snapshot in ~/mc_test/read_hdf5),
#        or --prob=mc_isoth_opac -mc -hdf5 for the free-free comparisons
cd tst/montecarlo/opacity_table
python port_equivalence.py --reference OLD/bin/athena --path /path/to/athena --workdir DIR
python storage_equivalence.py --path /path/to/athena --workdir DIR --pgen readhdf|readhdf_gr|isoth_opac
python ff_table.py --path /path/to/athena --workdir DIR [--emax-ext 100]
python ff_atmosphere.py --path /path/to/athena --workdir DIR
python ne_table.py --path /path/to/athena --workdir DIR --table TABLE.txt   # with TABLE_nfree.txt beside it
python twoband_box.py --path /path/to/athena --workdir DIR --table TABLE.txt
python rosseland_slab.py --path /path/to/athena --workdir DIR [--table TABLE.txt]
python repack_equivalence.py --path /path/to/athena --workdir DIR --table-dir DIR --table TABLE.txt   # <loadbalancing> test_repack, bitwise on one rank

# discrete diffusion (<ddmc>): the lattice against its own exact first-passage solution on a
# cube that fills the mesh (the code check, PASS/FAIL) and against the analog run; the sphere
# and atmosphere drivers above take --ddmc [--ddmc-tau T --emergence asymptotic|isotropic]
# and are compared against their analog runs (--compare-to for the sphere)
# needs: python configure.py --prob=mc_sphere_isoth -mc -mpi && make
cd tst/montecarlo/sphere_compton
python ddmc_cube.py --path /path/to/athena --workdir DIR [--nx 16 --tau 40 --mb 8 --mcranks 4] [--beta 0.1 --profile uniform|homologous]   # a flow: lattice against analog only
python ddmc_blocks.py --path /path/to/athena --workdir DIR [--mcranks 1 4 16 --checks blocks repack refinement]   # blocks and ranks, repack bitwise, a static refinement block

# the frequency lattice (<ddmc> line = lya) on the Lyman alpha slab and sphere: against Neufeld
# and Dijkstra at a tau0 of 1e5 to 1e7, against the analog kernel at tau0 1e6, and a resolution
# scan along Smith's matching line; the sphere's medium is the cells whose centers lie inside
# the radius, and the input file must set <hydro> dfloor and pfloor below the empty cells' density;
# rsphere is the sphere in spherical polar coordinates (a second build, --path-spherical,
# shell source at the inner edge with a reflecting boundary, escape at the outer one), and
# --geometry-moving rsphere runs the moving check there
# needs: python configure.py --prob=mc_lya_lattice -mc -mpi && make (-hdf5 for force: the
#        lattice's flux and radiation force against analog on the slab shifted so the source
#        is at a cell center, from the mclab and mcsrc outputs)
#        and for rsphere: python configure.py --prob=mc_lya_lattice --coord=spherical_polar -mc -mpi && make
cd tst/montecarlo/lya_lattice
python lya_lattice.py --path /path/to/athena --workdir DIR [--checks slab sphere rsphere analog scan moving coreedge force coreforce] [--path-spherical /path/to/spherical/athena --ntheta 8 --geometry-moving sphere|rsphere] [--atau 1e5 1e6 1e7 --nz 32 --nx 32 --nphot 4000 --mcranks 8 --plot] [--vel-moving 1 3 10 --nx-moving 16 32 --profile-moving homologous|uniform] [--reuse]
python freq_interface_toy.py [--dx 10 5 2.5]     # the entry rule of the frequency interface, 1D diffusion
python freq_drift_toy.py [--u 0 1 10] [--variants]   # the lattice's rules with a drift against the kinetic walk, frequency only
python core_edge_toy.py [--xc 1.5 2 2.5 3 3.3] [--nvisit 2000]   # a core edge inside the Doppler core: visit lengths, the exit law, the hybrid walk against the kinetic one
python chain_toy.py [--xc 1.5 2 2.5] [--nvisit 20000]   # the same with the visit defined on the stationary chain (the table's definition); lya_kernel.py is their kernel

# coupling of the source terms to the fluid (dynamic, coupled): a gray absorbing slab under a
# blackbody face, one cycle; the mcsrc force, heating and absorption count against
# 2 sigma T^4 E_3 and E_2, and the velocity and energy gained against dt times them, at two
# density units (the momentum coupling once carried a stray factor of the code density, which
# this shows as rho_code) and under abs_method = weight (the default source-term update) and
# tau (the track-length estimator of UpdateMoments); then a closed slab (reflecting faces,
# Thomson scattering, tau) whose integrated heating and absorptions must equal the face's
# sigma T^4 and photon flux
# needs: python configure.py --prob=mc_isoth --coord=cartesian -mc -hdf5 && make
cd tst/montecarlo/coupling
python coupling.py --path /path/to/athena --workdir DIR [--nphot 400000] [--tau 0.1 3 3 --rho-code 0.01 10 1 --abs-method weight weight tau] [--no-budget]
```

These tests configure, compile, run Athena++, and compare results against analytic solutions (Feautrier, blackbody).

## Monte Carlo module architecture

The MC module lives entirely in `src/monte_carlo/` and is activated by the `-mc` configure flag which sets `MONTE_CARLO_ENABLED`.

**Key classes:**

| Class | File | Role |
|---|---|---|
| `MonteCarlo` | `montecarlo.cpp/.hpp` | Top-level MC object owned by `Mesh`; holds global config, boundary conditions, user function pointers |
| `MonteCarloBlock` | `montecarloblock.cpp` | Per-`MeshBlock` MC state; owns photons and pusher |
| `Photon` | `photon.cpp/.hpp` | Stores all photon data as parallel `std::vector` arrays (SOA layout); one `Photon` object per block holds all photons for that block |
| `PhotonPusher` | `photonpusher.cpp/.hpp` | Abstract base; `CartesianPusher`, `SphericalPolarPusher`, `GeneralPusher` are derived classes that implement coordinate-specific photon propagation |
| `MCCoord` | `mccoord.cpp/.hpp` | Coordinate utilities for MC (distinct from Athena's hydro `Coordinates`) |
| `MCBoundaryValues` | `mcbvals.cpp/.hpp` | Handles photon communication across MeshBlock boundaries via MPI |
| `MCOutput` | `mcoutput.cpp/.hpp` | Writes photon lists and radiation moment arrays |

**Physics:**
- `emission.cpp` — photon emission (free-free, blackbody, user-defined)
- `scattering.cpp` — scattering (isotropic, Thomson, Compton, resonance, dust)
- `opacity.cpp` — absorption/scattering opacities
- `tetrad.cpp` / `tetrad.hpp` — geometric primitives: Gram-Schmidt tetrad construction, vector algebra in a metric, coordinate/tetrad transforms, Stokes/tensor. Acts on bare four-vectors; knows nothing about photons or blocks
- `photon_frames.cpp` / `photon_frames.hpp` — the layer above: projects a photon into a named frame (`MCFRAME_LAB`, `MCFRAME_COMOVING`, `MCFRAME_COORD`), transforms accumulated moments between frames, and holds the photon transforms between the coordinate and comoving frames (`TransformToComoving`, `TransformToCoordinate`, `FrequencyShiftComoving`), free functions of a block and a photon: the block supplies the fluid frame of the cell, the photon its state, and the pusher that has the metric pair hands it in. See `doc/monte_carlo/frames_and_moments.tex` for the mathematics
- `polarization.cpp` / `polarization.hpp` — Stokes/coherency-tensor conversions and the meridian basis they are referenced to; `GeneralPusher::AdvanceStep` transports the tensor with Heun's method (second order)

Planned work is written up rather than carried in anyone's head: see `doc/monte_carlo/faraday_rotation_plan.md` for Faraday rotation and conversion, and `doc/monte_carlo/polar_axis_notes.md` for the general pusher's known defects at the polar axis (a stub polar boundary and a runaway integrator near theta = 0) with both fixes specified and deferred. `doc/monte_carlo/memory_and_speed_plan.md` is the ordered plan for cutting the memory footprint and per-step cost of GR runs (memory items first, then speed), with the verification criterion for each item. `doc/monte_carlo/transport_speed_assessment.md` (2026-12-06, assessment only) profiles the flat-space cell step (the moment deposit and the per-crossing opacity calls are 60 percent of it, scattering under 1) and the hot Jupiter input file, argues against a step-major or vectorized rewrite of the pushers (1.3 to 2 times for months of work), lists the scalar changes to the existing loop worth 1.5 to 2.5 times with their test gates, and names a stratified or deterministic launch for the absorbed-only ionizing type as the larger lever. `doc/monte_carlo/compton_ddmc_plan.md` is the phased plan (D0 and D1 done 2026-10-28, see Discrete diffusion below) for a discrete diffusion Monte Carlo for Compton scattering (phases D0 to D6, energy by the Kompaneets Green's function over each dwell, gray leakage) and for resonance scattering (phases R0 to R3, the frequency lattice of Smith et al. 2018), the method that fits the XRB's regime of cells a few mean free paths thick where the in-cell random walk cannot reach and the only one that reaches the resonant line. `doc/monte_carlo/load_balancing_plan.md` assesses reusing the mesh's load-balancing machinery for Monte Carlo transport (measured per-block cost, redistribution mid-transport) and lays out the steps with their tests; its status block records what is built.

**Load balancing**: user documentation on the wiki page Load Balancing (`/home/swd8g/wiki/athena.wiki/Load-Balancing.md`). For the code: each block's transport sweep time goes into `MeshBlock::cost_`, the mesh's balancer (`<loadbalancing>`) redistributes blocks, and Monte Carlo hooks in `RedistributeAndRefineMeshBlocks` move photons, moments and RNG state; the module's keys (`initial`, `check_interval`, `check_fraction`, `max_per_transport`, `min_window`, `min_gain`, `partition`, `cost_decay`, `report`) are in `<loadbalancing>` beside the mesh's own, with `test_repack` and `test_costs` as test knobs. Table opacities, escape tables and two-band arrays are rebuilt on arrival, so every generator can be balanced; user block data is not carried.

**Sample weighting** (`<sampling> weights = emission | equal | biased`, `bias_mix`, `bias_energy`, `bias_energy_mix`, `minweight`, `roulette`): wiki page Sampling and Weighting (`/home/swd8g/wiki/athena.wiki/Sampling-and-Weighting.md`); the derivations and the X-ray binary measurements are in `doc/monte_carlo/biased_sampling_guide.tex`. What an agent must not forget: all three schemes are unbiased; the escape-table importance rates photons by birth energy, so `bias_energy_mix = 1` lost the soft-born photons that Compton-upscatter into the hard band (8 to 24 percent low on the hires XRB, the emission run being right); effective counts and per-bin errors are biased low by heavy tails, so use `nout > 1` and the scatter between outputs as the error.

**Weight window** (`<sampling> window_top`, `window_bottom`, `window_max_split`, `window_energy`, `window_interp`; needs `weights = biased`): same wiki page. Copies share their history, so photon-level errors of a window run are meaningless (`family_stats.py`, `make_spectrum.py --family-cols`); on the hires XRB the window cost 15.7 times the emission run and beat it per CPU only at 0.1 to 0.3 keV, so `weights = emission` remains the production choice there.

**Random walk acceleration** (`<randomwalk> enable`, `tau`, `face_tau`, `domain`, `pmax`, `kgreens_file`, `report`; `src/monte_carlo/mrw.cpp`, `mrw.hpp`, `kgreens.cpp`): wiki page Random Walk Acceleration (`/home/swd8g/wiki/athena.wiki/Random-Walk-Acceleration.md`), the full account in `doc/monte_carlo/mrw_guide.tex`, the Green's function in `doc/monte_carlo/kompaneets/`, the plan in `doc/monte_carlo/compton_mrw_plan.md`. For the code: the step is a fixed-time step in the cell box, never crosses a cell, declines outside the Kompaneets table's validity and in two-band runs; `MonteCarloBlock::accel_mask` keeps it out of cells a generator excludes; the general pusher needs `varystep = true` in flat spacetime, stops at cell faces, and charges each step's optical depth at its start, a first-order rule; on the hires XRB in October 2026 the escaping fraction at `stepsize` 0.1 was about 2.5 percent below the zero-step limit, linear in the step, while the lores XRB on the present code (2026-12-15, `compton_ddmc_plan.md` G4) shows none from 0.025 to 0.4 at 0.2 percent; until the hires measurement is repeated on the present code, use 0.05 on the hires snapshot where a percent matters, and do not build the trapezoid rule (the candidate fix) on the strength of the old measurement. On the hires XRB the step is right but saves nothing (9 percent of scatterings in cells thick enough); a region step over several cells (plan Section 6.7) is where a saving would come from. Tests in `tst/montecarlo/sphere_compton/`. The random walk has no step for resonance scattering (the general pusher's single-sphere stub `MRWResonanceAcceleration` was removed in R2 of the DDMC plan, 2026-10-30, and `enable` with `scattering = resonance` is refused at start-up); the frequency lattice of `<ddmc> line = lya` is what accelerates a line.

**Discrete diffusion** (`<ddmc> enable`, `tau`, `emergence`, `report`, `kgreens_file`, the last also read from `<randomwalk>`; `src/monte_carlo/ddmc.cpp`): the design note is `doc/monte_carlo/ddmc_guide.tex`, the phased plan `doc/monte_carlo/compton_ddmc_plan.md` (D1 built 2026-10-28: gray leakage, flat space, the Cartesian and spherical-polar pushers; D2 built 2026-10-29: Compton energy over a dwell by the Kompaneets table and the free-free survival with it; D3 built 2026-10-29: the level-jump counts and the report-only mask; D4 built 2026-10-30: a moving medium in flat space; R1 built 2026-10-30: the frequency lattice for Lyman alpha, `<ddmc> line = lya`, `line_temp`, `xmax`, `dx`, `core_width`, in `src/monte_carlo/ddmc_line.cpp`; R2 built 2026-10-30: the moving line, the random walk's resonance stub removed; Kerr-Schild and the general pusher are D5, the hot Jupiter R3). For the code: a cell whose Thomson depth across its smallest width is at least `tau` (default 3, refused below 2 because the conversion probability exceeds 1 there) is a diffusion cell, `MonteCarloBlock::ddmc_cell` over the ghosts too (a ghost across a same-level block face only, so every other face is a boundary face of the lattice; `ddmc_jump` flags the faces to another level and the report counts the cells and emergences at them, and `<ddmc> report = true` without `enable` builds the mask and prints the counts, which is how a general-pusher run measures the lattice's reach); `BuildDDMCRates` fills the mask and the six face rates from the fluid once per block, after the problem generator's hook (at startup and on a block's arrival) and after `SetupBlockFromFluid` in each cycle of a dynamic run, so that it sees the velocities, which can exclude cells through `accel_mask` as for the random walk (`mc_sphere_isoth` fills it over the ghosts so neighboring blocks agree); a walker is a `Photon` with the integer column `ddmcp` (registered only when enabled: 1 resident in its cell, 2 + f just arrived through a block face by a hop and owed the entering deposit of face f, 8 + f arrived carried by the fluid and owed nothing), with no direction and the comoving energy in the frame of the fluid where it is; in a moving medium (`boosts`) the walker drifts with its cell's fluid during a dwell at the velocity interpolated linearly across the cell, crosses a face the drift reaches (`DDMCAdvect`, no deposit, since the dwell's boosted isotropic field carries the advective flux; through a non-lattice face an emergence isotropic outward in the comoving frame), loses exp(-c t div(beta)/3) over a dwell (`DDMC_RATE_DIV`, the work on an expanding fluid), keeps its energy and its offset from the center at a hop (a translation by one cell), and the face conversion test (`DDMCFaceTest`) is made in the diffusion cell's frame; the pushers run `DDMCBeforeFlight` before each flight (a fresh flight after a scattering in a diffusion cell converts, an emitted photon flies once first, a walker hops) and `DDMCFaceTest` before a cell crossing (convert with P = 4(1 + 3mu/2)/(3 chi Delta + 6 lambda) or return inward); `TransferPhotonsOnBlock` skips walkers; the moments are the time-spent energy density with the diffusion closure and the face-hop flux and force (`DDMCHopDeposit`, the sourceterms error through the same pending machinery as the photon's; a birth conversion deposits its move to the cell's center in the flux and not in the force, which keeps the flux conservative, and the force measured on the Lyman alpha slab against analog is right to the analog run's 7 percent with correct errors, while a source placed on a cell face is moved half a cell by the lattice; `lya_lattice.py --checks coreforce`, 2026-12-06, gates the lattice's force by momentum conservation against the analog energy density, (E_a - E_b)/3 between two cell centers, which the analog measures 25 times better than its force, in the hot Jupiter's regime (a slab 32 cells across at line-center depth 1.2e4, cell depth 375, core 3.3 and dx 1 as in production, so every cell's node is a partial core ending near 2.2 and no wing bin is a node; 1e6 lattice against 2e5 analog photons in 4 seeded runs each, `--plot` draws the profiles): the flux agrees to 0.2 percent, the integrated force to 1 percent on both halves, the lattice's energy density is 7 percent high (analog error 0.1 percent; 8.5 percent high on a whole-core slab at core 2.5, 10 percent low with a partial core at 2.6 on it: the core exit law's residence error, not gated), and the direct force-against-force comparison is reported, not gated, since the analog force's own noise failed it at 3 sigma on one half (its force was 2.6 sigma below its own closure there); the excess tracks the spatial extent of one core visit over the cell width (3.8 percent at 48 cells, 2.7 percent at `tau` 6, which costs 5 to 7 percent in the force and 1.7 times the lattice time), the rates being right to 1 percent on the kinetic chain, and is left as it is; a wing bin that is a node inside the Doppler-dominated part of the profile (2.5 to 3.1 at dx 0.59 on the whole-core slab) halves the energy density, because `DDMCLineCell` judges a wing bin by its bin-mean extinction, which is right only in the damping wing where the production bins lie); the rate table holds the pure Thomson rates and a walker with an absorption opacity, or a Klein-Nishina scattering opacity under Compton, forms its own per dwell from the total extinction at its energy (`DDMCRates`), which the deep disk atmosphere and the hot Compton sphere need; under Compton a dwell draws the energy at y = theta times the scatterings it stands for (`DDMCWalk`), a cell with theta above 0.03 is a transport cell, and the only energy guards are the table's x range and the free-free sink (`DDMCComptonOK`). Under the line (`ddmc_line`) a node is a (cell, bin) of one comoving-frequency grid in Doppler units of `line_temp` (a core bin of half-width `core_width`, wing bins of `dx` to `xmax`, a virtual bin beyond each end), a cell's nodes are the band about the core whose bin-averaged Voigt extinction (`DDMCLineCell`, Smith et al. 2018 eq 13-14 with the Dawson integral from `ZetaVoigt` to |x| = 6 and its asymptotic series beyond) times the smallest width reaches `tau`, stored as the band's edge (`ddmc_line_edge`); the core bin is judged by the extinction at its edge instead of its mean (its extinction falls by e^-x_c^2 across the bin, and a photon near the edge streams through a cell that is thick only on the average: on the hot Jupiter's base the mean admitted the core and the lattice held photons at |x| 2 to 3 that the analog run lets out at 25 to 40 km/s, 3.7 scales in the spectrum), and a cell thin at the bin's edge but thick at line center holds the part of the core at which it is thick, its own core edge `ddmc_line_xc` (R4, 2026-11-22: the largest |x| with k(x) W >= `tau` by bisection, at least `<ddmc> core_min` of the cell's own Doppler widths, default 2, else no node; the production hot Jupiter earns the whole core nowhere and a partial core in a quarter of its cells, and one photon in a thousand that scattered 330 000 times and set the cycle's wall time becomes a few dozen dwells); `DDMCIsNode(cell, energy)` is the one membership test the gray code asks (`DDMCLineNode` tests the energy against the cell's edge in the core bin, `DDMCLineNodeBin` only whether the bin holds nodes); a wing walker's `scp` is its bin's extinction and a core walker's the mean over its node, the rates are formed per dwell (the D1 table unused): a wing walker's spatial rates from its bin's extinction, a core walker's as the average over its node of the per-frequency rate (`DDMCLineCoreRates`, Simpson in x = x_c cos(theta); the R3 code diffused the core walker with the bin mean, e^(x_c^2)/(2 x_c^2) too large at the frequencies that carry the flux, which the slab and sphere tests cannot see), the frequency of a core walker's spatial crossing drawn in proportion to that face's per-frequency rate and then tested against the neighbor's node (`DDMCLineCoreDraw`; uniform over the node for an advective crossing), the force deposits and the face conversion of a transport photon with the extinction at the photon's own frequency (`DDMCLineKPhoton`, `DDMCDepositExtinction`); two frequency faces join the six spatial ones (`DDMCLineRates`, Smith eq 11), a frequency hop draws the energy in the new bin (`DDMCLineHop`), a hop into a non-node wing bin is an emergence at the crossed edge plus a step's overshoot (`DDMCLineEmerge`), and a photon that scatters from a non-node bin into a wing node converts with P = sqrt(2 pi)/(2 dx) or is reflected about the edge (`DDMCLineEntry`, from the scattering loop; the core node converts with 1); in a moving medium the adiabatic shift acts on a walker in a wing bin and not in the core bin (a core scattering redraws the frequency), and a shift across a bin edge is a frequency crossing; the exit out of the core node into a bin that is not a node is the kinetic rate k/(2 N) per side with the emergence at the cell's edge plus an overshoot drawn from the exits of the tabulated visits, N and the exit quantiles from the two-dimensional visit table over the node's local half-width x_c s and the cell's Doppler scale s = sqrt(line_temp/T) (`BuildDDMCLineVisitTable`, 200 visits per point, minutes to build and cached in `<ddmc> visit_file` by its header; `DDMCLineCoreVisit`, `DDMCLineCoreExit`; the R3 rule, a uniform fraction of a Rayleigh step, put the photon three times too far out), while a hop from the core into a node bin keeps Smith's harmonic rate, which at a wide `dx` overstates the core residence (paths and times, not the static spectrum; use `dx` of order 1 beside the core where the transit time matters). In spherical polar coordinates the leakage rates carry each face's area over the cell's volume times the width (`DDMCFaceFactors`, 1 for a box; without it the inner cells leaked inward as readily as outward and the sphere's spectrum was 15 percent too wide at 1e6), the dwell's divergence carries the geometric terms and the drift the scale factors r and r sin(theta); a theta face on the polar axis (`DDMCPoleFace`) has no area and so no rate, hop, emergence, interface or drift crossing, the pusher carrying a transport photon across the axis (emerging a photon a hair from the axis put it exactly on theta = pi, the NaNs and budget-exhausted photons of the first spherical runs); a face of a direction the mesh does not resolve is no interface; `mc_hotjupiter` refuses `core_skip` with the lattice. The per-photon scattering count `nscp` saturates at INT_MAX (a dwell adds the scatterings it stands for, and the two analog increments saturate too), and `DDMCBeforeFlight`'s `nscp > 0` is what lets an emitted photon fly once before converting: an increment past the limit made the count negative and left the photon analog for life (the spherical sphere at 1e6, 9.5e6 scatterings per photon and a spectrum 15 percent too wide). What the tests taught: the frequency interface without that probability (R0's decision) was 5 to 7 percent low in the median wherever the node band ends on the spectrum's peak, and the probability with the emergence uniform in the thin bin overshot the other way; `freq_interface_toy.py` (a one-dimensional diffusion against its exact absorption time) is what separated the two and must be rerun before any change to the entry or emergence rule; the node band narrows as cells shrink (x_edge ~ tau_cell^1/2) so the lattice pays only where the band covers the peak, a condition on `tau` and the cell size; the moving line (`lya_lattice.py --checks moving`, the expanding sphere against analog) is right to the sampling scale at 3 and 10 Doppler widths and 2 to 2.6 scales at 1, where the lattice is 0.01 to 0.02 redder in the red fraction, with the adiabatic shift in the core bin doubling that (removed), the offset-keeping frequency hop making it worse (the uniform redraw stays), and a uniform flow agreeing (the frame bookkeeping is right); `freq_drift_toy.py` (the lattice's rules against the kinetic walk in frequency alone, whose wing step must carry the kernel's -1/x shift to be the diffusion the rates discretize) reproduces that departure and is the instrument for any change to the drift or interface rules; a transport cell at line-center depth 1e7 costs 1e6 analog scatterings per photon that enters it (the escape surface's cut cells, now empty), the default `dfloor` of 3.5e-18 cgs turns empty cells into diffusion cells, and `SampleVelocityParallel` is where a resonance run's time goes: the Zheng & Miralda-Escude rejection scheme with the Laursen u0 (`<montecarlo> upar_sampler = zheng`, the scheme of runs before 2026-11-22) costs 1.5/|x| draws in the wing and e^(x^2) draws, tens of thousands, between the core-wing transition and u0 = 4.5, so the default is now `seon`, the ratio-of-uniforms scheme of Seon & Kim (2020) built in `SampleVelocityParallelSeon` with an exact envelope (the Zheng scheme below x = 1 + sqrt 2), one to four draws at every x, exact to the sampling scale at every x and a tested, 14 percent off the analog slab at 10 K; the two samplers give different random sequences, so a run is bitwise reproducible only under its own; the moving sphere (`sphere_compton.py --beta [--profile homologous]`, lattice against analog) rejected the design note's hop transform (a W(mu) direction drawn at a hop, exact in distribution for a photon but a double count of the adiabatic loss by 1.42/tau_cell for a diffusing walker, and no substitute for advection, without which the residence time is the static one whatever the flow), and the interface-free cube with a flow (`ddmc_cube.py --beta`) is what separates the lattice's interior from its interface (a hop that recentred a drifting walker was 8 to 18 percent slow there); after D4 the paths agree with analog to 1 percent at beta up to 0.3 and the energies to 2 to 3 percent at beta 0.1 (11 percent cold in a beta 0.3 expansion), the rest being first order in beta at the interface; the D0 draft had half that conversion probability, and only a cube with no interface against its exact lattice solution (`ddmc_cube.py`) separated that from discretization, so keep that test; an energy bound at which walkers are released and photons are not converted (the random walk's x theta <= 0.05) is a boundary between 20-scattering dwells and single scatterings and depletes the walkers' side (6 percent low at theta 0.01), so never put one inside the thermal peak; a multi-block test that loses photons on arrival is first suspected of the generator's per-block setup (`mc_sphere_isoth` kept the origin cell in globals that the last block overwrote), not of the exchange; the lattice holds to half a percent in the mean escape path down to a cell depth of 2 at 16 cells across and 2 to 3 percent at 8, a dwell costs what a scattering costs, and the off-diagonal pressure is zero on the lattice by construction.

**Table opacities** (`<montecarlo> emission = table`, `absorption = table`; the table's own keys in `<opacitytable>`; `src/monte_carlo/opacity_table.cpp`, `.hpp`): wiki page Table Opacities (`/home/swd8g/wiki/athena.wiki/Table-Opacities.md`); design, tests and measurements in `doc/monte_carlo/opacity_table_plan.md`. For the code: `OpacityTable` is read once per rank into `MonteCarlo::optab`, and `MonteCarloBlock::BuildOpacityTables` (from `SetupBlockFromFluid`, after the number densities) locates every active cell, so dynamic runs, restarts and redistributions rebuild the per-cell tables; `TableAbsorptionOpacity`, `GetEmissionTable` and `PhotonEmitTable` are the entry points, called as the free-free ones are; `mc_readhdf`, `mc_readhdf_gr` and `mc_isoth_opac` refuse `user` opacities; `table_groups = edge` is the pre-module reading kept for reproducing old runs (`port_equivalence.py` holds it byte-identical to a pre-module binary for `mc_readhdf`, statistically for `mc_readhdf_gr`, whose excluded cells now carry zero species); `table_storage = cell | global` give byte-identical lists (`storage_equivalence.py`); a photon carries a band rank `ubp` and last group `grpp`; with two bands use `abs_method = prob`. The readers take the module's number densities: `DefaultNumberDensity` is public, and `mc_readhdf_gr`'s `ExcludeCells` calls it and zeroes the species below `dcut`, above `tcut` and inside the horizon, setting `tab_mask` above `tcut`. Findings that change practice: the edge reading shifts every strong group half a group down (17 times the mean reading's 1 to 10 eV emission on the TDE; `snapshot_emission.py` shows it without transport); `abs_method = prob` was 27 times cheaper at the same bands on the TDE; the regridded table's extrapolation below the TOPS density edge makes the TDE outflow absorbing where the old table's gray rows under `table_gray = freefree` left it transparent, consistent with the hydro's own opacities; the two-band split moves 30 to 100 eV up by a factor 2 to 3 against the Planck mean at the same total and decorrelation at every crossing takes a quarter back; the inner-boundary photons of the TDE are half its escaping luminosity and everything above 0.3 keV (screen or `absorb`); the within-cell expansion opacity under shear is deferred indefinitely.

**Path stretching** (`<sampling> stretch`, `stretch_taucell`, `stretch_bound`): same wiki page as the weighting. For the code: `Photon::strp` holds the flight's log weight factor and `Photon::taup` the optical depth left in the flight, carried across blocks so that a flight whose interaction point lies on a neighboring block interacts there (this also holds for analog transport).

**Transport cadence** (dynamic runs, `cadence`, `cadence_frac`, and per emission type `cadence_type[etype]`, set by the generator, as `mc_hotjupiter` does from `<problem> ion_cadence` and `lya_cadence`): wiki page Dynamic Runs (`/home/swd8g/wiki/athena.wiki/Dynamic-Runs.md`); the design record is `doc/monte_carlo/per_type_cadence_plan.md`. For the code: `TransportDue` marks the types due; each type's emission carries `tint_type`, the time since its own last transport, so the outputs normalize by `MonteCarlo::ttransport` unchanged; the per-type moment frames are normalized by `TintOfType(m)`; the arrays summed over types (source terms, scattering and user moments) are converted to held rates per type at the end of its transport (`StoreTypeRates`) and the consumers sum them, so between transports the coupled source terms are applied at the last rates; `UserWorkAfterTransfer` runs only on transport cycles, so per-cycle physics driven by the transport holds a rate there (`mc_hotjupiter` keeps the photoionization rate in `ruser_meshblock_data[1]`, which load balancing does not carry). A type that runs every N cycles is credited to the output interval in which it runs, so output intervals should span the longest cadence.

**Restarts** (dynamic runs): same wiki page. For the code: `MCRandom::PackForRestart` writes a fixed 8 KB record per block after the user block data; the Monte Carlo outputs keep `file_number` in the input and are written before the standard outputs; one rank restarts bitwise, several ranks statistically; restart files from before the generator record cannot be read; static runs are not restarted.

**Photon data layout:** Each photon is stored as a struct-of-arrays via `static int` index members (`ix1p`, `ik1p`, etc.) on the `Photon` class. Position is `(x0p,x1p,x2p,x3p)` (covariant coordinates), wavevector is `(k0p,k1p,k2p,k3p)`, and under the general pusher the coherency tensor is stored Hermitian-packed as sixteen real columns (`polten`, accessed only through `Photon::LoadTensor`/`StoreTensor`/`Tensor`). Status flags use `PhotonStatus` enum (`EVOLVING`, `ESCAPED`, `ABSORBED`, `DESTROYED`, `BUFFERED`).

**Monte Carlo radiation moments** are stored in `NMOM=15` arrays indexed by `MCIER`, `MCIFRx`, `MCIPRxy` enums (energy density, flux, pressure tensor). The flux radiation force `sourceterms(MCRF1..3)` carries a statistical error, `sourceterms_error`, built like the scattering moments' `Jnu*_err`: each photon's contribution to a cell is held back until it leaves the cell and squared once, so correlated steps of one flight count as one sample; the `mcsrc` output writes it as the `RadforceF_err` vector, and `average_moments.py` combines it like any `_err` variable. On hot Jupiter the pull between two seeds has an rms near 1.

## Problem generators

Problem generators live in `src/pgen/`. Monte Carlo problem generators have the naming convention `mc_*.cpp` and guard themselves with `#if !MONTE_CARLO_ENABLED`. The ones most often built:
- `mc_readhdf_gr.cpp` — X-ray binary in Cartesian Kerr-Schild (`gr_user`), initialized from an athdf snapshot; the production GR problem
- `mc_readhdf.cpp` — non-relativistic counterpart, reads an athdf snapshot
- `mc_disksim.cpp` — disk simulation reading from VTK hydro snapshots
- `mc_isoth.cpp`, `mc_isoth_gr.cpp` — isothermal atmosphere, flat and Kerr-Schild (convergence and disk atmosphere tests)
- `mc_isoth_opac.cpp` — the same atmosphere or box with `emission = table`, `absorption = table` (the table-opacity test bed)
- `mc_sphere_isoth.cpp` — uniform isothermal sphere over any Cartesian grid, point source or free-free emission, escape surface at `radius` (the Compton sphere test)
- `mc_lya_lattice.cpp` — uniform neutral-hydrogen sphere or slab with Lyman alpha scattering over a Cartesian grid, point source at the center, escape surface at `radius` (pushed past the mesh for the slab); the medium is the cells whose centers lie inside the radius, the rest empty; built with `--coord=spherical_polar` the medium fills the mesh, the source is a shell at the inner edge behind a reflecting boundary and the escape is the outer boundary (the frequency lattice test)
- `mc_snake.cpp`, `mc_snake_atm.cpp` — uniform box and stratified atmosphere in snake coordinates (flat spacetime, sheared)
- `mc_poltest.cpp`, `mc_sphpol.cpp` — single-photon polarized transport tests, `gr_user` and spherical polar
- `mc_disk.cpp` — in progress, untracked

## Visualization / post-processing

Python tools are in `vis/python/montecarlo/`. Add this directory to `PYTHONPATH` to use them.

- `athena_mc/` — the core library, a package whose `__init__` re-exports every public name of its submodules, so `import athena_mc as athenamc` works as it did when this was one file: `lists` (`read_list_generator()` streams photon list files in chunks, `Photons` wraps a single chunk, the geometry tags), `binning` (bins and photon directions), `spectra` (`make_spectrum()`, the spectrum files, combining, family errors), `images` and `plotting`. `plotting` is the only submodule that imports matplotlib and is loaded on first use through a module `__getattr__`, so the binning tools and the forked `--nproc` workers start without it. When a function moves or is added, keep the dependency order lists → binning → spectra → images → plotting (nothing imports upward) and its name in the submodule's `__all__`
- `make_spectrum.py` — CLI wrapper around `athena_mc.make_spectrum()`. Takes any number of list files, sums the ranks of each output into one spectrum (`<base>.<output>.spec`) and with `--combine` averages the outputs weighted by integration time into `<base>.spec`. Same `parse_args()`/`main(args)` layout as `plot_spectrum.py`; replaced the separate `make_spectrum_multi.py`. `--family-cols T E` names the user columns of the emission temperature and emitted energy (0 and 1 for `mc_readhdf*`) and makes the errors family-level: the per-bin weight of each birth photon's copies is summed across chunks and ranks before squaring (`athena_mc.family_key`, `finalize_family_errors`, applied through `mc_cli.bin_outputs`'s `finish` hook), which is the correct estimator for a weight-window run and identical to the plain one when there are no copies. `--nbatch N` also stores the per-plane sums of N random batches of photons (`athena_mc.batch_key`, a hash of each photon's own numbers, or of its family key with `--family-cols`; never by rank, since a rank's list is one region of the mesh) in `spectrum['batches']`, and the plotting functions then take every error from `athena_mc.jackknife` over them (`plotting._derive`), which is right for the nonlinear quantities, the polarization fraction and angle above all, where the per-bin formulas assume independent I, Q and U and overstate the fraction's error by 1.5 to 2; the formulas remain for spectra without batches. The design record is `doc/monte_carlo/jackknife_errors_plan.md`
- `make_image.py` — the same for images, via `athena_mc.make_image()`: pixels are the impact parameter of each photon for a distant observer along its direction (no camera radius), binned in cos(inclination) and keV; surface brightness per steradian of direction, without the spectrum's 1/mu. Writes `<base>.<output>.img` or `<base>.img`
- `mc_cli.py` — what `make_spectrum.py` and `make_image.py` share: grouping list files by run and output, naming the outputs, the input checks, loading a `--screen` function, and `--nproc` (a forked process pool over the files of an output; the scripts' `bin_chunk` closures cannot be pickled, so the pool inherits them through the module global `_task`). `band_luminosity.py` has the same option over its own file loop
- `plot_spectrum.py`, `plot_image.py` — plot spectra and images. Both expose `parse_args(argv)`, `make_figure(args)` returning the figure, and `main(args)` which saves it
- `plot_polarization.py` — three-panel plot of a polarized spectrum: intensity over either polarization fraction and angle (`--panels fracangle`) or Q/I and U/I (`--panels qu`), linear by default. `--ffile`/`--fnorm`/`--fcompute` overlay the Feautrier Thomson-atmosphere solution, replacing `plot_feautrier.py` (copies remain in `tst/montecarlo/thomson_polarized_spectrum/` and `problem_specific/`)
- `analyze_spectra.ipynb`, `analyze_images.ipynb` — notebooks that make and plot in one place. Parameter dictionaries mirror the scripts' options; `mc_cli.argv_from()` turns them into a command line for the scripts' own `parse_args()`, so the notebooks add no second interface. `MAKE`/`PLOT`/`SAVE` flags let the plotting cells be re-run on spectra or images already on disk; a screen function can be defined in the notebook and passed to `main(args, screen_function=...)`
- `joinlists.py` — joins the per-rank list files of a run into one list per run or, with `--multiout`, per output; streams the data in chunks, sums `length` and `ntot`, counts each output's `dt` once, and corrects the header if an input was truncated. `make_spectrum.py` does not need joined lists
- `combine_spectra.py` — wrapper around `athena_mc.add_spectra()` for spectrum files that already exist: `-m statistical` sums shares of one interval (ranks), `-m time` averages complete spectra weighted by integration time (outputs, independent runs); prints each input's luminosity as the check on which was meant
- `make_spectrum_single.py` — single-file variant (untracked, in progress)
- `scattering_histogram.py` — distribution of the per-photon scattering count, read from whichever user variable a problem generator copied `nscp` into (`--nscat-col`, default 0; `mc_readhdf*` use 2). Reports how concentrated the scatterings are in the worst photons, which is the number that matters in a resonant-line run where the mean is set by a handful of photons
- `kompaneets_greens.py` — the Kompaneets Green's function solver and quantile tables (`python kompaneets_greens.py [--absorption --nproc 8] --out TABLE.npz`), with `problem_specific/sphere_compton/sphere_theory.py` (escape-path distributions, free-free parameter, the convolution spectrum) and `kgreens_export.py` (npz to the binary the code reads); the method is written up in `doc/monte_carlo/kompaneets/`
- `band_luminosity.py` — band luminosities of a run's escapers output by output, and the ratio of two runs with the error from both runs' output scatter; `--screen NAME` applies a function of a `screen.py` as `make_spectrum.py` does (on the TDE mesh, whose inner radial boundary is an escape boundary, a screen on the exit radius separates the light that reaches the observer from the light that falls in); its total column includes every photon, which is what catches a few samples with absurd energies that the bands never see
- `average_moments.py` — combines the moment athdf files a `nout > 1` run writes into one lower-noise estimate. Values are averaged, `*_err` variables combine in quadrature and are divided by M. It inherits the athdf format by copying the first input and overwriting the data, so there is no writer to keep in step with the output code. `--empirical` writes a second file whose error slots hold the scatter between intervals instead, which assumes nothing about correlations within a photon's path and is the only error estimate available for `mclab`, `mccom`, `mccoord` and `mcsrc`

Photon list files use a custom binary format read by `athena_mc.read_list_generator()`.

## Code style

- Follows the [Athena++ Style Guide](https://github.com/PrincetonUniversity/athena/wiki/Style-Guide)
- `CPPLINT.cfg` enforces Google C++ style via `cpplint`
- Headers use `#ifndef FILENAME_HPP` guards
- Doxygen-style `//!` comments on classes and key functions
- American English everywhere the fork writes text: comments, identifiers, strings and messages, Python docstrings, input-file comments, the records in `doc/monte_carlo/`, this file and the wiki (center, neighbor, gray, normalize, behavior, modeling, labeled, traveled, catalog, judgment, artifact). Break from it only for a good reason, and only where that reason applies: an upstream Athena++ file keeps its own text so it merges cleanly; a quoted title, citation or proper name keeps its spelling; an input key, output variable or file format already in use keeps its name unless it is moved through the relocation table like any other key. A British spelling in a new line is a defect to fix before the work is done
- Comments and wiki pages say "input file" for an athinput file, never "deck", which is not Athena++ usage (the records in `doc/monte_carlo/` may keep it); and "cell", never "zone"
- A code comment describes what the code does now. It does not describe what an earlier version did, what was wrong before, or justify the present form by how the old one performed; that history belongs in the records in `doc/monte_carlo/` and the commit messages. A comment may say what the code must do and why (a physical or numerical reason), never that it once did otherwise
- The wiki follows the same rule: a page says what a key, output, tool or method does and how to choose its settings, not what an earlier implementation did, what went wrong in it, or why a feature was added. A measurement that guides a choice stays, stated in the present tense as a property of the setting ("at 2 the escape paths are 3 to 4 percent short"); a key kept only to reproduce old runs says what it does and that it is for reproduction. The Tests page may say what a test detects, but not the bug that led to it. Where a historical note seems worth keeping, raise it with the user instead of keeping it silently
- User-customizable physics hooks are set via function pointers on `MonteCarlo` (e.g. `GetEmission`, `UserScattering`, `UserAbsorptionOpacity`). The fluid-derived arrays follow one pattern: `MonteCarloBlock::GetDensity`, `GetTemperature` and `GetNumberDensity` call the user function enrolled for that quantity (`EnrollUserGetDensity` and so on), else the public `DefaultDensity`, `DefaultTemperature` or `DefaultNumberDensity`, which a user function can call and then modify (as `mc_readhdf_gr`'s `ExcludeCells` does); `GetVelocity`, `GetScalars` and `GetBField` have no user function
