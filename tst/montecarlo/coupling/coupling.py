"""Coupling of the Monte Carlo source terms to the fluid, PASS/FAIL.

A uniform grey absorbing slab in Cartesian coordinates, a blackbody surface at the lower
x3 face (Lambertian, flux sigma T^4), `dynamic = true`, `coupled = true`, one cycle.  The
radiation field is known in closed form: at optical depth tau from the face the flux is
2 sigma T^4 E_3(tau) and the absorbed power per volume chi 2 sigma T^4 E_2(tau), so the
force density chi F / c and the heating rate have exact cell averages.  Three things are
checked, on slabs that differ in optical depth, in the density unit and in the
absorption method (`weight` deposits at the interaction through the module's default
source-term update, `tau` along the step through its track-length estimator):

  estimator  the `mcsrc` outputs RadforceF3, Cooling and AbsWeight against the closed
             form, each layer of cells within --pull sigma (the force carries
             RadforceF_err3; the heating and the absorption count have no error estimate,
             each photon depositing at one sampled point under `abs_method = weight`, and
             are held to --tol-heat) and the slab mean within --tol-mean;
  momentum   the velocity after the cycle against dt RadforceF3 / rho, with rho the
             physical density, to --tol-couple (roundoff);
  energy     the change of the total energy density against dt Cooling, to --tol-couple.

A fourth slab closes the budget: both x3 faces reflecting for the photons, Thomson
scattering on, `abs_method = tau`, so every photon is absorbed somewhere and the heating
integrated over the slab must equal the face's sigma T^4 per unit area, and the
absorptions the face's photon flux 4 pi zeta(3) (kT/h)^3 / c^2, to --tol-mean; the
couplings are checked as above.  This is the slab that sees a wrong weight at a scattering
or a reflection under the track-length estimator, which the one-way slabs cannot.

The density unit rho_cgs is the point: the momentum coupling once multiplied the force by
the code-unit density, which this test sees as a ratio of rho_code (0.01 and 10 here)
instead of 1.  `vel_cgs` and `l_cgs` are 1 so that the hydro of `mc_isoth`, written in
cgs, needs no further conversion.

needs: python configure.py --prob=mc_isoth --coord=cartesian -mc -hdf5 [-mpi] && make
       (the hdf5 outputs; `<problem> kappa_abs` is the grey opacity the generator enrolls)

usage: python coupling.py --path /path/to/athena --workdir DIR [--nphot 400000]
       [--tau 0.1 3 3 --rho-code 0.01 10 1 --abs-method weight weight tau] [--no-budget]
"""
import argparse
import glob
import os
import subprocess
import sys

import numpy as np
from scipy.special import expn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                '..', '..', '..', 'vis', 'python'))
import athena_read  # noqa: E402

SIGMA_SB = 5.670374419e-5
KB = 1.380649e-16
H_PLANCK = 6.62607015e-27
C_CGS = 2.99792458e10
KAPPA = 0.4           # cm^2/g, the grey absorption opacity
TEMP = 1.0e4          # K
RHO_PHYS = 1.0e-12    # g/cm^3
HEIGHT = 1.0e11       # cm, x3 extent; the optical depth sets kappa_abs through the density
NX3 = 32

DECK = """<comment>
problem   = coupling of the Monte Carlo source terms to the fluid (tst/montecarlo/coupling)
configure = --prob=mc_isoth --coord=cartesian -mc -hdf5

<job>
problem_id = coupling

<output1>
file_type = hdf5
variable  = prim
dt        = 1.0

<output2>
file_type = hdf5
variable  = mcsrc
dt        = 1.0

<time>
cfl_number = 0.3
nlim       = 1
tlim       = 1.0e10
integrator = vl2
xorder     = 2
ncycle_out = 1

<mesh>
nx1        = 8
x1min      = -1.0e10
x1max      = 1.0e10
ix1_bc     = periodic
ox1_bc     = periodic
ix1_mc_bc  = periodic
ox1_mc_bc  = periodic

nx2        = 8
x2min      = -1.0e10
x2max      = 1.0e10
ix2_bc     = periodic
ox2_bc     = periodic
ix2_mc_bc  = periodic
ox2_mc_bc  = periodic

nx3        = {nx3}
x3min      = 0.0
x3max      = {height}
ix3_bc     = reflecting
ox3_bc     = outflow
ix3_mc_bc  = {ix3_mc}
ox3_mc_bc  = {ox3_mc}

<meshblock>
nx1 = 8
nx2 = 8
nx3 = {nx3}

<hydro>
gamma = 1.666666666666667

<montecarlo>
nphot         = {nphot}
iseed         = {iseed}
scattering    = {scattering}
emission      = blackbody
emission_face = inner_x3
absorption    = user
abs_method    = {abs_method}
polarized     = none
dynamic       = true
coupled       = true

<problem>
constdens = true
dens      = {dens}
temp      = {temp}
kappa_abs = {kappa}
l_cgs     = 1.0
vel_cgs   = 1.0
rho_cgs   = {rho_cgs}
tnorm     = true
emin      = 1.0e-2
emax      = 3.0e1
"""


def run_athena(args, wd, **keys):
    """writes the deck in wd from the keys, runs it, returns the first and last prim
    outputs and the last mcsrc output"""
    os.makedirs(wd, exist_ok=True)
    deck = os.path.join(wd, 'athinput.coupling')
    with open(deck, 'w') as f:
        f.write(DECK.format(nx3=NX3, height=HEIGHT, nphot=args.nphot, iseed=args.iseed,
                            temp=TEMP, **keys))
    for old in glob.glob(os.path.join(wd, 'coupling.*')):
        os.remove(old)
    exe = os.path.join(args.path, 'bin', 'athena')
    cmd = [exe, '-i', deck, '-d', wd]
    print('running:', ' '.join(cmd))
    with open(os.path.join(wd, 'athena.log'), 'w') as log:
        ret = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
    if ret != 0:
        sys.exit(f'athena exited with {ret}; see {wd}/athena.log')
    prims = sorted(glob.glob(os.path.join(wd, 'coupling.out1.*.athdf')))
    srcs = sorted(glob.glob(os.path.join(wd, 'coupling.out2.*.athdf')))
    return athena_read.athdf(prims[0]), athena_read.athdf(prims[-1]), athena_read.athdf(srcs[-1])


def coupling_ratios(p0, p1, s1, rho_cgs):
    """the velocity and energy gained over the cycle against dt times the held rates,
    cell by cell: exact arithmetic, so the ratios are 1 to roundoff"""
    dt = p1['Time'] - p0['Time']
    gamma = 5. / 3.
    rho = p1['rho'] * rho_cgs
    f3 = s1['RadforceF3']
    heat = s1['Cooling']
    v3 = p1['vel3']
    etot0 = p0['press'] / (gamma - 1.) + 0.5 * p0['rho'] * (p0['vel1']**2 + p0['vel2']**2 + p0['vel3']**2)
    etot1 = p1['press'] / (gamma - 1.) + 0.5 * p1['rho'] * (p1['vel1']**2 + p1['vel2']**2 + p1['vel3']**2)
    de = (etot1 - etot0) * rho_cgs      # erg/cm^3 (vel_cgs = 1)
    return dt, (v3 / (dt * f3 / rho))[np.abs(f3) > 0], (de / (dt * heat))[np.abs(heat) > 0]


def photon_flux(temp):
    """the Lambertian photon flux of a blackbody face, 4 pi zeta(3) (kT/h)^3 / c^2"""
    return 4. * np.pi * 1.2020569 * (KB * temp / H_PLANCK)**3 / C_CGS**2


def run_case(args, tau, rho_code, abs_method):
    """one slab: returns a dict of the measured and expected quantities"""
    rho_cgs = RHO_PHYS / rho_code
    kappa = tau / (RHO_PHYS * HEIGHT)
    wd = os.path.join(args.workdir, f'tau{tau:g}_rho{rho_code:g}_{abs_method}')
    p0, p1, s1 = run_athena(args, wd, dens=rho_code, kappa=kappa, rho_cgs=rho_cgs,
                            abs_method=abs_method, ix3_mc='absorb', ox3_mc='escape',
                            scattering='none')
    dt, mom_ratio, en_ratio = coupling_ratios(p0, p1, s1, rho_cgs)
    gamma = 5. / 3.
    z = p1['x3v']
    zf = p1['x3f']
    chi = kappa * RHO_PHYS
    # exact cell averages: dE_3/dtau = -E_2, dE_4/dtau = -E_3
    tlo, thi = chi * zf[:-1], chi * zf[1:]
    dtau = thi - tlo
    f_exact = chi * 2. * SIGMA_SB * TEMP**4 * (expn(4, tlo) - expn(4, thi)) / dtau / C_CGS
    h_exact = chi * 2. * SIGMA_SB * TEMP**4 * (expn(3, tlo) - expn(3, thi)) / dtau
    # photons absorbed per volume and time: the face's photon flux attenuated like the energy
    n_exact = chi * 2. * photon_flux(TEMP) * (expn(3, tlo) - expn(3, thi)) / dtau
    # cgs quantities from the outputs, arrays ordered (x3, x2, x1); the slab is uniform
    # in x1 and x2, so average over them
    f3 = s1['RadforceF3']
    f3e = s1['RadforceF_err3']
    out = dict(tau=tau, rho_code=rho_code, abs_method=abs_method, dt=dt, z=z,
               n_meas=s1['AbsWeight'].mean(axis=(1, 2)), n_exact=n_exact,
               f_meas=f3.mean(axis=(1, 2)), f_err=np.sqrt((f3e**2).sum(axis=(1, 2))) / (f3e.shape[1] * f3e.shape[2]),
               f_exact=f_exact, h_meas=s1['Cooling'].mean(axis=(1, 2)), h_exact=h_exact,
               mom_ratio=mom_ratio, en_ratio=en_ratio)
    return out


def run_budget(args, tau=3.0, rho_phys=1.0e-10, rho_code=1.0):
    """the closed slab: reflecting faces, Thomson scattering, abs_method = tau; returns
    the heating and the absorptions integrated over the slab per unit area against the
    face's energy and photon fluxes, and the coupling ratios"""
    rho_cgs = rho_phys / rho_code
    kappa = tau / (rho_phys * HEIGHT)
    wd = os.path.join(args.workdir, f'budget_tau{tau:g}_tau')
    p0, p1, s1 = run_athena(args, wd, dens=rho_code, kappa=kappa, rho_cgs=rho_cgs,
                            abs_method='tau', ix3_mc='reflecting', ox3_mc='reflecting',
                            scattering='thomson')
    dt, mom_ratio, en_ratio = coupling_ratios(p0, p1, s1, rho_cgs)
    dz = np.diff(p1['x3f'])
    heat_col = (s1['Cooling'].mean(axis=(1, 2)) * dz).sum()
    nabs_col = (s1['AbsWeight'].mean(axis=(1, 2)) * dz).sum()
    return dict(tau=tau, dt=dt, heat_ratio=heat_col / (SIGMA_SB * TEMP**4),
                nabs_ratio=nabs_col / photon_flux(TEMP), mom_ratio=mom_ratio, en_ratio=en_ratio)


def judge(args, res):
    ok = True
    tau, rc = res['tau'], res['rho_code']
    print(f"\n== slab tau = {tau:g}, rho_code = {rc:g}, abs_method = {res['abs_method']}, dt = {res['dt']:.4g} s")
    pull = (res['f_meas'] - res['f_exact']) / res['f_err']
    fmean = res['f_meas'].mean() / res['f_exact'].mean()
    hrat = res['h_meas'] / res['h_exact']
    hmean = res['h_meas'].mean() / res['h_exact'].mean()
    print("  z (cm)       force meas      force exact    pull    heat meas      heat exact    ratio")
    for k in range(0, NX3, NX3 // 8):
        print(f"  {res['z'][k]:9.3e}  {res['f_meas'][k]:13.5e}  {res['f_exact'][k]:13.5e}  {pull[k]:6.2f}  "
              f"{res['h_meas'][k]:13.5e}  {res['h_exact'][k]:13.5e}  {hrat[k]:6.4f}")
    print(f"  estimator: force slab mean / exact = {fmean:.5f}, max |pull| = {np.abs(pull).max():.2f}; "
          f"heating slab mean / exact = {hmean:.5f}, max |ratio - 1| = {np.abs(hrat - 1).max():.4f}")
    if abs(fmean - 1.) > args.tol_mean or np.abs(pull).max() > args.pull:
        print("  FAIL: the force estimator"); ok = False
    if abs(hmean - 1.) > args.tol_mean or np.abs(hrat - 1).max() > args.tol_heat:
        print("  FAIL: the heating estimator"); ok = False
    nrat = res['n_meas'] / res['n_exact']
    nmean = res['n_meas'].mean() / res['n_exact'].mean()
    print(f"  absorptions (AbsWeight) slab mean / exact = {nmean:.5f}, max |ratio - 1| = {np.abs(nrat - 1).max():.4f}")
    if abs(nmean - 1.) > args.tol_mean or np.abs(nrat - 1).max() > args.tol_heat:
        print("  FAIL: the absorption count"); ok = False
    return judge_coupling(args, res, rc) and ok


def judge_coupling(args, res, rho_code):
    ok = True
    mr, er = res['mom_ratio'], res['en_ratio']
    print(f"  coupling: v3 / (dt RadforceF3 / rho) = {mr.mean():.6f} (spread {mr.std():.1e}); "
          f"dE / (dt Cooling) = {er.mean():.6f} (spread {er.std():.1e})")
    if np.abs(mr - 1.).max() > args.tol_couple:
        print(f"  FAIL: the momentum coupling is off by {mr.mean():.4g} (a factor rho_code = {rho_code:g} is the old density bug)")
        ok = False
    if np.abs(er - 1.).max() > args.tol_couple:
        print(f"  FAIL: the energy coupling is off by {er.mean():.4g}"); ok = False
    return ok


def judge_budget(args, res):
    ok = True
    print(f"\n== closed slab tau = {res['tau']:g}, Thomson scattering, abs_method = tau, dt = {res['dt']:.4g} s")
    print(f"  budget: heating integrated over the slab / sigma T^4 = {res['heat_ratio']:.5f}; "
          f"absorptions / photon flux = {res['nabs_ratio']:.5f}")
    if abs(res['heat_ratio'] - 1.) > args.tol_mean:
        print("  FAIL: the energy budget"); ok = False
    if abs(res['nabs_ratio'] - 1.) > args.tol_mean:
        print("  FAIL: the photon budget"); ok = False
    return judge_coupling(args, res, 1.0) and ok


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--path', required=True, help='athena directory holding bin/athena')
    ap.add_argument('--workdir', required=True)
    ap.add_argument('--nphot', type=int, default=400000)
    ap.add_argument('--iseed', type=int, default=1)
    ap.add_argument('--tau', type=float, nargs='+', default=[0.1, 3.0, 3.0], help='optical depth of each slab')
    ap.add_argument('--rho-code', type=float, nargs='+', default=[0.01, 10.0, 1.0],
                    help='the density in code units of each slab (sets rho_cgs; the physical density is fixed)')
    ap.add_argument('--abs-method', nargs='+', default=['weight', 'weight', 'tau'],
                    help='the absorption method of each slab: weight and prob deposit at the interaction, tau along the step')
    ap.add_argument('--pull', type=float, default=4.0, help='per-cell force pull allowed')
    ap.add_argument('--tol-heat', type=float, default=0.1,
                    help='per-layer heating ratio allowed (one deposit per photon, so a few percent)')
    ap.add_argument('--tol-mean', type=float, default=0.01, help='slab-mean ratio allowed')
    ap.add_argument('--tol-couple', type=float, default=1.0e-6, help='coupling ratio allowed (roundoff)')
    ap.add_argument('--no-budget', action='store_true', help='skip the closed slab')
    return ap.parse_args(argv)


def main(args):
    if not len(args.tau) == len(args.rho_code) == len(args.abs_method):
        sys.exit('--tau, --rho-code and --abs-method take one value per slab')
    os.makedirs(args.workdir, exist_ok=True)
    ok = True
    for tau, rc, method in zip(args.tau, args.rho_code, args.abs_method):
        ok = judge(args, run_case(args, tau, rc, method)) and ok
    if not args.no_budget:
        ok = judge_budget(args, run_budget(args)) and ok
    print('\nPASS' if ok else '\nFAIL')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main(parse_args())
