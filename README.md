# BDG fluctuations

Numerical companion to *Unconditional Variance Bounds and Quantitative Central Limit Theorems for the 4D Smeared Benincasa–Dowker–Glaser Action* by [Shiling Yan](https://orcid.org/0009-0000-4928-6685).

The scripts evaluate bounds for Poisson sprinklings on Minkowski diamonds and cosmological past cones. The manuscript supplies the geometric arguments, asymptotic estimates and proof of uniqueness.

## Correction to the crossing certificate

This local revision (1.0.1) uses degree 72 and bounds the exponential remainder with 2R. For partially retained overlaps, U + V - eps v can exceed one. The polynomial still uses R. Run the corrected certificate with `python -m certificates.cert_thm4_crossing_negative`. Its upper bound is -3302213/1000000.

## Run from a source checkout

Use Python 3.9 or later. Create an isolated environment in the repository root.

~~~sh
python -m venv .venv
~~~

Activate with `./.venv/Scripts/Activate.ps1` in PowerShell or `source .venv/bin/activate` on Linux and macOS. Then run the following commands from the repository root.

~~~sh
python -m pip install -r requirements-reference.txt -e .
python reproduce_paper_a.py --mode fast
python reproduce_paper_a.py --mode full
python -m unittest discover -s tests -v
~~~

The reference run used Python 3.9.7, NumPy 1.26.4, SciPy 1.13.1, mpmath 1.3.0 and SymPy 1.14.0. For compatible newer versions use `python -m pip install -e .`. Numba is optional for sparse kernels. Keep assertions enabled and do not set PYTHONOPTIMIZE.

| Command | Expected result | Scope |
| --- | --- | --- |
| fast | 7 checks | Replays archived factors at L = 95 and 100 |
| full | 16 checks | Includes live finite-density computations and integral bounds |
| unittest | 54 tests | Identities, arithmetic, standalone imports and regression coverage |

The L = 95 calculation uses projection orders 23 and 19 with truncation 560. A failed assertion or a nonzero exit code indicates a failed check. The full run can take several minutes. GitHub Actions runs fast mode and unit tests on pushes and pull requests. A manual workflow run also executes full mode.

## Inputs and outputs

The runner reads the versioned logs in `data/crossing_logs/`. Keep this directory with the source checkout. The generated `data/step1_verification_summary.json` is ignored by Git. The numerical kernels are in `bdg_fluctuations/` and the mathematical checks are in `certificates/`.

## Citation and license

Use [CITATION.cff](CITATION.cff) for this revision. The [archived baseline](https://doi.org/10.5281/zenodo.25451705) is version 1.0.0 and predates the correction. The [Zenodo project record](https://doi.org/10.5281/zenodo.25451704) covers all releases. The source is distributed under the [MIT license](LICENSE).

## Theorem-to-Certificate Map


| Manuscript Result | Script(s) |
| --- | --- |
| Proposition 2.1 (BDG kernel identities) | `certificates/verify_identities.py` |
| Theorem 3.1 (Uniform flat lower bound, `c_flat >= 3.9e-5`) | `certificates/_certify_timelike.py`, `certificates/cert_thm1_flat_uniform.py` |
| Theorem 4.2 (Global negativity `kappa_1(L) < 0` for all `L > 0`) | `certificates/cert_thm2_kappa1_{origin,bridge,tail}.py` |
| Theorem 4.3 (Spacelike second-chaos constant `c_2`) | `certificates/cert_thm3_spacelike_c2.py`, `certificates/cert_thm3_plancherel_helper.py` |
| Lemma 4.4 & Theorem 4.5 (Finite crossing window `7 < L_0(1) < 95`) | `certificates/cert_thm4_crossing_{negative,endpoint,bulk,midpoint,combine}.py` |
| Theorem 4.6 (Numerical inputs to uniqueness, `K_* = 16/c_2^2`) | `certificates/cert_thm5_small_eps_uniqueness.py` |
| Lemma 5.2, Theorem 5.3 & Theorem 5.11 (Planck 2018 `LambdaCDM` & Region III CLT) | `certificates/cert_thm7_curved_clt.py` |
| Lemmas 5.1, 5.5--5.7, Theorem 5.4 & Theorem 5.8 (`dS_4` & general 4D GH bounds) | `certificates/cert_thm8_ds4_and_gh_bounds.py` |
