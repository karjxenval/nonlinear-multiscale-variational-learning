# Reproducibility map

## Configuration used for the manuscript

The numerical values reported in the manuscript correspond to:

```text
configs/full.json
```

The archived outputs are:

```text
outputs_full/
```

The full-run manifest records master seed `20260717`, Python 3.13.9, NumPy 2.3.5, Windows 11, the complete experiment configuration, and elapsed runtime.

## Reported scaling laws

The manuscript's fitted slopes are stored in:

- `outputs_full/tables/epsilon_slopes.json`
- `outputs_full/tables/N_slopes.json`

The reported values are:

| varied quantity | observable | fitted slope | bootstrap 95% interval | R-squared |
|---|---:|---:|---:|---:|
| `1/eps` | strong residual | 0.9969 | [0.9952, 0.9986] | 0.999978 |
| `1/eps` | squared strong loss | 1.9937 | [1.9904, 1.9973] | 0.999981 |
| `1/eps` | variational energy | -0.0011 | [-0.0046, 0.0025] | 0.047505 |
| `N` | strong residual | -0.4979 | [-0.5031, -0.4925] | 0.999748 |
| `N` | squared strong loss | -0.4964 | [-0.5046, -0.4874] | 0.999778 |
| `N` | variational energy | -0.4995 | [-0.5063, -0.4924] | 0.999761 |

The underlying replicate-level observations are in:

- `outputs_full/raw/epsilon_scaling_raw.csv`
- `outputs_full/raw/N_scaling_raw.csv`

## Normalized collapse

The complete two-parameter grid is in:

- `outputs_full/raw/collapse.csv`
- `outputs_full/tables/collapse_stats.json`

The coefficients of variation reported in the paper are approximately:

- residual: 1.34%;
- squared loss: 2.52%;
- variational energy: 1.46%.

## Explicit theorem lower-bound comparison

The empirical values, theorem constants, and ratios are stored in:

```text
outputs_full/tables/theorem_lower_bound_ratios.csv
```

## Dimension and nonlinear-strength robustness

Replicate-level data and fitted slopes are stored in:

- `outputs_full/raw/dimension_nonlinearity_raw.csv`
- `outputs_full/tables/dimension_nonlinearity_slopes.csv`

The full experiment tests dimensions 1, 2, and 3 and nonlinear strengths 0.0, 0.4, 0.8, and 1.2.

## Sampling concentration

The lower-tail failure probabilities are stored in:

```text
outputs_full/raw/concentration.csv
```

The full run uses 3,000 trials for each `(eps, N)` pair and a population midpoint grid of 262,144 points.

## Primal--dual certificates and state approximation

The full state-by-state audit is stored in:

```text
outputs_full/raw/primal_dual_certificate.csv
```

The certificate summary is stored in:

```text
outputs_full/tables/certificate_audit.json
```

The archived audit records a positive minimum certificate margin and gap-to-energy ratios close to one. The publication figures are:

- `outputs_full/figures/fig_primal_dual_certificate.pdf`
- `outputs_full/figures/fig_state_approximation.pdf`

## Integrity verification

Run:

```text
sha256sum -c checksums.sha256
```

on Linux/macOS or Git Bash to verify the archived source and reported-output files.
