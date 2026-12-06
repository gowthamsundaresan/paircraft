# Paircraft

Paircraft analyzes experiments where a magnetic field changes a light-sensitive protein's chemistry.
Light can create a **radical pair**. A field can change which reaction path the pair takes. The
fraction that takes a path is its **yield**. A separate model links chemistry to an optical signal.

## Models and predictions

| Model | Input → output | Scope |
| --- | --- | --- |
| [One-proton Haberkorn](docs/reference.md#oracle-contract-and-reference-implementation) | Field and fixed parameters → singlet and triplet yields | Solver reference |
| [Maeda five-nucleus](docs/reference.md#published-five-nucleus-spin-model) | Field and published AtCry1 or EcPL E109A parameters → secondary-pair yield and relative effect | Deterministic simulation over 0–50 mT |
| [Maeda sensitivity and recovery](docs/reference.md#hypothetical-local-sensitivity) | Parameter perturbations → changes in simulated curves and synthetic recovery estimates | Experimental-design study |
| [Xu Cry4 three-nitrogen](docs/reference.md#xu-2021-cry4-spin-model-conformance) | Field and two reaction rates → change in forward yield | Checked against published simulations. The absorbance link is hypothetical and recovery studies failed their approximation checks. |
| [Ross four-state photocycle](docs/reference.md#photocyclereadout-model) and [steady-state coupling](docs/reference.md#spin-yieldreadout-interface) | Supplied singlet yields and rates → state populations and steady-state fluorescence | A field-to-yield curve must be supplied to predict a fluorescence curve. |
| [MagLOV2 exposure and design](docs/reference.md#maglov2-readout-design-and-qbi-measurement-guidance) | Supplied yields, rates, and timing → exposure-integrated fluorescence | Synthetic comparison of four-state, single-time-constant, and zero-response models |
| [MagLOV2 resonance fits](docs/reference.md#maglov2-readout-design-and-qbi-measurement-guidance) | Deposited spectra → Gaussian and Lorentzian centres and widths | Retrospective fits on the corrected frequency axis |

For example, Paircraft can calculate the **published AtCry1 model's yield at 50 µT**. Predicting how
much a real MagLOV2 sample dims at that field requires a calibrated link from field to chemistry to
fluorescence. Predicting a new sequence also requires a validated sequence-to-parameter model.
Experimental prediction error bars remain unavailable.

Paircraft also [analyzes deposited optical traces](docs/reference.md#experimental-traces) and
[benchmarks prediction of a withheld simulator yield](docs/reference.md#simulator-backed-agent-benchmark).
The [corpus manifest](docs/reference.md#corpus-manifest) currently permits reference use only.

## Next predictions and wet-lab tests

| Prediction goal | Measurement to prioritize |
| --- | --- |
| **MagLOV2 fluorescence versus field** | Start with one exact construct. Record low-field fluorescence, calibrated field vectors including the residual OFF field, actual timing, and background controls across independent preparations. |
| **MagLOV2 fluorescence over time** | Repeat at several calibrated light levels and record dark recovery. Add matched transient absorption where feasible. |
| **Cry4 absorbance versus field and delay** | Collect field-paired transient absorption across wavelengths and delays, including the low-field range of interest. Use species-resolved kinetics to constrain the effective forward rate. |
| **MagLOV2 spin mechanism** | Collect full optically detected magnetic resonance (ODMR) spectra across calibrated static fields and RF powers. Use complementary spectroscopy and kinetics to constrain spin and reaction parameters. |

Record construct and preparation IDs, illumination, temperature, oxygen, and medium. Keep the
underlying reference measurements. Use pilot variability to plan replication. The current studies
supply no universal sample size or optimal field.

## Quick start

Use [uv](https://docs.astral.sh/uv/) with CPython 3.13 for development. Paircraft supports
CPython 3.13–3.15.

```sh
uv sync --locked --all-groups
uv run paircraft --help
```

See the [technical reference](docs/reference.md) for evidence, analysis commands, and validation
limits, and [CONTRIBUTING.md](CONTRIBUTING.md) for development.

## License

All rights reserved.
