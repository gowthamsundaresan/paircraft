# Paircraft

Paircraft helps explain and check experiments where a magnetic field changes how a light-sensitive
protein behaves. It can calculate the outcome of a specified chemical model, analyze supported
experimental files, and check whether the data can distinguish competing explanations.

## How it works

When a flavin absorbs light, an electron can move and leave two molecules with one unpaired electron
each. These molecules form a *radical pair*. A magnetic field can change how their spins evolve
and, in turn, the fraction of molecules that follow a particular chemical path. That fraction is a
*reaction yield*. The instrument sees an optical signal, such as fluorescence during a camera
exposure or absorbance at a particular wavelength and delay. A readout model connects the chemistry
to that signal.

For example, if the light is steady and a field sends more molecules into a long-lived dark state,
the sample can get dimmer. Paircraft can calculate how brightness responds to a **supplied**
change in singlet yield. Predicting how much a real MagLOV2 sample dims at a specified field also
requires measuring or validating how that field changes the chemistry of the exact construct.

## Models in the repository

| Model | Inputs and output |
| --- | --- |
| [One-proton Haberkorn reference](#oracle-contract-and-reference-implementation) | Given a field, one isotropic nuclear coupling, and assumed reaction rates, calculates singlet and triplet reaction yields. Used to check the spin solver. |
| [Maeda five-nucleus model](#published-five-nucleus-spin-model) | Given a field and the published AtCry1 or EcPL E109A parameter set, calculates secondary radical-pair yield. Includes singlet-selective recombination, secondary-pair formation, and dephasing. |
| [Maeda local perturbation and recovery models](#hypothetical-local-sensitivity) | Changes one spin or kinetic parameter at a time around each published parameter set. A separate local response model uses synthetic observations to test curve prediction and parameter recovery. |
| [Xu Cry4 three-nitrogen model](#xu-2021-cry4-spin-model-conformance) | Given a field and two reaction rates, calculates the forward-yield change with fixed random-fields relaxation. The optical bridge adds a hypothetical scale relating fractional yield change to 530 nm absorbance change. The broad interpolators and local recovery approximations failed their acceptance checks. |
| [Ross four-state photocycle](#photocyclereadout-model) and [steady-state coupling](#spin-yieldreadout-interface) | Given externally supplied singlet yields and photocycle rates, calculates ground, excited, singlet-pair, and triplet-pair populations and fluorescence. The coupling module projects a supplied field-to-yield curve into a steady-state fluorescence curve. |
| [MagLOV2 exposure and design models](#maglov2-readout-design-and-qbi-measurement-guidance) | Calculates fluorescence over individual exposure windows while preserving state across field switches. Synthetic studies compare an effective four-state model, an empirical single-time-constant model, and a zero-response comparator. |
| [MagLOV2 resonance line shapes](#maglov2-readout-design-and-qbi-measurement-guidance) | Fits Gaussian and Lorentzian profiles to deposited optically detected magnetic resonance (ODMR) spectra on the corrected frequency axis. Centres and widths describe the observed lines under the acquisition protocol. |

## What Paircraft can predict today

- **A reaction yield for a specified spin model.** For example, given the published AtCry1 model
  and its protocol, calculate the secondary-pair yield at 50 µT and its relative change from zero
  field. The Maeda oracle supports both published parameter sets over 0–50 mT and abstains on
  unsupported requests. These are deterministic calculations with experimental prediction
  uncertainty unavailable.
- **A fluorescence signal conditional on the chemistry.** Supply the singlet yields and photocycle
  rates to calculate steady-state fluorescence. With illumination, switch timing, and exposure
  windows, calculate an exposure-integrated trace. The supplied yield change sets the magnetic
  input to this calculation.
- **A withheld simulator yield in an agent benchmark.** The task is to estimate the result at
  200 µT after seeing a few lower-field points. Scoring uses a withheld result from the same
  simulator. [Benchmark details](#simulator-backed-agent-benchmark)

Paircraft can also calculate effects from supported deposited measurements and refit spectra
retrospectively. A measured curve may constrain its overall shape while leaving several microscopic
rate combinations plausible. The current [corpus manifest](#corpus-manifest) authorizes zero
training, physical-calibration, or prospective-evaluation records.

## What to predict next and what to measure

| Prediction goal | Recommended wet-lab measurement |
| --- | --- |
| **MagLOV2 fluorescence versus field for one exact construct** | Start with a calibrated low-field fluorescence pilot. Record the sample-location field vector and uncertainty, residual OFF field, raw or minimally processed brightness, switch triggers, and actual exposure windows. Capture dark/background and matched no-response controls across independent preparations. |
| **MagLOV2 fluorescence over time at different light levels** | On that same construct, measure fluorescence at several calibrated irradiances and record dark recovery. Where feasible, collect matched transient absorption to constrain radical formation and decay independently of fluorescence. |
| **Cry4 absorbance versus field, wavelength, and delay** | Collect field-paired, wavelength- and delay-resolved transient absorption on matched preparations. Resolve contributions from the absorbing species and seek an independent kinetic constraint on the effective forward rate. Include direct measurements in the low-field range of interest to test that regime. |
| **A mechanistic MagLOV2 magnetic response** | Record full ODMR spectra with calibrated static field and RF power. Pair them with independent spectroscopy and kinetics to constrain radical identity, signed hyperfine tensors, electron g tensors, relaxation, and spin-selective rates. |

Across these tests, record the exact construct identity, independent preparation and acquisition
IDs, illumination, temperature, oxygen, and medium. Retain the individual reference and target
measurements so shared-reference covariance can be estimated. Start with **one exact MagLOV2
construct**, combining the fluorescence pilot with illumination and recovery traces. Use the
observed variability to plan replication. The current synthetic studies provide no defensible
universal sample size or optimal magnetic field.

The longer-term target is to predict a new sequence's measured response under a specified protocol
with calibrated uncertainty. That requires a validated sequence-to-parameter link, evidence that
the spin and optical models predict the same construct's measured response, and prospective tests
on independent preparations and held-out constructs.

## Technical reference

### Photocycle/readout model

`paircraft.readout` implements the four-state phenomenological model from Ross, Lodesani,
and Aiello (bioRxiv 2026.07.08.737352, equations 1-6 and supplementary equations 16-21).
It numerically evolves ground, excited, singlet-radical-pair, and triplet-radical-pair
populations and supplies the paper's analytical steady state and fluorescence observable.

All kinetic rates and imposed singlet yields carry units, chemical state, structured citation
chains, conditions, evidence status, and uncertainty status. Unverified locations in an
originating source are explicit rather than guessed. The published default singlet yields are
marked as assumed. The package does not derive a yield from a magnetic field, spin
Hamiltonian, protein sequence, or structure; reproducing this readout layer is not a MagLOV2
prediction.

The publication does not provide machine-readable Supplemental Figure 1 values. Regression
tests therefore check its stated numerical/analytical identity and mathematical limiting
behavior instead of choosing tolerances from digitized plot points.

### Spin-yield/readout interface

`paircraft.coupling` projects externally supplied field-dependent singlet yields through the
steady-state readout implementation. Every curve has one explicit spin-system/run identity;
each sample retains a stable point ID, the full magnetic flux density **B** vector in tesla,
coordinate-frame definition, covariance-aware field uncertainty, and the original yield
provenance and uncertainty. A reference is selected by point ID, never by approximate field
matching.

The output is a steady-state readout projection with normalized population total 1.0. It keeps
the exact input curve and readout rates and records calculated emission and relative fluorescence
change separately. Readout conditions are derived from the exact provenance-bearing rate values;
callers cannot attach a contradictory free-form condition. It does not run spin dynamics,
interpolate fields, fit kinetics, propagate uncertainty without a declared joint model, or make a
MagLOV2 or biological prediction.

### Oracle contract and reference implementation

`paircraft.oracle` defines a model-agnostic, uncertainty-aware query/result boundary for
parameterized flavin radical-pair systems. Queries use exact catalog and parameter hashes,
structured radical chemical states, Cartesian magnetic flux density **B** in tesla, structured
conditions, an explicit physical model family, and exact target/reference semantics. Results are a
tagged prediction-or-abstention union, so an unsupported query cannot accidentally carry a numeric
answer. Predictions retain applicability bounds, model/corpus identity, parameter-level provenance,
uncertainty status, and a claim boundary.

The package includes two current callers. A reduced one-proton FAD-radical-anion/tryptophan-radical-
cation reference oracle independently solves an eight-state Haberkorn system and supports absolute
singlet/triplet reaction yields and their target/reference relative changes. A separate Maeda 2012
simulator oracle exposes only the exact AtCry1 and EcPL E109A point-estimate systems, secondary-pair
yield and its relative magnetic effect, and the publication's 0-50 mT model domain. The two oracles
have distinct physical model-family identities because the Maeda system adds competing RP2
formation and singlet-triplet dephasing. Both abstain on unknown schema or parameter hashes,
unsupported observables, altered protocols, fields outside their exact domains, and numerical
failure.

Protocol quantities preserve knowledge component by component. The Maeda context therefore records
known 460 nm wavelength and 5 ns duration alongside unknown irradiance, areal dose, viscosity, and
oxygen state. The reported 5-7 mJ pulse energy is retained as context but is not converted to areal
dose without a beam area.

The numerical kernel is isolated behind the provenance-bearing oracle rather than exposed as a
bare-float public API. It has one fixed topology: two electrons, one isotropic spin-1/2 nucleus, an
initial electronic singlet, an unpolarized nuclear state, and strictly positive singlet/triplet
Haberkorn reaction rates. It is intentionally not a general protein spin solver: nuclear Zeeman,
exchange, dipolar coupling, relaxation, molecular motion, and anisotropic hyperfine interactions
are absent.

This implementation is an engine-conformance benchmark with assumed reaction rates and inherited
hyperfine input. It returns an uncalibrated deterministic point result and is explicitly marked
`simulator_only`; it is not the learned hybrid surrogate, a wet-lab-calibrated oracle, or a MagLOV
prediction. Its reduced kernel has been cross-checked against pinned RadicalPy commit
`3f547bd5afa628a34ff68218fbbc351418b3e247` with the same omitted interactions; that establishes
engine agreement only.

### Published five-nucleus spin model

`paircraft.spin` independently implements the reduced five-nucleus model reported by Maeda et al.
(PNAS 2012 and Supporting Information) for the published AtCry1 and EcPL E109A rate sets. The
Hamiltonian includes identical electron Zeeman terms and five signed isotropic hyperfine
interactions. Its kinetics include singlet-selective back recombination, spin-independent secondary
radical-pair formation, and the reported singlet-triplet dephasing model. The calculated observable
is the infinite-time secondary-pair yield, not fluorescence or the singlet/triplet product yield of
the smaller reference oracle.

The complete 192-state Hilbert model is solved with an energy-basis, Jacobi-preconditioned,
matrix-free GMRES calculation rather than constructing the roughly 22 GB dense Liouvillian. Each
result retains the exact Cartesian **B** vector, full provenance-bearing specification and parameter
hash, model identity, solver/version, achieved residual, uncertainty limitation, and claim boundary.
The two named protein systems identify published point-estimate rate sets; they are not
sequence-resolved models.

Tests verify analytical limits, probability conservation, isotropic rotation invariance, the exact
published parameter values, and the reported qualitative millitesla curve topology. This is a
simulator-only reproduction of the reduced model. The publication does not deposit the numerical
Figure 6 data, fit covariance, exact solver settings, or a complete AtCry construct identity, so
Paircraft does not claim exact fit reproduction, experimental calibration, predictive accuracy, or
validation below Earth's field.

Each absolute simulator prediction carrying a structured numerical execution may be wrapped as a
canonical `SimulationDatum`; this currently applies to the Maeda simulator oracle. The datum embeds
the complete prediction and execution, retains model/code/configuration hashes and dependency
grouping, and emits deterministic JSON. Relative predictions are rejected until composite
target/reference execution provenance exists. Evidence origin is structurally `simulation`, and the
only current corpus membership is `reference_only_not_training`. Paircraft does not call a single
field calculation an agent trajectory and does not assign training or holdout roles without a
separate versioned corpus manifest.

### Corpus manifest

`paircraft.corpus` provides the assignment authority connecting exact simulation and measurement
records without embedding their numerical payloads. Each entry references a datum hash and
multiple leakage-group hashes, records its physical evidence layer, evaluates every possible use,
and keeps scientific eligibility separate from documented commercial-computational and
redistribution permissions. Manifest serialization is canonical and content-addressed.

Version 1 structurally permits only `reference_only` assignment. The training, calibration, and
prospective-evaluation roles exist solely as explicit eligibility questions and must remain
`ineligible` or `unresolved`. A later schema must first define stable cross-version leakage keys,
sealed-outcome provenance, and the mapping between physical evidence layers. Exact rights evidence
is content-addressed; a permissive measurement-rights assertion must match the datum's authenticated
license member.

The current evidence supports only a reference inventory. York MagLOV is legally reusable with
attribution, but its ON field is an approximate uncalibrated scalar, its OFF magnitude is
unquantified, and no calibrated field vector, replicate-aware uncertainty, or validated
spin-to-fluorescence mapping is available. Maeda simulations are deterministic spin-layer
engine-conformance records with unresolved inherited reuse rights, not independent truth. They
coexist in an inventory but are not paired examples. Paircraft therefore currently has zero
manifest-authorized training, physical-calibration, or prospective-evaluation records. Real
generated manifests belong under ignored output paths rather than tracked source.

### Deterministic simulation sweeps

`paircraft.sweeps` plans and executes a reference field sweep through the existing Maeda simulator
oracle. The default design is the explicit Cartesian product of the two exact published
point-estimate systems and 14 ideal z-directed magnetic flux-density values from 0 to 50 mT,
including 10, 20, and 50 µT. It therefore materializes 28 content-addressed jobs without embedding
numerical results. There is no random sampling or seed.

Every target resolves through the authenticated parameter catalog, and execution reconstructs the
exact absolute-secondary-yield query before calling the provenance-bearing oracle. Completed jobs
are accepted only when their query, system, catalog, field, model family, and dependency group match
the plan. All fields for one parameter set share a scientific-family hash that a future
training-capable manifest must keep together rather than splitting them as independent parameter
draws.

This is an enumerated field sensitivity of two reduced published models, not a parameter
distribution, uncertainty ensemble, biological or mutation variability, MagLOV prediction,
surrogate-training corpus, or experimental low-field validation. The current public solver
deliberately rejects altered rates and hyperfines; those require a separately identified
hypothetical-sensitivity model.

The bundle runner executes this plan into one immutable canonical JSON file, resumes only from
individually authenticated partial results, and refuses overwrite. Callers must place generated
files under the ignored `outputs/` boundary required by this repository. Inspection is bound to the
caller's expected plan and replays each job through the canonical deterministic oracle before
accepting the stored bytes. First inspection is therefore compute-bearing: content hashes prove
internal consistency, not that a number was emitted by the intended solver.

The QA view preserves one row per planned field and explicitly pairs every derived relative effect
with its zero-field reference, parameter set, dependency group, execution configuration, and source
datum hashes. Curve summaries report only facts on the enumerated grid, including the exact 10, 20,
and 50 µT points when present; they do not interpolate peaks or crossings. QA publication first
authenticates the source bundle and labels the result simulator-only, uncertainty-unavailable, and
ineligible as evidence of biological variability, mutations, calibration, or prospective
prediction.

### Hypothetical local sensitivity

The separate Maeda local-sensitivity design asks a narrower engineering question: how does the
reduced spin model change when one declared parameter is perturbed while every other input remains
fixed? For each of the two published parent systems it evaluates a baseline plus lower and upper
log-scale perturbations of eight parameters at 0, 10, 20, 50, 100, and 200 µT. The complete design
contains 204 jobs in 34 parameter families and two parent-level dependency groups.

These levels are an experimental design for the simulator, not parameter uncertainty or samples
from a posterior. They are not mutations, proteins, biological replicates, or training examples.
Every result retains the signed baseline value, proposed value, delta, unit, model identity, family
identity, and parent dependency. This matters for negative hyperfine values, where a positive
log-scale change makes the signed value more negative.

The sensitivity bundle runner is locked and resumable. It checkpoints each job, authenticates
partials by exact oracle replay, publishes without replacement, and raises a distinct
published-but-durability-indeterminate error if the final name is linked but its directory cannot be
synchronized. Callers must keep generated bundles under ignored output paths. The grid-only QA report makes
exact same-family zero-field and same-parent baseline comparisons; it does not rank parameters or
interpolate between fields.

### Synthetic calibration design

The Maeda recovery study turns the authenticated local-sensitivity bundle into a deliberately
optimistic experimental-design calculation. It ranks all 17 curves per parent by RMS change in the
normalized 0--200 µT response, retains the smallest parameter set exceeding 95% of cumulative
squared local sensitivity, and fits seeded synthetic measurements with an analytic Gaussian
posterior. The study sweeps the declared noise, field-count, replicate, and measured-variant grids;
200 µT is withheld from fitting.

The synthetic variants are exchangeable and share one log-parameter offset vector exactly. Field
responses between the six authenticated sensitivity points use piecewise-linear interpolation.
Those assumptions make the resulting measurement counts lower bounds. They do not account for
model discrepancy, variant-specific physics, batch effects, uncertain fields, or a fluorescence
readout, and they are not estimates of any laboratory's noise floor. A design may predict a held-out
curve while its physical parameters remain non-identifiable; the output reports these outcomes
separately.

Run the replay-authenticated study into the ignored output boundary:

```sh
uv run paircraft run-maeda-recovery-study \
  --sensitivity-bundle outputs/maeda-sensitivity/maeda-sensitivity-<plan>.bundle.json \
  --sensitivity-qa outputs/maeda-sensitivity/maeda-sensitivity-<plan>.qa.json \
  --output-root outputs/maeda-recovery
```

The immutable JSON filename contains the result SHA-256. It includes every posterior width,
identifiability decision, withheld-field and withheld-variant error and coverage result, the minimum
measurement table, source identities, assumptions, and a plain-English discovery-call summary.

### Cross-system evidence audit

Paircraft can authenticate and ingest the Xu et al. 2021 Figure 2 source workbook without adding a
spreadsheet runtime dependency. The importer retains each deposited x/y pair as processed figure
input and converts millitesla, nanometres, and microseconds to SI at the boundary. Figure 2ab is a
magnetic-field sweep of the fractional 530-nm radical-absorbance effect; Figure 2c is a spectrum at
30 mT; Figure 2d is a pump--probe delay trace at 30 mT, not another field sweep. The importer binds
Figure 2d's displayed `10^5 Delta Delta A` ordinate to dimensionless per-pass absorbance by applying
the source-panel `1e-5` scale. It remains an outcome-exposed processed mean curve without deposited
SEM or covariance, not an empirical noise model. The importer binds
the interpretation to both the exact workbook and supplementary-information hashes and preserves
the sheet, columns, source construct header, and known conditions. Where the workbook does not
encode the ordinate meaning or unit, it remains unset. The importer does not reinterpret figure
inputs as raw acquisitions or infer absent replicates, uncertainties, preparation identities, or
commercial computational-use rights.

The cross-system audit inventories these executable ErCry4, GgCry4, ClCry4, and AtCry1 observations
alongside DmCRY, GgCry4a, and FMN--ascorbate candidates. It deliberately reports that the Maeda
synthetic-recovery study cannot yet be repeated for those systems: a processed field curve is not a
forward model or a sensitivity Jacobian. Cry4 needs one shared kinetic/spin model mapping physical
parameters to field, time-resolved optical, and EPR observables before adding those measurements to
a Bayesian recovery calculation.

Run the audit into the ignored output boundary:

```sh
uv run paircraft audit-cross-system-evidence \
  --xu-figure-2-workbook workbench/cry4-source-audit/extracted/supplementary-information/41586_2021_3618_MOESM4_ESM.xlsx \
  --output-root outputs/cross-system-evidence
```

The result is content-addressed and includes the authenticated observation coverage, per-system
model-readiness blockers, the next executable build, and a short QBI discovery-call ask. It is a
source-coverage audit, not a pooled training corpus, fit, sample-size result, or protein ranking.

### Xu 2021 Cry4 spin-model conformance

`paircraft.spin.xu2021` independently implements the deposited Figure 4 master equation for the
singlet-born FAD radical-anion/TrpH radical-cation pair. The 108-state Hilbert model contains the
three declared isotropic nitrogen hyperfines, identical electron Zeeman terms, singlet-selective
back recombination, spin-independent forward reaction, and the deposited random-fields electron
relaxation superoperator. It calculates the absolute forward-yield effect
`Phi_forward(B) - Phi_forward(0)` and reports both reaction channels, probability conservation, and
the true linear-solver residual.

The corresponding conformance command authenticates the complete 51 by 51 source-data surfaces at
30 mT and 50 µT, evaluates five predeclared rate-grid anchors on each, and compares the independent
calculation with the deposited values using a fixed absolute tolerance. It keeps the supplementary
equations, author code, and numerical workbook as separate evidence objects: agreement with one is
not silently promoted to agreement with all three.

```sh
uv run paircraft validate-xu2021-figure4 \
  --source-workbook workbench/cry4-source-audit/extracted/supplementary-information/41586_2021_3618_MOESM6_ESM.xlsx \
  --output-root outputs/xu2021-conformance
```

A failed conformance verdict blocks use of this reconstruction as a Cry4 oracle. A passing verdict
establishes numerical agreement with selected deposited simulation points, not agreement with the
Figure 2 optical measurements, experimental calibration, or mutation-level prediction.

`paircraft.design.xu2021_observation_bridge` makes the next scientific gap executable without
hiding it inside a fit. For the ErCry4 WT pH 8 series, it can compare the processed fractional
530-nm absorbance effect with the fractional forward-yield change from one fixed rate pair. The
bridge is permanently labelled `hypothesis_only_not_calibrated`: equating those two quantities is
an unvalidated observation model, so its residual is a diagnostic rather than predictive evidence.

The field-ridge audit asks a narrower question: can the eight nonzero ErCry4 WT pH 8 field means
distinguish the reduced model's effective forward and recombination rates from an unknown
yield-to-absorbance amplitude? It authenticates a passing Figure 4 conformance report, excludes the
zero-field contrast from the data count, evaluates a predeclared coarse rate grid, profiles one
dimensionless optical scale, and reports local standardized singular directions. With no deposited
SEM or covariance, this is a deterministic geometry audit—not a likelihood, posterior, fit,
sample-size result, or identifiability claim. Its 50 µT value is always labelled a 75-fold
field-gap extrapolation from the lowest nonzero measurement.

```sh
uv run paircraft audit-xu2021-field-ridge \
  --source-workbook workbench/cry4-source-audit/extracted/supplementary-information/41586_2021_3618_MOESM4_ESM.xlsx \
  --conformance-report outputs/xu2021-conformance/xu2021-figure4-conformance-<hash>.json \
  --output-root outputs/xu2021-field-ridge
```

The next gate builds a crash-resumable 11 by 11 exact rate grid. Every completed rate pair is
published independently under the ignored cache, so an interrupted run resumes without repeating
those solves. Bilinear interpolation is checked against eight predeclared off-grid exact curves and
must achieve at most `5e-6` absolute fractional-response error before any synthetic recovery can
consume it.

```sh
uv run paircraft build-xu2021-field-surrogate \
  --source-workbook workbench/cry4-source-audit/extracted/supplementary-information/41586_2021_3618_MOESM4_ESM.xlsx \
  --conformance-report outputs/xu2021-conformance/xu2021-figure4-conformance-<hash>.json \
  --output-root outputs/xu2021-surrogate
```

The current 11 by 11 result is deliberately refused: its worst off-grid error is about `0.0223`,
far above the `0.000005` threshold. A cubic interpolation check on the same exact grid improved the
worst error to about `0.00373` but still failed by orders of magnitude. The exact grid remains a
valid reusable computational asset; posterior recovery stays blocked pending adaptive refinement or
a faster exact solver.

Adaptive refinement adds eight exact training points in the previously tested nonlinear regions,
uses six disjoint exact points to choose among five predeclared radial-basis interpolators, and
reserves eight further exact points for the untouched final certificate:

```sh
uv run paircraft refine-xu2021-field-surrogate \
  --base-report outputs/xu2021-surrogate/xu2021-surrogate-<hash>.json \
  --output-root outputs/xu2021-adaptive-surrogate
```

This gate also refuses the current model. The selected global cubic RBF has approximately `0.0080`
worst selection error and `0.0142` worst final-certification error. Physics-motivated coordinate
diagnostics based on total reaction-rate scale and forward/recombination competition also remain
orders of magnitude above threshold. Paircraft therefore does not run posterior recovery from this
surrogate. The next route is exact-solver acceleration or a fundamentally different certified
approximation, not additional unstructured interpolation.

The refused global surrogate does not prevent a narrower exact-local study. Paircraft can freeze
three non-boundary coarse Cry4 hypotheses, compute exact finite-difference sensitivities around each,
and require an exact nonlinear certificate across a predeclared local trust region before any
local-linear Gaussian recovery is reported. The study keeps an unknown optical scale separate and
compares two explicitly hypothetical independent constraints: a scale measurement and a direct
measurement of the effective spin-independent forward rate `k_f`. It excludes Figure 2d and makes no
global-identifiability, wet-lab sample-size, mutation, or calibration claim.

```sh
uv run paircraft prepare-xu2021-local-recovery \
  --ridge-report outputs/xu2021-field-ridge/xu2021-field-ridge-<hash>.json \
  --output-root outputs/xu2021-local-recovery
```

This command publishes the authenticated study contract; its status remains
`pending_exact_local_certificate` until the expensive exact local sweep runs and passes.

Execute the crash-resumable exact sweep separately:

```sh
uv run paircraft run-xu2021-local-recovery \
  --contract outputs/xu2021-local-recovery/xu2021-local-recovery-contract-<hash>.json \
  --output-root outputs/xu2021-local-recovery-run
```

When only non-solver contract metadata changes, `--compatible-checkpoint-dir <records-dir>` may
rebind prior checkpoints whose complete solver inputs are identical. Rebinding never authenticates
a value or bypasses compute: every rebound checkpoint is still replayed through the canonical
solver before any bundle or result can be published.

The runner evaluates 570 contract-bound exact jobs, checkpoints each result, and replays every job
through the canonical Xu solver before publishing. It reports the three contract-supplied baseline
hypotheses separately, requires local-linear and numerical-stability certificates, and evaluates
posterior calibration at every synthetic truth corner. The embedded ridge snapshot is
self-consistent, but this runner does not independently replay-authenticate its source-curve
calculation. It explicitly refuses withheld-variant prediction because no variant-to-parameter
forward map exists. Proposed ideal scalar flux densities are not represented as calibrated or
measured fields.

The authenticated broad study refuses all three baseline hypotheses because their exact nonlinear
errors exceed the frozen local-linear threshold. Paircraft therefore makes no measurement-count
recommendation from that result. A separate adaptive follow-up can test one narrower region, but it
must remain labeled post-selection because its baseline and radius were chosen after inspecting the
broad outcome:

```sh
uv run paircraft prepare-xu2021-narrow-local-recovery \
  --parent-result outputs/xu2021-local-recovery-run/xu2021-local-recovery-<hash>.json \
  --parent-bundle outputs/xu2021-local-recovery-run/xu2021-local-exact-<hash>.bundle.json \
  --output-root outputs/xu2021-narrow-local-recovery-contract

uv run paircraft run-xu2021-narrow-local-recovery \
  --contract outputs/xu2021-narrow-local-recovery-contract/\
xu2021-narrow-local-recovery-contract-<hash>.json \
  --output-root outputs/xu2021-narrow-local-recovery-run \
  --compatible-checkpoint-dir outputs/xu2021-local-recovery-run/\
.xu2021-local-exact-<contract-hash>.partial/records
```

The adaptive run uses 190 exact jobs. Only 14 center jobs have solver-identical broad checkpoints;
the other 176 are new, and all 190 are replayed. The accepted adaptive result also refuses: its
maximum absolute response error is approximately `5.036e-6`, just above the predeclared `5e-6`
limit. Numerical stability passes, but the certificate failure still blocks every numeric Cry4
measurement recommendation. Tightening the threshold after seeing this result would invalidate the
gate.

### MagLOV2 readout design and QBI measurement guidance

MagLOV2 is the primary flavoprotein system for the readout-design lane because the reproduced Ross
photocycle is framed around it and it has the strongest public acquisition coverage. Plain MagLOV
and other variants remain separate future comparisons or prospective holdouts; they are not pooled
as MagLOV2 calibration data.

The current executable model is deliberately readout-only. A state-continuous four-state schedule
solver uses an augmented matrix exponential to integrate fluorescence over every exposure window
without resetting populations at OFF/ON switches. The frozen contract declares cadence,
illumination, background, replication, and effective kinetic constraints as planned synthetic sweep
dimensions. The deterministic sweep compares an empirical single-time-constant family with an
effective four-state family, retains an exact zero-response comparator, and refuses absolute
microscopic-yield recovery as non-identifiable. It refuses tesla-valued field
optimization because no construct-specific MagLOV2 field-to-yield model or calibrated
current-to-`B` mapping exists. Frames, cycles, cells, and ROI rows remain distinct from independent
acquisitions.

```sh
uv run paircraft prepare-maglov2-readout-design \
  --output-root outputs/maglov2-readout-design

uv run paircraft run-maglov2-readout-sweep \
  --contract outputs/maglov2-readout-design/maglov2-readout-design-<hash>.json \
  --output-root outputs/maglov2-readout-sweep

uv run paircraft audit-maglov2-candidate-readiness \
  --output-root outputs/maglov2-candidate-readiness

uv run paircraft audit-maglov2-odmr-axis \
  --metadata data/public-inputs/experiments/payloads/oxford-v3/59258273_metadata.json \
  --notebook data/public-inputs/experiments/payloads/oxford-v3/59258741_Fig1_PanelE.ipynb \
  --output-root outputs/maglov2-odmr-axis-conformance

uv run paircraft analyze-maglov2-odmr-spectra \
  --input-root data/public-inputs/experiments/payloads/oxford-v3 \
  --provider-record data/public-inputs/experiments/provider-records/oxford-30344995-v3.json \
  --metadata data/public-inputs/experiments/payloads/oxford-v3/59258273_metadata.json \
  --panel-d-notebook data/public-inputs/experiments/payloads/oxford-v3/59258750_Fig1_PanelD.ipynb \
  --panel-e-notebook data/public-inputs/experiments/payloads/oxford-v3/59258741_Fig1_PanelE.ipynb \
  --panel-d-cache "data/public-inputs/experiments/payloads/oxford-v3/\
59258756_MagLOV 2_LED 0.05_0.npz" \
  --output-root outputs/maglov2-odmr-features

uv run paircraft build-qbi-measurement-guidance \
  --cry4-contract outputs/xu2021-local-recovery/xu2021-local-recovery-contract-<hash>.json \
  --maglov2-contract outputs/maglov2-readout-design/maglov2-readout-design-<hash>.json \
  --output-root outputs/qbi-measurement-guidance

uv run paircraft build-qbi-numeric-guidance \
  --broad-cry4-result outputs/xu2021-local-recovery-run/xu2021-local-recovery-<hash>.json \
  --broad-cry4-bundle outputs/xu2021-local-recovery-run/xu2021-local-exact-<hash>.bundle.json \
  --cry4-result outputs/xu2021-narrow-local-recovery-run/\
xu2021-narrow-local-recovery-<hash>.json \
  --cry4-bundle outputs/xu2021-narrow-local-recovery-run/\
xu2021-narrow-local-exact-<hash>.bundle.json \
  --maglov2-result outputs/maglov2-readout-sweep/maglov2-readout-sweep-<hash>.json \
  --output-root outputs/qbi-numeric-guidance
```

The MagLOV2 result is synthetic and readout-only. It reconstructs deterministically from its
embedded contract and reports separate effective-parameter recovery tables conditional on each
registered timing interpretation. It refuses a timing-robust minimum while measured timestamps are
absent. Independent acquisitions are reported per illumination condition and total acquisition
series and camera exposures are costed separately. The study assumes optimistic independent
Gaussian frame noise and a shared four-state effective amplitude across illumination conditions. It
does not calibrate a magnetic response or estimate a laboratory noise floor.

The separate candidate-readiness audit incorporates the newer public FMN radical-anion/W89 radical-
cation proposal without promoting it to a calibrated model. It binds the source-exact pRSET R10
protein hash, preserves the proposed radical identity and calculated/inherited parameter statuses,
and refuses numerical execution. The public record still lacks MagLOV2-specific g tensors,
machine-readable signed hyperfine tensors in a common frame, a field-dependent relaxation
operator, complete spin-selective kinetics, a calibrated spin-to-fluorescence map, joint
uncertainty, and an author numerical surface. The report converts those blockers into a ranked QBI
ask: source-exact tested construct identity; vector-calibrated sub-mT fluorescence with raw timing
and independent preparations; full ODMR spectra with power calibration; and matched radical-pair
and recovery kinetics. It emits no magnetic prediction or wet-lab sample-size recommendation.

The Oxford Figure 1e ODMR-axis audit authenticates the deposited metadata and notebook and checks
the frequency transformation before any resonance feature is accepted. The notebook trims five of
100 acquisition bins from each end, then remaps the remaining 90 bins across the original frequency
range. This preserves the sweep midpoint but expands frequency widths by about 11.24% and shifts
the retained endpoints by about 20.20 MHz. Paircraft therefore keeps those processed spectra as
retrospective evidence while refusing their linewidth and off-centre position features until they
are reprocessed on the correctly sliced acquisition axis.

The corrected feature audit authenticates one selected Figure 1d spectrum and all 20 Figure 1e
processed acquisitions: five magnet positions with four technical sweeps each. It preflights exact
NPZ members, numeric dtypes, shapes, and archive sizes before materialization, then checks finite
values immediately after safely loading numeric arrays with pickle disabled. Figure 1d and Figure
1e remain separate because their illumination, aggregation, and detrending operators differ. The
Figure 1e audit preserves both conflicting scalar field annotations: metadata says
`21.64 mT` at every position, while the notebook labels `19.25–23.75 mT` values as measured. Neither
is promoted to a field vector.

Both bounded Lorentzian and Gaussian group fits pass at all five positions. Corrected-axis centres
span approximately 541–664 MHz and effective widths approximately 69–90 MHz, conditional on the
deposited illumination and RF protocol. Single-sweep fits are retained only as technical-repeat
diagnostics; cells and sweeps are not biological replicates. The unit-range curve is used only for
shape fitting, while the pre-normalization percent residual is retained separately so normalized
height is never called ODMR contrast. These outcome-exposed 19–24 mT features test ingestion,
frequency-axis handling, and spectroscopy requirements, but they do not constrain the sub-mT MFE
map, establish the initial spin state, identify intrinsic `T2`, or unlock the MagLOV2 forward model.

The QBI report federates the two systems rather than pooling them. Cry4 absorbance and MagLOV2
fluorescence retain separate units, assumptions, model families, and conditional tables. The shared
ask is experimental infrastructure: exact construct identity; preparation and acquisition IDs;
calibrated field vectors including the OFF residual; acquired timestamps and exposure windows;
illumination, temperature, oxygen, and medium; minimally processed observations; dark/background
controls; and repeated same-construct acquisitions across independent preparations. It publishes no
universal noise threshold or combined measurement count.

The result-backed numeric report is stricter than the contract-only report: it fully replays the
broad and adaptive Cry4 bundles, reconstructs the accepted MagLOV2 sweep, preserves the broad and
adaptive Cry4 refusals, and retains all 90 MagLOV2 conditional design cells. It reports acquisition
series, illumination conditions, and camera exposures separately. MagLOV2 minima remain conditional
on a declared timing interpretation and synthetic noise assumption; they are not biological
replicate counts, timing-robust advice, or tesla-valued field recommendations.

Figure 2d is ingested as a dimensionless per-pass absorbance difference using the published
`10^5 Delta Delta A` panel scale. It is quantitatively usable only as an outcome-exposed processed
mean curve. A finite-time reduced-model kernel was investigated separately, but the initial exact
matrix-free propagation path exceeded the current runtime budget and was not shipped. More
importantly, no public 530-nm extinction-weighted state map or deposited transient simulation
exists, so Figure 2d remains outside the field-only analysis rather than being attached to the
integrated-yield solver.

### Simulator-backed agent benchmark

`paircraft.benchmark` currently implements one task: adaptive field selection followed by prediction
of a withheld simulator yield at 200 µT. An agent sees evaluator-issued, receipt-bearing
observations at 0 and 10 µT,
may query at most two of 20, 50, and 100 µT, and returns one scalar prediction. The evaluator keeps
the target, oracle, parameter family, answer commitment, and transcript state outside the agent
artifact. Task IDs and receipts are opaque keyed hashes.

The deployable agent bundle contains only a standard-library contract, prompt, request/response
schemas, and a non-secret `manifest.json` inventory. Tests run it in an isolated Python process that
cannot import Paircraft's evaluator or oracle. A separate evaluator-side local runner accepts any
typed Python agent callback and can
execute five trials while retaining failed factory, agent, answer, and evaluator attempts. This
local callback interface is model-vendor-neutral, but same-process Python introspection is not a
security boundary; deployed agents require process isolation and transport RPC.

Scoring is deterministic numerical error plus interaction-policy compliance and query budget. Its
tolerance is a grading scale, not predictive uncertainty. The benchmark does not yet ask an agent
to design a wet-lab protocol, score scientific novelty, or calibrate an effect against oracle
uncertainty. It is a simulator-backed benchmark skeleton, not the learned hybrid oracle described
by the product thesis.

Run the complete demonstration. The caller must choose a generated-output location; the repository's
gitignored `outputs/` tree is recommended:

```sh
uv run paircraft run-benchmark-demo --output-root outputs/benchmark-demo
```

The command deterministically selects one non-baseline 200 µT simulator task, emits the isolated
agent contract bundle, runs a transparent nearest-field persistence baseline through the local
callback runner, and publishes a canonical content-addressed evaluator summary. It generates a
fresh evaluator nonce in memory and never serializes or returns it. The scientific target selection
is deterministic, but the nonce affects the opaque task, prompt, bundle, answer commitment, and
summary identities. Exact run artifacts therefore cannot be reproduced, and the commitment cannot
later be reopened after the nonce is discarded. The baseline is a heuristic, not a learned agent;
the demo remains simulator-only, uncalibrated, and non-secure in its local callback execution.

### Wet-lab audit boundary

`paircraft.audit` defines where a future wet-lab result connects without becoming benchmark truth.
The trusted evaluator can exact-replay a sealed simulator target; a prospective registration binds
that target to declared protocol and condition identities; and content authentication checks exact
source, analysis, and verifier artifact bytes.

Version 1 deliberately cannot emit `match` or `drift`. It has no external authority that verifies
seal chronology, deterministic extraction, independent preparations, interval-calibration
provenance, or a versioned required-condition schema. Every comparison therefore returns
`insufficient_evidence`, even if self-asserted intervals overlap or the measured scalar exactly
equals the simulator. Byte identity is not scientific validation, and an audit never promotes an
oracle's calibration tier or authorizes data for training.

### What remains for the product thesis

Paircraft does not yet contain a learned surrogate trained on eligible literature measurements and
spin trajectories, calibrated predictive uncertainty, a prospective wet-lab evaluation set, or a
structured experimental-proposal grader. Those require a leakage-safe data contract, documented
computational-use rights, independent experimental replicates, authenticated calibrated fields,
and a validated mapping between spin yield and the measured readout. Until then, the repository is
an auditable simulator, evidence inventory, persistence layer, and one oracle-separated,
process-separable adaptive-prediction benchmark—not a predictive sequence-to-magnetoresponse
platform.

### Experimental traces

`paircraft.experiments` provides an immutable, typed boundary for measured scalar traces. It
currently reads the Oxford MARY scalar OME-TIFF/configuration/schedule format and Oxford
key/value-header photodiode CSV files. Every trace retains exact content hashes, source versions,
locations, licenses, sample and construct labels, processing class, observable, units, acquisition
conditions, and magnetic-control current.

The folded MFE analysis implements an explicit OFF/ON sign convention,
`(I_on - I_off) / I_off`, and records its discard, steady-state, and spline-baseline configuration.
Calculated results retain the executing algorithm/version and explicitly state that uncertainty is
not calculated when no replicate hierarchy or joint error model is available.
Magnet current is retained as amperes and is never presented as magnetic flux density **B** without
a separate calibration. The reader refuses non-scalar TIFF frames, ambiguous terminal schedule
events, object/pickled arrays, inconsistent frame counts, and derived traces passed as raw input.
It does not segment cells, deserialize deposited pickle bundles, reproduce the unavailable QBI
curve, or establish a low-field biological response.

For the final Oxford Nature Figure 1c deposit, Paircraft safely ingests the authenticated 153x900
processed single-cell trace matrix and reconstructs the illustratively selected row-40 display.
It also reports E2, a response-blind distribution of per-cell medians over technical cycles. E3 is
a separate same-acquisition pooled ratio over eligible cell-cycle numerators and denominators,
verified against the denominator-weighted eligible cell-cycle ratios; it does not weight the E2
per-cell medians. These are deposited ROI-derived traces: the final
deposit has no raw images, individual row-to-mask mapping, or complete segmentation parameters.
Paircraft therefore does not call this a raw segmentation reproduction or a biological-population
estimate.

The Oxford calibration-corpus command authenticates all five final-v3 MFE archives, freezes the
descriptive transform before outcome access, and records every numeric read in a durable,
hash-chained journal. It emits a compact Tier-D corpus with 644 anonymous deposited rows, their
technical cycles, and frame-phase trajectories. The acquisitions are described separately: the
corpus does not fit a model, create a holdout, establish biological replication, or rank variants.

Paircraft also authenticates and reads the CC BY 4.0 York MagLOV Figure 6 trace directly from its
versioned project archive. The record preserves the 498 deposited `Mean` counts-per-pixel values,
decodes the embedded PCO frame timestamps, and aligns the pinned script's unsynchronized
field-on/field-off annotations without executing downloaded code. The source reports approximately
10 mT when the field is on; this remains an uncalibrated approximate scalar, while the off-state
field is explicitly unquantified. Illumination is represented as separate approximate source
reports in SI units: 470 nm center wavelength, 20 nm half-bandwidth, and 500 W/m² irradiance, plus
continuous temporal mode. The trace is a deposited figure input whose pixel aggregation geometry
is not reported, not a raw-image stack or a spin-yield measurement. The supporting publication is
explicitly marked as a non-peer-reviewed preprint.

The canonical `MeasuredDatum` keeps source/member hashes, CC BY attribution, conditions,
replication and uncertainty status, limitations, and deterministic content hashes. This first
datum is structurally `measurement` and `reference_only_not_training`: the deposit contains no
independent-replicate evidence or pointwise uncertainty for this showcased trace, so it cannot
calibrate the oracle by itself.

## Requirements

- [uv](https://docs.astral.sh/uv/)
- CPython 3.13 for development; CPython 3.13–3.15 are supported
- Docker for container builds

## Setup

```sh
uv sync --locked --all-groups
uv run pre-commit install
```

## Quality gates

```sh
uv run ruff format --check .
uv run ruff check .
uv run mypy src tests
uv run pytest
uv run pyproject-fmt --check pyproject.toml
uv run mdformat --check AGENTS.md README.md CONTRIBUTING.md SECURITY.md
uv run yamllint .github .pre-commit-config.yaml
uv run pip-audit
uv build
```

## CLI

```sh
uv run paircraft --version
uv run python -m paircraft --version
uv run paircraft reproduce-oxford-fig1c \
  --processed-npz data/public-inputs/experiments/payloads/oxford-v3/59258873_MFE_single_cell_data_0.npz \
  --metadata data/public-inputs/experiments/payloads/oxford-v3/59258273_metadata.json \
  --notebook data/public-inputs/experiments/payloads/oxford-v3/59258753_Fig1_PanelC.ipynb \
  --output-dir outputs/oxford-fig1c
uv run paircraft build-oxford-calibration-corpus \
  --input-root data/public-inputs/experiments/payloads/oxford-v3 \
  --metadata data/public-inputs/experiments/payloads/oxford-v3/59258273_metadata.json \
  --output-root outputs/oxford-calibration \
  --result-name corpus
```

The output directory is published as one complete atomic unit and must not already exist. Paircraft
refuses to overwrite a prior scientific result.

## Container

```sh
docker build --tag paircraft:local .
docker run --rm paircraft:local --version
```

## Project structure

```text
src/paircraft/  installable application package
tests/          behavior-focused tests
.github/        continuous integration and dependency automation
workbench/      ignored private research and planning material
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development contract and
[SECURITY.md](SECURITY.md) for vulnerability reporting.

## License

No open-source license has been granted. All rights are reserved until a license is selected.
