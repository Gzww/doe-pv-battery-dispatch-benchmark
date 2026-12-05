# Residential PV-Battery Dispatch Under Dynamic Operating Envelopes: Empirical Benchmark & Verifiable Release

> **Manuscript Status:** Companion empirical verification and cryptographic source-escrow repository for a manuscript currently under peer review at *IEEE Transactions on Smart Grid*.
>
> **Zero-Key Reproducibility:** Anyone can audit all **174 held-out solar homes**, **467,712 half-hourly physical meter steps**, **five-component cost identities**, **Holm–Bonferroni / Bootstrap statistical tests**, and **publication figures** in ~10 seconds via `python verify_benchmark.py` — no decryption key required.

---

## 1. Why This Benchmark Matters: Grid & Prosumer Significance

Rapid rooftop photovoltaic (PV) adoption on low-voltage (LV) distribution feeders creates a two-sided congestion bottleneck: **midday reverse-power voltage rise** and **evening peak transformer overloading**. Rather than imposing punitive static export caps (e.g., 1.5 kW) or costly substation upgrades, distribution network service providers are rolling out **Dynamic Operating Envelopes (DOEs)** — time-varying, feeder-aware export and import limits broadcast to customer gateways (such as IEEE Std 2030.5 flexible exports in South Australia).

For behind-the-meter residential batteries operating under time-of-use (TOU) tariffs and steep import-exceedance penalties (`11.0x` the peak retail rate), continuous DOEs expose a critical operational dilemma uncovered by our multi-year empirical study:

- **Open-Loop & Point-Forecast Fragility:** Cloud transients and evening demand spikes within a 30-minute dispatch interval routinely trigger costly import-cap exceedances or premature midday PV curtailment when schedules ignore intra-step uncertainty.
- **The "Robust Afternoon Hoarding Trap":** Conventional power-space distributionally robust controllers — specifically tuned **Wasserstein Distributionally Robust Optimization (WDRO)** — hedge against worst-case evening spikes indiscriminately across operating states. Even on uncongested afternoons, WDRO hoards battery state-of-charge (SOC), withholds profitable peak-TOU discharge, inflates peak retail grid imports by **+68.4%**, and ends up **more expensive than risk-neutral stochastic control**.
- **Edge-Gateway Practicality:** Residential inverter gateways require millisecond-level linear programming (LP) execution without commercial mixed-integer (MILP) solvers, validation-heavy ambiguity-radius tuning, or neural-network training pipelines.

This benchmark demonstrates that **aligning uncertainty representation with feeder congestion regimes and real-time inverter actuation** resolves this trade-off — simultaneously lowering household electricity bills, preserving evening peak arbitrage, protecting feeder import envelopes, and running in **30.6 ms/step** on standard open-source LP solvers.

---

## 2. Headline Empirical Findings (174 Held-Out Ausgrid Homes)

All controllers are evaluated out of sample on **174 unseen residential prosumers** grouped into **8 postcode-aggregated feeders** (56 seasonal evaluation days = 2,688 half-hourly steps per home; **32,739,840** total verified closed-loop steps across the full study matrix, with **zero** power-balance, SOC-window, or hard export-cap violations).

### 2.1 Out-of-Sample Operating Performance ($K = 32$)

| Controller | Median / Mean Cost (A$/d) | Median / Mean Regret (A$/d) | Median $\mathrm{CVaR}_{95}$ Viol. (kWh/d) | Online Solve / LP (ms/step) | Win Rate vs. Baseline | Mean Paired Saving [95% Bootstrap CI] (A$/d) | Two-Sided $p_{\mathrm{Holm}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PF-MPC** *(Hindsight Lower Bound)* | 1.4243 / 2.3662 | 0.0000 / 0.0000 | 0.0000 | 3.6 (3.5) | — | — | — |
| **RBC** *(Self-Consumption Heuristic)* | 2.2023 / 3.7289 | 0.7404 / 1.3627 | 1.6694 | 0.0 (0.0) | **98.9%** (172/174) | +1.0897 [+0.8890, +1.3149] | $2.11 \times 10^{-29}$ |
| **DMPC** *(Point-Forecast MPC)* | 2.4621 / 3.6612 | 0.9088 / 1.2950 | 1.4658 | 3.5 (3.4) | **100.0%** (174/174) | +1.0220 [+0.8997, +1.1549] | $2.11 \times 10^{-29}$ |
| **QMPC** *(Empirical Quantile Margin)* | 2.4741 / 3.4401 | 0.9491 / 1.0740 | 0.2780 | 3.6 (3.5) | **100.0%** (174/174) | +0.8010 [+0.7321, +0.8733] | $2.11 \times 10^{-29}$ |
| **FFS-SMPC** *(Fast Forward Selection)* | 1.8290 / 2.8041 | 0.2482 / 0.4379 | 0.5129 | 15.9 (15.7) | **87.4%** (152/174) | +0.1649 [+0.1327, +0.2004] | $1.89 \times 10^{-24}$ |
| **WDRO** *(Tuned Esfahani–Kuhn, $\varepsilon^*=0.20$ kW)* | 1.8076 / 2.8016 | 0.3847 / 0.4355 | **0.0000** | 48.9 (48.7) | **88.5%** (154/174) | +0.1625 [+0.1406, +0.1849] | $1.46 \times 10^{-22}$ |
| **KM-SMPC** *(K-Means Scenario MPC)* | 1.7940 / 2.7876 | 0.2478 / 0.4215 | 0.4324 | 15.9 (15.7) | **88.5%** (154/174) | +0.1485 [+0.1183, +0.1819] | $1.90 \times 10^{-23}$ |
| **ACTR** *(Diurnal Adaptive Tail Reduction)* | 1.7303 / 2.7377 | 0.2172 / 0.3715 | 0.3227 | 16.2 (16.0) | **83.3%** (145/174) | +0.0985 [+0.0749, +0.1247] | $2.75 \times 10^{-19}$ |
| **GC-SMPC** *(Gaussian-Copula SMPC)* | 1.6830 / 2.7316 | 0.2229 / 0.3655 | 0.3181 | 16.1 (15.9) | **86.8%** (151/174) | +0.0925 [+0.0718, +0.1151] | $1.46 \times 10^{-22}$ |
| **Proposed (Ours)** | **1.6191 / 2.6391** | **0.1845 / 0.2730** | 0.0968 | 30.6 (17.3) | — | — | — |

### 2.2 Five Practical Takeaways & Operational Trade-Offs for Smart Grid Deployment

1. **Explicit Three-Way Cost–Risk–Runtime Trade-Off:** Across 174 held-out homes, the proposed controller achieves the lowest household operating cost (`1.6191 / 2.6391` A$/d, **88.5%** win rate over tuned WDRO) and cuts median regret by **52.0%** (`0.1845` vs. `0.3847` A$/d), trading a `0.0968`-kWh/d residual household tail exceedance against WDRO's `0.0000`-kWh/d static afternoon hoarding (`17:00` mean SOC `8.00` vs. `7.66` kWh, inflating peak-TOU retail imports by **+68.4%** or `+0.2691` A$/d to save only `0.0649` A$/d in exceedance penalties), while solving pure LPs faster than WDRO (`30.6` vs. `48.9` ms/step) albeit slower than `15.9`-ms single-pass scenario baselines.
2. **Feeder-Group Evening Peak Shaving & Envelope Relief:** Aggregating PCC power across the **8 postcode-aggregated feeders** (prior to unbalanced AC power-flow modeling), WDRO's afternoon battery hoarding raises `17:00–21:00` grid import by **+52.1%** (`0.357` vs. `0.235` kW/home). By sustaining evening discharge while guarding tight caps, the proposed controller lowers **mean feeder evening `P99` demand** across the 8 feeders from **33.85 to 27.56 kW** (**-18.6%** vs. WDRO) and `174`-home portfolio evening `P99` demand from `329.3` kW (no storage) to **181.0 kW** (**-45.0%** vs. no storage and **-20.9%** below WDRO's `229.0` kW), while cutting feeder envelope-exceedance duration by **35.3%** (`0.69` vs. `1.06` h/feeder) and exceedance energy by **40.5%** (`5.76` vs. `9.67` kWh/feeder).
3. **Sub-30-Minute Physical Timing & Sensing-Delay Resilience:** Disaggregating each Ausgrid 30-minute PV and load mean into **six energy-preserving 5-minute physical sub-steps** (`2.81 million` sub-steps per controller) via zero-mean first-order autoregressive templates ($\rho_{\mathrm{load}}=0.55,\;\rho_{\mathrm{pv}}=0.60$) scaled to the empirical half-interval relative amplitudes (`20.4%` load, `12.4%` PV) of `186,905` Open Power System Data (OPSD) 15-minute residential solar-home intervals, local point-of-common-coupling current-transformer (CT) sensing saves **+0.9745 A$/d** over open-loop schedules (**212.7%** of the 30-min benchmark gain, winning on `174/174` homes), retains significant gains under a `1`-min filter lag (**+0.7972 A$/d**, $p = 2.64 \times 10^{-30}$) and a strict `5`-min discrete delay (**+0.0720 A$/d**, $p = 9.52 \times 10^{-7}$), and degrades under a `15`-min telemetry lag (`-0.3192` A$/d), confirming the necessity of local PCC CT sensing.
4. **Automatic Relaxation on Uncongested Feeders:** Under a loose-DOE regime (`13.9%` tight steps), fixed-radius WDRO continues hoarding afternoon energy (`0.5270` vs. `0.3827` A$/d peak imports) and stalls at `2.0396` A$/d, whereas the proposed controller reaches **1.9651 A$/d** with **0.0000 kWh/d** median $\mathrm{CVaR}_{95}$ violation (**87.9%** win rate over WDRO, $p_{\mathrm{Holm}} = 9.30 \times 10^{-21}$).
5. **Small-Sample Efficiency & Pure LP Exactness:** With only **$K = 16$ scenarios (`20.5 ms/step`)**, the proposed controller (`2.6532` A$/d) already outperforms **$K = 64$** KM-SMPC (`2.7768` A$/d), ACTR (`2.7283` A$/d), and WDRO (`2.8008` A$/d at `109.5 ms/step`). Across `2,688` peak-summer congested steps on all `8` feeders, open-source HiGHS dual simplex and interior-point solvers agree within **$1.38 \times 10^{-9}$ A$**, matching a zero-gap `47`-binary MILP within **$10^{-8}$ A$** on **98.7%** of steps (`4.0979` vs. `4.0985` A$/d, **0** simultaneous charge-discharge steps) without `4.2x` slower mean MILP solve times or `18.5x` worst-case branch-and-bound spikes.

---

## 3. Empirical Visual Highlights

### Paired Cost Savings & Regret Distribution Across 174 Homes
![Paired Cost Savings and Regret CDF](assets/benchmark_paired_savings.png)

### Feeder-Level Evening Peak & Envelope-Exceedance Impact (8 Radial LV Feeders)
![Feeder-Level Evening Peak and Exceedance Impact](assets/benchmark_feeder_evening_impact.png)

### Afternoon Battery Hoarding vs. Forecast-Volatility Gains (467,712 Steps)
![3D Hoarding and Site Heterogeneity Surfaces](assets/benchmark_3d_hoarding_and_rmse.png)

### Scenario-Budget Runtime Frontier ($K \in \{8, 16, 32, 64\}$)
![Scenario Budget Computational Frontier](assets/benchmark_budget_frontier.png)

### Representative 48-h Twin-Congestion Rollout (Held-Out Site #33)
![Representative 48-h Rollout](assets/benchmark_48h_congestion_rollout.png)

---

## 4. 10-Second Zero-Key Independent Verification

Clone this repository and run the standalone auditor using standard scientific Python (`numpy`, `pandas`, `scipy`, `matplotlib`):

```bash
pip install -r requirements.txt
python verify_benchmark.py
```

Without requiring any passphrase or proprietary solver, `verify_benchmark.py` independently executes **seven audit gates** and writes `verified_outputs/VERIFICATION_REPORT.json` plus fresh vector/raster plots:

1. **SHA-256 Ledger & Escrow Commitment Check:** Verifies cryptographic hashes of all 9 benchmark ledgers in `data/` and the sealed source bundle in `sealed_source/`.
2. **467,712-Step Half-Hourly Physical Conservation Audit:** Verifies Kirchhoff PCC power balance, battery SOC state transitions across seasonal blocks, `[1.0, 9.0]` kWh SOC bounds, `[0, 5.0]` kW inverter limits, zero simultaneous charging/discharging, hard export caps `0 <= p_exp <= E_t`, and exact half-hourly step costs across all `174` held-out homes (`174 x 2,688 = 467,712` steps) plus the `48-h` multi-controller rollout.
3. **Raw-Day Tail Violation Audit:** Recomputes per-site `P95` and `CVaR95` import exceedances directly from the `174 x 56`-day violation arrays (`holdout_174_daily_violations.npz`).
4. **Exact 5-Component Cost Identity:** Verifies `Net Cost == Off-Peak Import + Peak Import - Export Credit + Violation Penalty + Cycle Degradation` across every held-out home (`max residual < 1e-11 A$/d`).
5. **Pre-Registered Nonparametric Family Tests:** Recomputes two-sided paired Wilcoxon signed-rank tests, step-down Holm–Bonferroni adjustments across Families 1–3, and `10,000`-resample bootstrap 95% confidence intervals.
6. **Feeder Evening Peak & 5-Min Timing Audit:** Verifies aggregate 8-feeder evening `P99` peak demand, envelope-exceedance duration, and 5-minute sub-step measurement-delay sensitivity ledgers.
7. **Empirical Figure Regeneration:** Rebuilds all five multi-panel PNG and vector PDF benchmark figures directly from `data/`.

---

## 5. Pre-Acceptance Source Protection & Cryptographic Escrow

To protect unpublished algorithmic contributions while the manuscript is under peer review, the reference controller source code is distributed in `sealed_source/core_solver_bundle.aes256` encrypted with **authenticated AES-256-GCM** (`PBKDF2-HMAC-SHA256`, `600,000` iterations).

- **Committed Plaintext `.tar.gz` SHA-256:** `5f4ab3fd596a66081e7dcc81a556a52c103145b5613dfad5a6636cc5ffaddc00`
- **Sealed Bundle `.aes256` SHA-256:** `bd5567ed1ec87b36ee8a7dd8186744c9b278d112797969b7540e01dc2c49a4d7`

### For Editors & Reviewers (or Post-Acceptance Release)
With the review passphrase provided confidentially to the editorial office (which will also be published directly in this `README` upon manuscript acceptance), unlock and verify byte-for-byte SHA-256 source authenticity in one command:

```bash
python unlock_source.py --passphrase "<REVIEW_PASSPHRASE>" --out-dir unlocked_source
```

---

## 6. Repository Structure

```text
.
├── README.md                          # Grid significance, empirical findings, and verification guide
├── requirements.txt                   # Standard Python scientific + cryptography dependencies
├── verify_benchmark.py                # Zero-key 467,712-step physics, statistical, and figure verifier
├── unlock_source.py                   # Authenticated AES-256-GCM source unlocker & SHA-256 verifier
├── assets/                            # Pre-rendered empirical benchmark figures
├── data/                              # Sanitized 174-home ledgers & 467,712-step physical meter series
│   ├── DATA_MANIFEST.json             # SHA-256 file hashes, plant constants, and tariff parameters
│   ├── holdout_174_site_metrics.csv   # Per-home operating metrics & 5-term cost breakdown (N = 174)
│   ├── holdout_174_daily_violations.npz # Raw 56-day import-exceedance arrays per home
│   ├── loose_doe_174_site_metrics.csv # Per-home operating metrics under loose DOEs
│   ├── scenario_budget_frontier.csv   # K in {8, 16, 32, 64} cost, CVaR95, and solve-time curves
│   ├── milp_solver_audit_summary.json # 8-feeder LP vs. 47-binary MILP exactness & latency audit
│   ├── feeder_evening_impact.json     # 8-feeder evening P99 peak, exceedance duration, and load curves
│   ├── timing_delay_sensitivity.json  # 2.81M 5-min sub-step plant & 0/1/5/15-min sensing delay audit
│   ├── holdout_174_physical_steps.npz # 174 x 2,688 half-hourly physical meter trajectories
│   └── site33_48h_rollout_steps.csv   # Representative 48-h twin-congestion physical trajectories
└── sealed_source/
    ├── SOURCE_COMMITMENT.json         # Cryptographic commitment metadata & SHA-256 digests
    └── core_solver_bundle.aes256      # AES-256-GCM encrypted controller source bundle
```
