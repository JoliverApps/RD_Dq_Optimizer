# RD EQD2 Optimizer

RD EQD2 Optimizer fits the Resilience–Depletion (RD) descriptor Dq at a fixed α/β by minimizing the dispersion of equivalent doses in 2 Gy fractions (EQD2). It compares RD and linear–quadratic (LQ) EQD2 and biologically effective dose (BED), checks calibration robustness, and summarizes the local tumor control percentages supplied with a prescription set.

## Run the app

Download a package from the [latest desktop release](https://github.com/JoliverApps/RD_Dq_Optimizer/releases/latest). Each package includes the Python runtime and dependencies.

| Platform | Download | Launch |
| --- | --- | --- |
| Windows x64 | [Portable executable](https://github.com/JoliverApps/RD_Dq_Optimizer/releases/latest/download/RD_EQD2_Optimizer-Windows-x86_64.exe) | Open the downloaded `.exe`. |
| macOS Apple silicon | [App archive](https://github.com/JoliverApps/RD_Dq_Optimizer/releases/latest/download/RD_EQD2_Optimizer-macOS-arm64.zip) | Extract the archive and open `RD_EQD2_Optimizer.app`. |
| macOS Intel | [App archive](https://github.com/JoliverApps/RD_Dq_Optimizer/releases/latest/download/RD_EQD2_Optimizer-macOS-x86_64.zip) | Extract the archive and open `RD_EQD2_Optimizer.app`. |
| Linux x64 | [Executable archive](https://github.com/JoliverApps/RD_Dq_Optimizer/releases/latest/download/RD_EQD2_Optimizer-Linux-x86_64.tar.gz) | Extract the archive and run `./RD_EQD2_Optimizer` from a graphical session. |

The Linux package targets Ubuntu 22.04 and compatible desktop distributions. The Windows executable is unsigned and the macOS packages are unnotarized. [SHA-256 checksums](https://github.com/JoliverApps/RD_Dq_Optimizer/releases/latest/download/SHA256SUMS.txt)

### Run from Python

Use Python 3.11 or 3.12 with pip and Tcl/Tk. From the repository root, install and run the app.

```sh
python -m pip install .
rd-eqd2-optimizer
```

To run the script directly, keep [requirements.txt](requirements.txt) and the [manual folder](rd_optimizer_help/) alongside it.

```sh
python -m pip install -r requirements.txt
python rd_eqd2_optimizer.py
```

## Run an optimization

1. Select a prescription set in the sidebar. The app includes a ten-prescription prostate preset. Use **New set** or **Import…** to work with your own prescriptions.
2. In **Prescriptions**, check the schedules to include and enter a positive α/β for each selected set.
3. Set the search interval and objective in **Optimization settings**, then click **Run optimization**.
4. Open **Results → EQD2 dispersion** for per-prescription values and side-by-side RD and LQ statistics. In **Clinical evaluation → Observations**, select any two or more rows to compare dose per fraction, EQD2 and local control. Prescriptions are expressed as $(D,n)$, with total dose $D$ in Gy and $n$ fractions. Dose per fraction is $d=D/n$.
5. Open **Robustness** for the calibration span and its signed mean gradients, leave-one-out means and sample SDs, and changes in Dq with α/β. **Clinical evaluation** plots a logistic regression fit across the displayed RD EQD2 range and reports BED₅₀, EQD2₅₀, and γ₅₀ when a positive midpoint can be estimated.
6. Open **p-value test** anytime. Sampling starts at 1–100 Gy and 1–100 fractions. Selecting a set loads its bounds. The test can fit the reference automatically or use a manually supplied N, α/β and EQD2 sample SD. Set M and the random seed, then click **Run simulation**.
7. Choose **File → Export complete report…** for Word, PDF, or LaTeX. The report includes prescription and calibration tables, figures, the Monte Carlo p-value test, leave-one-out recalibration and RMSE, α/β sensitivity, and a clinical summary when observations are available.

## One-dimensional optimization

The prescription set supplies the fixed α/β magnitude. Select **Dq** or **r** as the search coordinate. The sign follows the branch and negative values are supported. Each coordinate retains its own bounds and step. Both SSE and range are available. Sample SD remains a reported statistic and determines the SSE profile tolerance.

- **Full grid search** returns a grid point, including endpoints and zero when in bounds.
- **Grid + Brent** refines sampled minima. Use this to reproduce the refined prostate fit of 3.4833 Gy at α/β = 1.5 Gy.
- **Bounded Brent** assumes one minimum per sign branch. A separate display mesh supplies the plot. Check the result against a grid if the profile has several minima.

The desktop and command line default to full grid search. Existing Python calls that omit the solver retain refinement. The same search settings carry through to refits and Monte Carlo comparisons.

```sh
python rd_eqd2_optimizer.py --batch --ab 1.5 --coordinate dq --solver hybrid --objective sse
python rd_eqd2_optimizer.py --batch --ab 1.5 --coordinate r --r-start -1 --r-end 0.999 --r-step 0.001 --solver grid --objective range
```

## Documentation

- Open **Help → Manual** or press **F1** for the embedded offline guide. It covers prescription setup, optimization, result interpretation, figure settings, exports, and batch mode. You can also download [manual.html](rd_optimizer_help/manual.html) and open it in a browser.
- [Model and calculations](MATHEMATICS.md) describes the equations, optimization, and statistics used by the app.
- [Build desktop packages](BUILDING.md) explains local builds and releases.
- [Original Resilience–Depletion article in *Medical Physics*](https://aapm.onlinelibrary.wiley.com/doi/10.1002/mp.70490) gives the published model and BED derivation.
- [Determining the Resilience–Depletion Parameters for BED Calculations Across the Full Fractionation Range in Prostate Cancer Using Established Radiotherapy Prescriptions](https://joliverapps.github.io/Resilience-Depletion_Params_for_Prostate_Cancer/) describes the calibration behind the ten-prescription prostate preset.

RD EQD2 Optimizer is distributed under the [MIT License](LICENSE).
