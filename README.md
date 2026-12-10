# RD EQD2 Optimizer

RD EQD2 Optimizer compares radiotherapy fractionation schedules using the Resilience–Depletion (RD) model. Given a set of prescriptions and a fixed α/β input, it fits the shoulder parameter Dq by minimizing the dispersion of their equivalent doses in 2 Gy fractions (EQD2). The app reports RD and linear–quadratic (LQ) values for EQD2 and biologically effective dose (BED), relates the fitted RD EQD2 values to observed local tumor control, and tests how the calibration changes with prescription selection and α/β.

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
4. Open **Results** to inspect the fit, compare RD and LQ equivalent doses, or run robustness and permutation analyses. Use **File → Export complete report…** to export the tables, figures, and permutation p-value.

## Documentation

- Open **Help → Manual** or press **F1** for the embedded offline guide. It covers prescription setup, optimization, result interpretation, figure settings, exports, and batch mode. You can also download [manual.html](rd_optimizer_help/manual.html) and open it in a browser.
- [Model and calculations](MATHEMATICS.md) describes the equations, optimization, and statistics used by the app.
- [Build desktop packages](BUILDING.md) explains local builds and releases.
- [Original Resilience–Depletion article in *Medical Physics*](https://aapm.onlinelibrary.wiley.com/doi/10.1002/mp.70490) gives the published model and BED derivation.
- [Determining the Resilience–Depletion Parameters for BED Calculations Across the Full Fractionation Range in Prostate Cancer Using Established Radiotherapy Prescriptions](https://joliverapps.github.io/Resilience-Depletion_Params_for_Prostate_Cancer/) describes the calibration behind the ten-prescription prostate preset.

RD EQD2 Optimizer is distributed under the [MIT License](LICENSE).
