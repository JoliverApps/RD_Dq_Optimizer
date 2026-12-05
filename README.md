# RD EQD2 Optimizer

RD EQD2 Optimizer compares radiotherapy fractionation schedules using the Resilience–Depletion (RD) model. Given a set of prescriptions and a fixed α/β input, it fits the shoulder parameter Dq by minimizing the dispersion of their equivalent doses in 2 Gy fractions (EQD2). The app reports RD and linear–quadratic (LQ) values for EQD2 and biologically effective dose (BED), relates the fitted RD EQD2 values to observed local tumor control, and tests how the calibration changes with prescription selection and α/β. See the [mathematical reference](MATHEMATICS.md) for the model, statistics, and fitting procedures.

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

To run the standalone script, keep it alongside [requirements.txt](requirements.txt), install the dependencies, and launch the script directly.

```sh
python -m pip install -r requirements.txt
python rd_eqd2_optimizer.py
```

## Run an optimization

1. Check a set in the **Prescription sets** sidebar. First launch selects **Prostate — 10 prescriptions**, with α/β = 1.5 Gy. Use **New set**, **Edit set**, or **Import…** to work with your own prescriptions.
2. In **Prescriptions**, open the tab for the set and check **Include** for at least two rows. Use **Include all prescriptions** above the list to check or clear all rows in that set. The set checkboxes in the sidebar control which sets are fitted.
3. Enter a positive **α/β (Gy)** for each selected set. **Save α/β** stores the value for later sessions.
4. In **Optimization settings**, enter the search start, end, and step, choose the objective function, and set the profile tolerance.
5. Click **Run optimization**. The app fits each checked set independently and opens **Results**.

With all ten built-in prostate prescriptions and the default settings, the app gives Dq = 3.4833 Gy, mean RD EQD2 = 75.59 Gy, sample SD = 2.96 Gy, RSD = 3.92%, and η = 0.086% at the displayed precision.

Drag the dividers to resize the sidebar and its two panels. Use the mouse wheel over a list, table, form, or analysis summary to scroll vertically when its content extends beyond the visible area. **Ctrl+N** creates a set, **Ctrl+O** imports a CSV, and **Ctrl+R** runs the optimizer.

Calculations display progress in a separate window. Use **Cancel** or **Esc** to stop at the next calculation checkpoint. The app applies results after a run completes. Changing the selected sets, prescription inputs, or optimization settings clears the displayed fit until you run it again.

## Manage prescription sets

Use **New set** or **Edit set** to open the editor. Enter a set name, a positive α/β, and at least two prescriptions. Each row needs a unique name within the set, a positive total dose in Gy, and a positive integer fraction count. Use **+ Add prescription** and **Remove** to change the rows. Enter an observed **Local tumor control (%)** from 0 to 100 where available. Leave the cell blank when the outcome is unknown. Click **Save prescription set** to store the edits.

To remove a saved set, select its tab and choose **Prescriptions → Delete prescription set**.

The first prescription with 2 Gy per fraction supplies the automatic reference line in **EQD2 dispersion**. Use the **Reference** radio button on a row to choose a different prescription. The line shows that prescription's RD EQD2 at the fitted Dq, even when the row is unchecked for optimization. All EQD2 calculations use 2 Gy as the reference fraction size.

### Import and export a set

Use **Import…** to open a CSV in the editor and review it before saving. Start with the [sample prescription CSV](samples/prostate.csv).

| CSV column | Required | Value |
| --- | --- | --- |
| `name` | Yes | Prescription name |
| `total_gy` | Yes | Total physical dose in Gy |
| `fractions` | Yes | Number of fractions |
| `prescriptions_set` | No | Set name. If absent, the editor uses the filename. |
| `alpha_beta` | No | Positive α/β in Gy. If absent, enter it in the editor. |
| `is_reference` | No | Use `1` for the reference row and `0` or blank for the other rows. |
| `local_control_pct` | No | Observed local tumor control percentage. Enter `97.5` for 97.5% and leave unknown outcomes blank. |

Each UTF-8 file holds one set with at least two prescriptions. If you repeat the set name or α/β across rows, use the same value throughout. **Export…** writes the checked prescriptions in the viewed set with its current α/β and any recorded outcomes. Choose CSV for a file you can import into the app. Keep the reference row checked to include its reference marker in the CSV.

## Optimization settings

The search evaluates candidate q values and reports the minimizing value as Dq. The default search runs from 0 to 50 Gy in 0.001 Gy steps. The grid includes both endpoints and includes zero when it lies in the interval. The app refines interior minima between neighboring grid points. If the grid exceeds the point limit, increase the step or narrow the interval.

Positive q uses the entered α/β and describes a standard shoulder. Negative q uses the negative of the entered α/β and describes an inverted shoulder. At q = 0, the RD response is linear and BED and EQD2 both equal the total physical dose.

| Objective function | Quantity minimized |
| --- | --- |
| Sum of squared deviations (SSE) | Sum of squared EQD2 deviations from the set mean |
| Standard deviation (SD) | Sample standard deviation of the EQD2 values |
| Range | Highest minus lowest EQD2 |

**Profile tolerance (%)** specifies how far the reported profile measure may rise above its minimum, within the interval connected to the selected fit. The app uses sample SD for the SSE and SD criteria and EQD2 range for the range criterion. The default tolerance is 5%.

## Read the results

The **Calibration summary** gives one row per optimized set with the selected α/β, fitted Dq, objective value, mean EQD2, sample SD, relative standard deviation (RSD), trend measure η, range, and profile bounds. η measures the absolute change in the fitted EQD2 trend across the observed range of doses per fraction, expressed as a percentage of mean EQD2. **BOUNDARY** marks a minimum at an endpoint of the search interval. **Outside search** means the app found no tolerance crossing on at least one side of the minimum within that interval.

| Results view | What it shows |
| --- | --- |
| **Optimization profile** | The selected objective across q for all fitted sets, with the minima and available profile bounds. |
| **EQD2 dispersion** | RD EQD2 versus dose per fraction at the fitted Dq, with optional LQ points, prescription labels, and 95% confidence intervals for the displayed model means. Enter a positive **Reference EQD2 (Gy)** or leave it blank to hide the line, then click **Apply**. |
| **Clinical evaluation** | The relationship between fitted RD EQD2 and the recorded local control percentages. |
| **Robustness** | Leave-one-out recalibration, α/β sensitivity, and a permutation test for EQD2 dispersion. |

Use **Optimized set** to select the set shown in the three analysis tabs. **Analysis…** opens those views in a separate window and adds **Prescription values**, which lists RD and LQ BED and EQD2 for each checked prescription, and **Summary & trends**, which lists the model parameters and descriptive statistics.

The LQ comparison uses the signed α/β of the fitted branch, or the entered positive value at Dq = 0. At α/β = −2 Gy, LQ EQD2 is undefined and appears as **N/A**. At Dq = 0, the RD sensitization rate is also shown as **N/A**.

### Clinical evaluation

Open **Clinical evaluation → Analysis** for the number of observations, means, ranges, and the linear trend with R² when defined. Open **Clinical evaluation → Plot** to see one point for each checked prescription with a recorded outcome, with its fitted RD EQD2 on the horizontal axis and observed local control on the vertical axis. All checked prescriptions contribute to the Dq calibration through their doses and fraction counts. Each recorded outcome carries equal weight in the clinical analysis.

By default, the plot leaves space for its legend below the lowest observed local control. Use **Legend position** to move it to another edge or corner.

The summary reports the RD and LQ EQD2 spans in Gy and the LQ-to-RD span ratio for the same prescriptions. When a compact majority subgroup meets the cluster rule, a shaded rectangle encloses its points and the summary reports its spans separately. [EQD2 spans and cluster rule](MATHEMATICS.md#enclosing-rectangles-and-clusters)

The prostate set has six recorded local-control outcomes. Their mean RD EQD2 is 75.79 Gy, mean local control is 96.28%, and the linear fit has R² = 0.013. Their EQD2 spans are 7.60 Gy for RD and 49.85 Gy for LQ. The shaded group contains 79.2 Gy in 44 fractions, 70 Gy in 28 fractions, 40 Gy in five fractions, and 38 Gy in four fractions. Its EQD2 spans are 2.08 Gy for RD and 44.75 Gy for LQ, with local control from 96.0% to 99.4%.

**Fitted beta mean** displays a fitted conditional mean when the data support a stable fit. A dose-dependent fit needs at least four observations with variation in both EQD2 and local control. At constant EQD2, an intercept-only fit needs at least three varying outcomes. **95% fitted beta interval** displays the fitted 2.5th and 97.5th percentiles of local control at each EQD2. The analysis also reports the fit status. [Beta distribution model](MATHEMATICS.md#beta-regression)

### Robustness

In **Robustness**, enter one or more comma-separated positive α/β values in Gy and click **Run robustness analysis**. The sensitivity table shows how recalibration at each input affects Dq and the EQD2 distribution.

For sets with at least three checked prescriptions, **Leave-one-out** refits Dq after omitting each prescription in turn, then evaluates the omitted prescription's EQD2 at that fit. The view reports how far each held-out EQD2 falls from the remaining prescriptions' mean and gives the root mean square of those deviations. When dose per fraction varies, the view also reports the Dq that makes the EQD2 trend as close to horizontal as possible within the search interval.

Open **Robustness → Permutation test** and click **Run permutation test** to see how often reassigned total doses produce an optimized sample EQD2 SD at or below the observed value. **Automatic** uses exact enumeration for up to two million assignments and Monte Carlo sampling for larger sets. You can also select **Exact** or **Monte Carlo** directly and set the sample count. The result shows the method used, the observed SD, and the number of qualifying assignments. Exact runs on large sets can take time and can be cancelled. [Permutation test method](MATHEMATICS.md#permutation-test)

## Save, print, and export

In either window, display a plot and choose **File → Save plot…** (**Ctrl+S**) or **File → Print plot…** (**Ctrl+P**). To work with the clinical figure, select **Clinical evaluation → Plot**. Both commands are disabled when the current view contains no plot.

Every plot uses **Output**, **Titles & axes**, **Typography**, and **Appearance** for shared settings. The **Plot-specific** tab holds the controls for the active figure. The preview updates alongside the settings as you edit. Choose **Save plot…** to select a filename or **Print plot…** to open the operating system’s print dialog. The Linux print dialog uses GTK 3 and Cairo. The app remembers settings separately for the optimization profile, dispersion plot, and clinical plot. Use **Factory defaults** to restore the original settings for the active plot.

The default output is a 7 × 5.3 in PDF at 600 ppi with cropping off. Plots use Computer Modern, with regular 10 pt axis labels and 8.5 pt ticks, legend text, and statistics. The title is hidden by default and uses bold 11 pt text when enabled. The grid and legend are shown, with the legend placed at the lower right where space permits. Numeric fields accept numbers and check the allowed range when you apply the settings. File formats, font families, positions, and line styles use dropdowns.

Suggested filenames describe the selected output, for example `RDAndLQEQD2VersusDosePerFraction.pdf` or `ObservedLocalTumorControlVersusRDEQD2.pdf`.

In **Typography**, use **Bold title** and **Bold axis labels** independently for any plot. The optimization profile lists Dq and the curve statistics below each curve’s name in the legend. The dispersion statistics show the RD sample SD and, when enabled, the 95% confidence interval for the mean and the trend equation. Showing LQ adds the corresponding LQ statistics. Set the box position with **Statistics position** on the **Plot-specific** tab.

Use **Legend position** in **Appearance** to choose **best**, an edge, or a corner. The dispersion and clinical plots make room for the legend at the chosen edge. The optimization profile keeps its usual axis scale and moves the legend when needed to clear the marked minima. This tab also controls data line style and width, marker size, primary series color, and grid appearance.

Use **Apply to all plots** in a plot’s save or print settings to copy the current shared settings to all three plots and continue editing. Blank axis limits restore automatic scaling, and each plot keeps its own title, axis labels, and plot-specific options. To change only selected shared settings, choose **Edit → Standardize plots…** and fill in the relevant fields.

Use **Plot-specific** to show or hide overlays. On the optimization profile, choose whether to show objective curves, minimum markers, or the profile bounds. On the dispersion plot, control the RD and LQ trends, reference line, mean lines, RD standard deviation band, and trend equations. On the clinical plot, control the observed mean, linear fit, prescription cluster, beta distribution mean, and beta distribution interval.

**File → Export results…** opens a data export dialog in either window. Choose CSV, Excel, TSV, JSON, or LaTeX, and export the current set or all optimized sets. Include the optimization grid or calculated robustness results if needed. A permutation result is included for each set on which you have run the test. In the **Prescriptions** menu, **Export prescription set…** offers CSV, Excel, and JSON for the checked prescriptions in the viewed set. Use CSV for re-import.

Choose **File → Export complete report…** or the **Export complete report…** option under **Export results** to generate a Results section for the current optimized set. It covers the selected prescriptions, Dq calibration and EQD2 agreement, and descriptor robustness. The calibration paragraph gives the permutation p-value, using the completed test for that set or running **Automatic** during export. The final subsection shows recorded local control against RD EQD2 with the mean, linear fit, and shaded cluster where available. Word and PDF embed the figures. LaTeX creates a subfolder containing `CompleteResultsReport.tex` and its vector PDF figures.

[Online manual](https://joliverapps.github.io/RD_Dq_Optimizer/)

## Run in batch mode

Install the Python project to use `rd-eqd2-optimizer`, or substitute `python rd_eqd2_optimizer.py` when running the script directly.

```sh
rd-eqd2-optimizer --batch --dataset prostate --out results/prostate
rd-eqd2-optimizer --batch --csv samples/prostate.csv --out results/csv
rd-eqd2-optimizer --batch --set "Prostate — 10 prescriptions" --out results/saved
```

A batch run uses all prescriptions in the chosen set. It takes α/β from the preset, CSV, or saved set. A CSV without `alpha_beta` uses 1.5 Gy. Use `--ab` to override α/β and `--bound-pct` to set the profile tolerance. Choose the objective with `--method sse`, `--method sd`, or `--method range`. Run `rd-eqd2-optimizer --help` to see all arguments.

The output folder contains the optimization grid, fitted per-prescription EQD2 values with any recorded outcomes, and the profile image. Use the desktop analysis views for clinical and robustness outputs.

## Saved data

The default data folder is `%USERPROFILE%\.rd_dq_optimizer` on Windows and `~/.rd_dq_optimizer` on macOS and Linux. The Python app and desktop downloads use the same default folder for a given user account.

| File | Contents |
| --- | --- |
| `prescriptions.sqlite3` | Saved prescriptions, α/β inputs, reference choices, and local control values |
| `plot_settings.json` | Saved output settings for each plot |
| `application.log` | Output from windowed builds that lack a console |

Close the app before copying `prescriptions.sqlite3` as a backup. Use `--db` or set `RD_DQ_DB_PATH` to open a different prescription database.

For build and release instructions, see [Build desktop packages](BUILDING.md). RD EQD2 Optimizer is distributed under the [MIT License](LICENSE).
