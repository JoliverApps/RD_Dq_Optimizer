# Build desktop packages

Use 64-bit Python 3.11 or 3.12 with pip, venv, and Tcl/Tk on the target platform. Run the build in a graphical session so it can exercise the desktop interface.

```sh
python tools/build.py Build Release
```

The build creates a virtual environment in `.venv-build`, installs the pinned dependencies, and runs checks against both the source app and the packaged executable. The package and build manifest are written to `dist/Release`.

For headless Linux, install Tk, Xvfb, and xauth, then run `xvfb-run -a python tools/build.py Build Release`. On Windows, you can also run `Build.cmd Build Release`. Set `RD_PYTHON` to the full path to `python.exe` to select the interpreter used by the launcher.

## Publish desktop packages

1. Set the new release version in [pyproject.toml](pyproject.toml) and commit it to `main`. Each published release uses a unique version.
2. In GitHub, open **Actions → Build desktop apps → Run workflow**.
3. Select **main** and click **Run workflow**.

The [manual workflow](.github/workflows/desktop-release.yml) builds and verifies the Windows x64 executable. It uploads the executable and its SHA-256 checksum to a draft release, then publishes it after both uploads succeed. The [README download link](README.md#download-for-windows) follows the latest release. Runs on other branches provide a downloadable Windows workflow artifact.

## Sign a local Windows Debug build

Install a Windows 10 or 11 SDK with SignTool. From the repository folder in PowerShell, run the setup command.

```powershell
py -3.12 tools\debug_signing.py setup
```

Read the certificate trust description and type `TRUST` to continue. Windows may ask you to confirm the trust change. Setup adds a one-year code-signing certificate to the current user's certificate stores for local testing. Its non-exportable private key stays in the user's Personal certificate store. The app's signing settings store the certificate thumbprint in `%LOCALAPPDATA%\RD_EQD2_Optimizer\debug-signing.json`. Running setup again reuses an existing unexpired certificate.

Build and launch the Debug package.

```powershell
.\Build.cmd Build Debug
.\dist\Debug\RD_EQD2_Optimizer\RD_EQD2_Optimizer.exe
```

With signing configured, the Debug build signs the executable, verifies its Authenticode signature, and runs its checks. The certificate is for local Debug builds under the configured Windows account.

Delete `debug-signing.json` to stop signing Debug builds. To remove the certificate from the account, open `certmgr.msc` and match the thumbprint printed by setup before removing **RD EQD2 Optimizer Local Debug** from the **Trusted Root Certification Authorities**, **Trusted Publishers**, and **Personal** certificate stores.
