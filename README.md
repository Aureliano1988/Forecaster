# Displacement Forecaster

Desktop application for oil production forecasting based on historical production data.

## Overview

Displacement Forecaster is a Python-based desktop tool designed for petroleum engineers to analyze well production history and generate production forecasts using established reservoir engineering methods.

## Key Features

- **Data Import**: Load monthly production data (oil, gas, water) by wells from CSV and Excel files.
- **Multiple Forecasting Methods**:
  - **Displacement Characteristics** — forecast oil recovery based on cumulative production relationships (Nazarov-Sipachev, Sazonov, Maksimov, cumulative oil vs. cumulative liquid).
  - **Decline Curve Analysis (DCA)** — Arps decline models (exponential, hyperbolic, harmonic) for rate-time and rate-cumulative analysis.
  - **Fractional Flow Analysis** — water cut vs. recovery factor relationships based on Buckley-Leverett theory.
- **Interactive Plotting**: Visualize historical data and forecasts with interactive charts.
- **Trend Selection**: Manually select data ranges for trend fitting and adjust forecast parameters.
- **Export**: Save forecast results and plots for reporting.

## Tech Stack

- **Language**: Python 3.10+
- **GUI Framework**: PySide6 (Qt for Python)
- **Data Processing**: Pandas, NumPy, SciPy
- **Plotting**: Matplotlib (embedded in Qt)
- **File I/O**: openpyxl (Excel), built-in csv

## Project Structure

```
Displacement_forecaster/
├── main.py                  # Application entry point
├── requirements.txt         # Python dependencies
├── README.md
├── PLAN.md
├── src/
│   ├── __init__.py
│   ├── app.py               # Main application window
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py        # CSV/Excel import logic
│   │   ├── models.py        # Data models (Well, ProductionRecord)
│   │   └── validation.py    # Input data validation
│   ├── forecasting/
│   │   ├── __init__.py
│   │   ├── base.py          # Abstract forecasting interface
│   │   ├── displacement.py  # Displacement characteristic methods
│   │   ├── dca.py           # Decline curve analysis (Arps)
│   │   └── fractional.py    # Fractional flow analysis
│   ├── ui/
│   │   ├── __init__.py
│   │   ├── main_window.py   # Main window layout
│   │   ├── data_panel.py    # Data loading and well selection panel
│   │   ├── method_panel.py  # Forecasting method selection panel
│   │   ├── plot_widget.py   # Matplotlib canvas widget
│   │   └── settings_dialog.py
│   └── export/
│       ├── __init__.py
│       └── exporter.py      # Export results to CSV/Excel/PNG
└── tests/
    ├── __init__.py
    ├── test_loader.py
    ├── test_displacement.py
    ├── test_dca.py
    └── test_fractional.py
```

## Getting Started

```bash
pip install -r requirements.txt
python main.py
```

## Input Data Format

The application accepts CSV (semicolon- or comma-delimited) and Excel files with Russian-language headers as exported from standard MER (monthly exploitation report) systems.

**Expected columns (Russian headers, auto-mapped on load):**

- `имя скважины` — well name
- `дата(дд.мм.гггг)` — date (DD.MM.YYYY)
- `пласт` — formation
- `характер работы` — work type (НЕФ = oil, НАГ = injection)
- `состояние` — well status (РАБ., ЛИК, КОНС, etc.)
- `способ эксплуатации` — exploitation method
- `причина простоя` — downtime reason
- `время работы, ч` — operating hours
- `время накопления, ч` — accumulation hours
- `время простоя, ч` — downtime hours
- `нефть, т` — monthly oil production (tonnes)
- `вода, т/Закачка, Водозабор, м3` — water / injection (t or m³)
- `газ, м3` — gas production (m³)
- `газ из ГШ, м3` — gas-cap gas (m³)
- `Конденсат, т` — condensate (tonnes)
- `доп.параметр` — additional parameter

Liquid and cumulative values are computed automatically.

## License

Internal use only.

## In-app help and tooltips

Version 1.0.3 includes Russian tooltips for the main panels, forecasting parameters,
scenario actions, analysis controls, graph navigation, and export buttons.
Detailed existing explanations are retained.

Open **Справка → Содержание… (F1)** for the offline guide. Its 20 chapters cover importing
and selecting wells, forecasting and trend editing, forecast scenarios, reservoir inputs,
adjusted production and its separate scenario system, annual cohorts/monthly production,
diagnostics, maps, dashboards, comparison, export, project files, themes, and updates.

In the main analysis dialogs, the **Справка** button or **F1** opens the relevant chapter.
In the main window, F1 follows the panel in focus. In help, **Ctrl+F** focuses the
title/body chapter search; **Esc** closes only help. Internal links navigate between
chapters without internet access. The guide is bundled in `releases\1.0.5\Forecaster.exe`.

### Additional settings (1.0.4)

- **Настройки → Показывать подсказки** enables/disables native control tooltips and
  plot-series hover labels immediately and persists the choice per user. It defaults to
  enabled; F1 help and accessibility descriptions remain available.
- **Настройки → Связаться с поддержкой…** opens the default mail client addressed to
  `support@advantage-en.com`, subject `Forecaster`, with a problem-description template
  and the application version. No email is sent silently.
- The current diagnostic log is `%LOCALAPPDATA%\Forecaster\update.log`; there is no
  general application log yet. If it exists, the app asks before attaching it.
  Standard `mailto:` has no portable attachment mechanism, so automatic log attachment
  uses a Windows Simple MAPI compose dialog where supported. Otherwise the app opens
  a normal mailto draft and explicitly shows the log path for manual attachment.
  No project/source production files are collected. Tests mock the mail client.

## Reservoir maps (1.0.5)

Database maps read reservoir-level welltops from `DW_WELL_COORDS`, not project-specific
`DW_PR_COORDS`. Production import does not require spatial tables. Open the main map or
map selection in adjusted production/distribution, choose **Источник / пласт**, and select
**Проект контуров** when more than one historical project exists. Nothing is selected
silently across multiple reservoirs/projects.

Contours come from `DW_PR_LINE.COORDS` (little-endian float64 XY pairs), partitioned by
`DW_PR_LINE_BIT.BIT_ORD / NCOUNT / BCLOSED`. Separate parts are not joined; corrupt lines
produce warnings without hiding valid welltops. Coordinates stay in their original planar
system. File coordinates are a separate source, not a name-based override of DB welltops.

Maps load in background workers with read-only SQLite connections and a bounded session
cache. **Обновить** invalidates the source cache; layer and label controls change visibility.
Contours-only maps are supported. Lasso selects only unambiguous wells available in the
calling list. Optional `.fcst` map context stores source/reservoir/project choices and
import name aliases, not geometry. Existing project files remain supported.

Opt-in checks against a real source database (read-only):

```powershell
$env:FORECASTER_TEST_SPATIAL_DB = (Resolve-Path .\KIN_BN_BUR.sqldb).Path
python -m unittest tests.test_spatial.RealSpatialDatabaseTests -v
```

## Windows releases and updates

Build on Windows using Python 3.14 with the dependencies from `requirements-dev.txt`.
The release command uses `python` from PATH; pass `-Python` to select another interpreter.
The historical `venv` directory may refer to a different machine; recreate it before using it.

```powershell
python -m pip install -r requirements-dev.txt
.\scripts\release.ps1 -Version 1.0.5 -NotesFile .\release-notes\1.0.5.txt
```

The command creates `releases\1.0.5\Forecaster.exe`, `install.ps1`, `install.cmd`,
`release.json`, and a `version.txt` snapshot. The root `releases\version.txt` contains
all release descriptions in descending version order. Version headings are
`## 1.0.0 | YYYY-MM-DD`, followed by plain-text descriptions.
Choose a new numeric `major.minor.patch` and notes file for every release.
The packaged version and Windows EXE metadata are stamped from `-Version`; source-mode
version comes from `app_version.json`. Do not change the `.fcst` format version for releases.

Double-click `install.cmd` to install without administrator privileges to
`%LOCALAPPDATA%\Programs\Forecaster`. Desktop and current-user Start menu shortcuts
point to the stable `Forecaster.exe` path. To install with PowerShell:

```powershell
.\releases\1.0.5\install.ps1
```

For development, use the local `releases` directory as the update folder:

```powershell
$env:FORECASTER_UPDATE_ROOT = Join-Path $PWD "releases"
python main.py
```

This environment override applies only to source mode. Source mode can test discovery,
release notes and the notification indicator, but never replaces Python or source files.
In the EXE, choose **Настройки → Папка обновлений…** to select the local folder for testing.
The setting persists for this Windows user; change it back before production use.
The production default is `M:\Library\MANUALS\Forecaster`; UNC paths are also accepted.

The **Обновить** button checks manually; background checks run after startup and hourly.
Its background becomes `#00AD87` when a newer complete release is found. Offline folders
do not block the UI or app exit. Automatic checks never install or display modal prompts.
Installing shows all notes since the current release. Save/Discard/Cancel and save failures
are respected. The app is not relaunched automatically: after installation a native
**Приложение обновлено** message confirms completion. Open it manually from the refreshed
Desktop or Start menu shortcut, then open your saved project if needed.

The update is copied and checksum-verified locally before shutdown. A bundled helper waits
for the app to exit, replaces the managed installation with rollback protection, and removes
the old EXE after successful installation. A portable/shared EXE is never deleted.
Failures are logged to `%LOCALAPPDATA%\Forecaster\update.log`; failed staging is retained
under `%LOCALAPPDATA%\Forecaster\Updates` for diagnosis and may be removed when no update is running.
Close other running Forecaster instances if Windows reports that the EXE is locked.

Checksums protect against corruption, not a malicious publisher. Only configure a trusted,
access-controlled release folder. Scripts request a process-scoped execution policy; corporate
PowerShell or antivirus restrictions still apply and may require IT assistance. No global
execution policy is changed.

The builder publishes via staging and a destination lock, then atomically replaces the root
changelog. Never overwrite an existing release or copy EXEs into visible version folders
while clients are checking them. To publish directly to an authorized shared destination,
pass `-OutputRoot` explicitly. A crash may leave `.publish.lock` or hidden staging files;
remove them only after verifying that no publisher is running. Generated release folders
and EXEs are ignored by Git.

### Validation

```powershell
python -m unittest discover -s tests -v
python -m compileall -q main.py src scripts tests
```

Qt tests run offscreen and isolate settings. Optional real-installer tests use only temporary
installation/shortcut locations:

```powershell
$env:FORECASTER_TEST_RELEASE = (Resolve-Path .\releases\1.0.5).Path
python -m unittest tests.test_windows_installer -v
```

For an end-to-end UI check, install an older local test release, publish a newer one to the
same local root, and check the green button, notes, save cancellation, update, completion
message, and refreshed Desktop/Start menu shortcuts.

### Themes and monthly vintage production (1.0.1)

Use **Настройки → Тема → Светлая / Тёмная / Системная** to change the appearance immediately.
The choice is saved per user. System mode follows Windows/Qt's reported color scheme and
reacts to changes. Dark mode uses grey figure/axes surfaces, light labels, matching legends,
and themed exports across all embedded plots. Semantic series colours remain distinguishable.
Buttons and panels use the corporate black/grey/white palette with `#00AD87` accents and
restrained elevation; the main side panels scroll on smaller screens.

The vintage dialog groups wells by their first positive production **year**, but plots
production at **monthly** resolution with month/year labels. The well-count mode remains
yearly. ISO dates from CSV and SQLite are now parsed year-first rather than reinterpreting
months as January days. Reopen existing projects to reload their source data with corrected
dates; rebuild saved forecasts if they were fitted against incorrectly parsed history.

The 1.0.1 release remains in `releases\1.0.1`; `releases\version.txt` retains the full history.

### Update completion and shortcuts (1.0.2)

Updates no longer attempt to launch the new app or reopen a project. After successful
installation and shortcut verification, the local helper shows **Приложение обновлено**.
Failed/cancelled updates never show this success message.

Every installation/update refreshes both current-user shortcuts: target EXE, working
directory, embedded icon, and version description. Old command-line arguments are cleared,
and Explorer is notified to refresh the links without clearing its global icon cache.

**One-time transition:** versions 1.0.0/1.0.1 embed their old updater helper and installer.
Close Forecaster and run `releases\1.0.2\install.cmd` once to pick up the new update behavior
and shortcut refresh logic. Updates initiated by 1.0.2 and later use notification-only
completion. Earlier release archives are intentionally unchanged.
