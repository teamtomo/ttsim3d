# Changelog

## [Unreleased]

### Added

- `"matched"` option for `dose_filter_modify_signal`: instead of the Grant & Grigorieff filter, the template takes a radial envelope read from a file, set by the new `SimulatorConfig` field `envelope_filepath` and the `ttsim3d-cli` option `--envelope-filepath`. The file is CSV with `#` comment lines and the header `frequency,envelope` (frequency in 1/A, strictly increasing from 0; non-negative envelope), evaluated by linear interpolation at each voxel's spatial frequency. RIPPLE writes the matched template envelope of a frame-weighted sum in this format, but any radial curve works.
- `ttsim3d-refilter` program and `ttsim3d.envelope` module to read such a file and apply it to a map simulated without dose weighting.

## [v0.4.0] -- 17 June 2025

### Modified

- Renamed parameter `gpu_ids` in function `simulate3d` to `device`
- Device selection now defaults to `"cpu"` with GPUs selectable via integer or string (e.g. `0` or `"cuda:2"`)
- Connect CLI device selection into the program
- Connect atom batch size parameter in CLI to simulation program

### Fixed

- Fixes bug where pixel size was not being passed down to function simulating the dose weighting filter

## [v0.3.0-v0.3.2] -- 16 May 2025

## [v0.2.1] -- 19 January 2025

### Added

- `Simulator` and `SimulatorConfig` pydantic classes for parsing inputs and running simulations.
- Easy to use command line program `ttsim3d-cli` for basic simulations.
- Basic documentation and unit tests across the repository.

### Modified

- `ttsim3d.simulate3d.simulate3d` accepts different arguments than before.

### Fixed

- Minor bug fixes related to parsing input files.