# Chua fractal visualizations (canonical model)

This folder contains scripts to generate various visualizations discussed in the overview:

Files
- canonical_chua.py: Dimensionless Chua model, RK4 integrator, Jacobian/FTLE helpers.
- phase_space_plot.py: 3D attractor and 2D projections.
- poincare_section.py: Poincaré section at y=0 (dy/dt<0).
- escape_time_plot.py: Escape-time (transient chaos) map on (x0,y0), z0=0.
- basin_of_attraction.py: Illustrative basin plot for a multistable setup.
- ftle_field.py: FTLE field via finite-difference Jacobian.
- recurrence_analysis.py: Recurrence Plot from simulated (or CSV) time series.
- bifurcation_diagram.py: Bifurcation diagram via parameter sweep and Poincaré crossings.

Outputs are saved under outputs/.

Usage
- python chua_fractals/phase_space_plot.py
- python chua_fractals/poincare_section.py
- python chua_fractals/escape_time_plot.py
- python chua_fractals/basin_of_attraction.py
- python chua_fractals/ftle_field.py
- python chua_fractals/recurrence_analysis.py  # or pass a CSV path in code
- python chua_fractals/bifurcation_diagram.py   # default alpha-sweep; edit file to change parameter

Notes
- FTLE via finite-difference Jacobian is expensive; start with small grids.
- Basin multistability parameters are illustrative; adjust to find coexisting attractors.
- For experimental data, adapt recurrence_analysis.py to load your CSV.
- Bifurcation diagram: increase T_total and n_params for cleaner structure; try sweeping alpha, m0, or m1.
