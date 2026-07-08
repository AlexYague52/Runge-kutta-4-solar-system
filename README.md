# Solar System N-Body Simulator

A Newtonian *N*-body simulation of the Solar System (Sun, eight planets and the
Moon) integrated with a fourth-order Runge–Kutta scheme. The initial state is
taken from JPL Horizons ephemerides, and the code ships with two diagnostics:
an energy-conservation check that validates the integrator, and an animation of
the orbits.

![Solar System animation](sistema_solar.gif)

---

## Overview

This project was written as an academic exercise in computational physics /
numerical methods. The goal is not a production ephemeris code but a clean,
self-contained demonstration of:

- solving a coupled system of ODEs (gravitational *N*-body problem) with an
  explicit RK4 integrator,
- writing the force and energy evaluations as **vectorized** $O(N^2)$ NumPy
  operations instead of nested Python loops,
- **validating** a numerical integrator by monitoring a conserved quantity
  (total mechanical energy),
- visualizing the result as an animation.

Everything lives in a single script (`sistema_solar.py`) with no dependencies
beyond NumPy and Matplotlib.

---

## Physics model

Each body $i$ feels the gravitational pull of every other body $j$. Its
acceleration is

$$
\mathbf{a}_i = G \sum_{j \neq i} m_j \,
\frac{\mathbf{r}_j - \mathbf{r}_i}{\left(\lVert \mathbf{r}_j - \mathbf{r}_i \rVert^2 + \varepsilon^2\right)^{3/2}},
$$

where $G$ is the gravitational constant and $\varepsilon$ is a small
**softening** length that regularizes the force at vanishing separations
(irrelevant here, since no close encounters occur, but it keeps the code robust).

The total mechanical energy, used as the conservation diagnostic, is

$$
E = \underbrace{\tfrac{1}{2}\sum_i m_i \lVert \mathbf{v}_i \rVert^2}_{\text{kinetic}}
\;-\; \underbrace{G \sum_{i < j} \frac{m_i m_j}{\lVert \mathbf{r}_i - \mathbf{r}_j \rVert}}_{\text{potential}}.
$$

The potential sum runs over unordered pairs $i < j$ (implemented with
`np.triu(..., 1)`), which avoids both self-interaction and double counting.

---

## Numerical method

The state $(\mathbf{r}, \mathbf{v})$ evolves under

$$
\frac{d\mathbf{r}}{dt} = \mathbf{v}, \qquad
\frac{d\mathbf{v}}{dt} = \mathbf{a}(\mathbf{r}),
$$

integrated with the classic **fourth-order Runge–Kutta** method (four force
evaluations per step, global error $O(\Delta t^4)$).

Two preprocessing steps improve the setup:

- **Center-of-mass frame.** The net momentum and center of mass are subtracted
  from the initial conditions, so the barycenter stays fixed instead of drifting
  across the frame.
- **Softened gravity.** A small $\varepsilon$ prevents division by zero without
  affecting the dynamics at planetary separations.

---

## Energy conservation

Total energy is recomputed at every step and reported as the relative drift
$|(E - E_0)/E_0|$. Over a 2-year integration at $\Delta t = 1\ \text{day}$ the
drift stays at the level of $\sim 10^{-8}$, consistent with a well-behaved RK4
scheme; the staircase pattern is floating-point accumulation, not physical drift.

![Energy conservation](energia.png)

---

## Repository structure

```
.
├── sistema_solar.py     # simulation, diagnostics and animation
├── sistema_solar.gif    # generated orbit animation
├── energia.png          # generated energy-conservation plot
└── README.md
```

---

## Requirements

- Python 3.9+
- NumPy
- Matplotlib
- Pillow (used by Matplotlib to write the GIF)

```bash
pip install numpy matplotlib pillow
```

## Usage

```bash
python sistema_solar.py
```

Running the script integrates the system, prints the maximum relative energy
error to the console, and writes `energia.png` and `sistema_solar.gif`.

Key parameters (top of the script):

| Parameter     | Meaning                                   | Default                |
|---------------|-------------------------------------------|------------------------|
| `tEnd`        | Total simulated time                      | `2.0 * YEAR`           |
| `dt`          | Integration time step                     | `DAY` (1 day)          |
| `softening`   | Force-softening length                    | `1e-4`                 |
| `VIEW_AU`     | Half-width of the animation window (AU)   | `2.0` (inner planets)  |
| `STEP_FRAMES` | Time subsampling for the animation        | `4`                    |
| `TRAIL`       | Number of trailing frames per body        | `120`                  |

To view the whole system (out to Neptune) instead of just the inner planets, set
`VIEW_AU` to about `32`.

---

## Initial conditions

Positions and velocities are barycentric state vectors from
[JPL Horizons](https://ssd.jpl.nasa.gov/horizons/) for a single epoch, in SI
units (meters and meters per second). Masses are in kilograms. Bodies are defined
in a single data table, so adding another object (e.g. an asteroid) is a one-line
change.

---

## Possible extensions

- Symplectic integrator (e.g. velocity-Verlet / leapfrog) for bounded energy
  error over long integrations, at the cost of RK4's higher order.
- Adaptive time stepping for eccentric orbits or close encounters.
- 3D rendering, or a proper Earth–Moon inset (the lunar orbit is stiff at a
  1-day step).
- Barnes–Hut / FMM to scale beyond the $O(N^2)$ direct summation.

---

## References

- L. F. Shampine, *Numerical Solution of Ordinary Differential Equations*.
- JPL Horizons System, NASA/JPL — <https://ssd.jpl.nasa.gov/horizons/>.

---

## Author

**Alejandro Domingo Yagüe Moreno** — [@AlexYague52](https://github.com/AlexYague52)

Released under the MIT License. Feel free to reuse and adapt.
