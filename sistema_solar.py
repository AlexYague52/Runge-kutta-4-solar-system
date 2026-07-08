import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.animation import FuncAnimation

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
G   = 6.67430e-11        # m^3 kg^-1 s^-2  (CODATA)
AU  = 1.495978707e11     # m
DAY = 86400.0            # s
YEAR = 365.25 * DAY      # s

# ----------------------------------------------------------------------
# Physics
# ----------------------------------------------------------------------
def getAcc(pos, mass, G, softening):

    x = pos[:, 0:1]; y = pos[:, 1:2]; z = pos[:, 2:3]
    dx = x.T - x; dy = y.T - y; dz = z.T - z

    inv_r3 = dx**2 + dy**2 + dz**2 + softening**2
    inv_r3[inv_r3 > 0] **= -1.5

    ax = G * (dx * inv_r3) @ mass
    ay = G * (dy * inv_r3) @ mass
    az = G * (dz * inv_r3) @ mass
    return np.hstack((ax, ay, az))


def getEnergy(pos, vel, mass, G):

    KE = 0.5 * np.sum(mass * vel**2)

    x = pos[:, 0:1]; y = pos[:, 1:2]; z = pos[:, 2:3]
    dx = x.T - x; dy = y.T - y; dz = z.T - z

    inv_r = np.sqrt(dx**2 + dy**2 + dz**2)
    inv_r[inv_r > 0] = 1.0 / inv_r[inv_r > 0]

    # triu(...,1): pairs i<j, avoids self-interaction and double counting
    PE = G * np.sum(np.triu(-(mass * mass.T) * inv_r, 1))
    return KE, PE


def step_rk4(pos, vel, mass, G, softening, dt):

    v1 = vel
    a1 = getAcc(pos, mass, G, softening)
    v2 = vel + a1 * 0.5 * dt
    a2 = getAcc(pos + v1 * 0.5 * dt, mass, G, softening)
    v3 = vel + a2 * 0.5 * dt
    a3 = getAcc(pos + v2 * 0.5 * dt, mass, G, softening)
    v4 = vel + a3 * dt
    a4 = getAcc(pos + v3 * dt, mass, G, softening)

    pos = pos + (v1 + 2*v2 + 2*v3 + v4) / 6 * dt
    vel = vel + (a1 + 2*a2 + 2*a3 + a4) / 6 * dt
    return pos, vel


# ----------------------------------------------------------------------
# Bodies: name, mass[kg], position[m], velocity[m/s], color, size(px)
# ----------------------------------------------------------------------
bodies = [
    ("Sol",     1.98900e30, ( 0.000000000000000e+00,  0.000000000000000e+00,  0.000000000000000e+00),
                             ( 0.000000000000000e+00,  0.000000000000000e+00,  0.000000000000000e+00), '#FDB813', 18),
    ("Mercurio",3.28500e23, ( 2.842304509421514e+10,  3.710674021744402e+10,  4.251273694502022e+08),
                             (-4.834963306154383e+04,  3.161698328675050e+04,  7.018658369082933e+03), '#9c9c9c',  4),
    ("Venus",   4.86700e24, (-4.238497311924262e+10,  9.873375473268321e+10,  3.800912826857865e+09),
                             (-3.229895737482928e+04, -1.401099089859039e+04,  1.671467762221588e+03), '#d9a066',  7),
    ("Tierra",  5.97220e24, (-5.378571206556441e+10,  1.369401475723377e+11, -6.324064581148326e+06),
                             (-2.820307295410070e+04, -1.101089113379665e+04, -3.689507795421321e-01), '#3a7bd5',  7),
    ("Marte",   6.39000e23, (-1.091770982314616e+11, -1.998661512947491e+11, -1.510633880590543e+09),
                             ( 2.217368672670165e+04, -9.536958387330307e+03, -7.437905380123668e+02), '#c1440e',  5),
    ("Júpiter", 1.89800e27, ( 7.010591612941561e+11, -2.562408587770261e+11, -1.462067748756948e+10),
                             ( 4.336105057835915e+03,  1.290059401179135e+04, -1.504733427361815e+02), '#d8a367', 13),
    ("Saturno", 5.68300e26, ( 1.047227911104596e+12, -1.050696727796965e+12, -2.340849618996781e+10),
                             ( 6.309274298532146e+03,  6.809939016514629e+03, -3.688206148070337e+02), '#e3c88b', 11),
    ("Urano",   8.68100e25, ( 2.149381695796560e+12,  2.020818210358844e+12, -2.034786308166170e+10),
                             (-4.711271012813952e+03,  4.656964429983115e+03,  7.801784767851205e+01), '#8fd8d8',  9),
    ("Neptuno", 1.02400e26, ( 4.433747987845223e+12, -6.067872312485595e+11, -8.969109176198584e+10),
                             ( 7.055088936970043e+02,  5.432061248497851e+03, -1.273660857410825e+02), '#3f6fd8',  9),
    ("Luna",    7.34200e22, (-5.350749312907886e+10,  1.372314147065188e+11, -1.508803220959008e+07),
                             (-2.888115136920945e+04, -1.032019433764479e+04,  8.351774030580650e+01), '#cccccc',  3),
]

names  = [b[0] for b in bodies]
mass   = np.array([[b[1]] for b in bodies], dtype=float)   # (N,1)
pos    = np.array([b[2] for b in bodies], dtype=float)     # (N,3)
vel    = np.array([b[3] for b in bodies], dtype=float)     # (N,3)
colors = [b[4] for b in bodies]
sizes  = [b[5] for b in bodies]
N      = len(bodies)

# Center of mass frame
vel -= (mass * vel).sum(axis=0) / mass.sum()
pos -= (mass * pos).sum(axis=0) / mass.sum()

# ----------------------------------------------------------------------
# Simulation parameters
# ----------------------------------------------------------------------
tEnd      = 2.0 * YEAR
dt        = DAY
softening = 1e-4  # avoid small-distance divergence
Nt        = int(tEnd / dt)

# ----------------------------------------------------------------------
# Integration
# ----------------------------------------------------------------------
pos_save = np.zeros((N, 3, Nt + 1)); pos_save[:, :, 0] = pos
KE_save  = np.zeros(Nt + 1)
PE_save  = np.zeros(Nt + 1)
KE_save[0], PE_save[0] = getEnergy(pos, vel, mass, G)

for i in range(Nt):
    pos, vel = step_rk4(pos, vel, mass, G, softening, dt)
    pos_save[:, :, i + 1] = pos
    KE_save[i + 1], PE_save[i + 1] = getEnergy(pos, vel, mass, G)

E = KE_save + PE_save
t = np.arange(Nt + 1) * dt

# ----------------------------------------------------------------------
# Diagnostic: energy conservation
# ----------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(t / YEAR, np.abs((E - E[0]) / E[0]))
ax.set_xlabel('Tiempo (años)', fontsize=14)
ax.set_ylabel(r'$|(E-E_0)/E_0|$', fontsize=14)
ax.set_title(f'Conservación de energía  ·  RK4, dt = {dt/DAY:.0f} d', fontsize=14)
ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.1E'))
ax.tick_params(labelsize=12)
fig.tight_layout()
fig.savefig('energia.png', dpi=130)
print(f"Error relativo de energía (máx): {np.abs((E - E[0]) / E[0]).max():.3e}")

# ----------------------------------------------------------------------
# Animation
# ----------------------------------------------------------------------
VIEW_AU     = 2.0     # half-width of the window in AU (2≈inner planets, 32≈whole system)
STEP_FRAMES = 4       # temporal subsampling (steps per frame)
TRAIL       = 120     # number of trail frames

frames_idx = np.arange(0, Nt + 1, STEP_FRAMES)

plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(9, 9))
ax.set_xlim(-VIEW_AU, VIEW_AU)
ax.set_ylim(-VIEW_AU, VIEW_AU)
ax.set_aspect('equal')
ax.set_xlabel('x (UA)', fontsize=13)
ax.set_ylabel('y (UA)', fontsize=13)

heads, trails = [], []
for i in range(N):
    trail, = ax.plot([], [], '-', color=colors[i], lw=0.9, alpha=0.5)
    head,  = ax.plot([], [], 'o', color=colors[i], ms=sizes[i],
                     label=names[i], mec='none')
    trails.append(trail); heads.append(head)

ax.legend(loc='upper right', fontsize=9, framealpha=0.2, ncol=2)
title = ax.set_title('', fontsize=13)

def update(f):
    n  = frames_idx[f]
    lo = max(0, n - TRAIL * STEP_FRAMES)
    for i in range(N):
        trails[i].set_data(pos_save[i, 0, lo:n+1] / AU,
                           pos_save[i, 1, lo:n+1] / AU)
        heads[i].set_data([pos_save[i, 0, n] / AU],
                          [pos_save[i, 1, n] / AU])
    title.set_text(f't = {n * dt / YEAR:.2f} años')
    return trails + heads + [title]

anim = FuncAnimation(fig, update, frames=len(frames_idx),
                     interval=30, blit=True)
anim.save('sistema_solar.gif', writer='pillow', fps=30, dpi=90)
print("Done!")
