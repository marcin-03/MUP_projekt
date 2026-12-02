import numpy as np
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from PyMPDATA import Options, ScalarField, VectorField, Solver, Stepper
from PyMPDATA.boundary_conditions import Constant, Extrapolated

k = np.array([2.0, 2.1])
u = 0.35
D_M = 4e-5
sigma0 = 5e-3
x0 = 0.05
R_target = 1.5
R_plots = (0.5, 1.0, 1.5)
CFL = 0.7
dx = 1e-3
dL = 0.1
L_max = 10.0

u_i = u / (1 + k)
D_i = D_M / (1 + k)
dt = CFL * dx / u_i[0]

L = np.round(np.arange(1, int(round(L_max / dL)) + 1) * dL, 10)
j_det = np.rint((x0 + L) / dx).astype(int)

t_end = L_max / u_i[1] + 6 * np.sqrt(sigma0**2 + 2 * D_i[1] * L_max / u_i[1]) / u_i[1]
nsteps = int(np.ceil(t_end / dt))
t = np.arange(nsteps + 1) * dt

x_end = x0 + u_i[0] * t_end + 6 * np.sqrt(sigma0**2 + 2 * D_i[0] * t_end) + 10 * dx
nx = int(np.ceil(x_end / dx))
x = np.arange(nx) * dx

def analytical(x, t, i):
    s = np.sqrt(sigma0**2 + 2 * D_i[i] * t)
    return np.exp(-(x - x0 - u_i[i] * t) ** 2 / (2 * s**2)) / (np.sqrt(2 * np.pi) * s)

def R_gauss(L):
    t_r = np.outer(L, 1 / u_i)
    sigma_t = np.sqrt(sigma0**2 + 2 * D_i * t_r) / u_i
    return (t_r[:, 1] - t_r[:, 0]) / (2 * sigma_t.sum(axis=1))

def L_min_closed_form(R=R_target):
    return (2 * D_M / u) * (2 * R * (2 + k[0] + k[1]) / (k[1] - k[0])) ** 2

def L_min_from_curve(L, R):
    if R.max() < R_target:
        return np.nan
    return np.interp(R_target, R, L)

def moments(signal):
    m0 = signal.sum(axis=0)
    t_mean = t @ signal / m0
    sigma_t = np.sqrt((t**2) @ signal / m0 - t_mean**2)
    return t_mean, sigma_t

def run_analytical(i):
    return analytical(x[j_det], t[:, None], i)

def run_upwind(i):
    C = u_i[i] * dt / dx
    mu = D_i[i] * dt / dx**2
    c = np.zeros(nx + 2)
    c[1:-1] = analytical(x, 0.0, i)
    signal = np.empty((nsteps + 1, L.size))
    signal[0] = c[1 + j_det]
    for n in tqdm(range(nsteps), desc=f"upwind {i}"):
        c[1:-1] += -C * (c[1:-1] - c[:-2]) + mu * (c[2:] - 2 * c[1:-1] + c[:-2])
        signal[n + 1] = c[1 + j_det]
    return signal

def run_mpdata(i):
    C = u_i[i] * dt / dx
    mu = D_i[i] * dt / dx**2
    options = Options(n_iters=2, non_zero_mu_coeff=True)
    advectee = ScalarField(
        data=analytical(x, 0.0, i), halo=options.n_halo,
        boundary_conditions=(Constant(0.0),))
    advector = VectorField(
        data=(np.full(nx + 1, C),), halo=options.n_halo,
        boundary_conditions=(Extrapolated(),))
    solver = Solver(stepper=Stepper(options=options, n_dims=1),
                    advectee=advectee, advector=advector)
    signal = np.empty((nsteps + 1, L.size))
    signal[0] = solver.advectee.get()[j_det]
    for n in tqdm(range(nsteps), desc=f"mpdata {i}"):
        solver.advance(n_steps=1, mu_coeff=(mu,))
        signal[n + 1] = solver.advectee.get()[j_det]
    return signal

methods = {"analytical": run_analytical, "upwind": run_upwind, "mpdata": run_mpdata}
signals = {}
R = {}
for name, run in methods.items():
    signals[name] = [run(0), run(1)]
    t_A, s_A = moments(signals[name][0])
    t_B, s_B = moments(signals[name][1])
    R[name] = (t_B - t_A) / (2 * (s_A + s_B))

L_fine = np.linspace(dL, L_max, 2000)
L_min = {
    "analytical": L_min_from_curve(L_fine, R_gauss(L_fine)),
    "upwind": L_min_from_curve(L, R["upwind"]),
    "mpdata": L_min_from_curve(L, R["mpdata"]),
}
print(f"L_min (sigma0 = 0) = {L_min_closed_form():.2f} m")
for name, value in L_min.items():
    print(f"L_min ({name}) = {value:.2f} m")

t_A, s_A = moments(signals["analytical"][0])
t_B, s_B = moments(signals["analytical"][1])
keep = [np.argmin(np.abs(R_gauss(L) - r)) for r in R_plots]

plt.figure(figsize=(15, 4))
for n, j in enumerate(keep):
    plt.subplot(1, 3, n + 1)
    plt.plot(t, signals["analytical"][0][:, j] + signals["analytical"][1][:, j], "k--", label=f"analytical, R={R['analytical'][j]:.2f}")
    plt.plot(t, signals["upwind"][0][:, j] + signals["upwind"][1][:, j], "C0-", label=f"upwind, R={R['upwind'][j]:.2f}")
    plt.plot(t, signals["mpdata"][0][:, j] + signals["mpdata"][1][:, j], "C3-", label=f"mpdata, R={R['mpdata'][j]:.2f}")
    plt.xlim(t_A[j] - 6 * s_A[j] - 1, t_B[j] + 6 * s_B[j] + 1)
    plt.title(f"L = {L[j]:.1f} m")
    plt.xlabel(r"$t$ [s]")
    plt.ylabel(r"$c(L,t)$ [$A+B$]")
    plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(L_fine, R_gauss(L_fine), "k--", label=f"analytical: L_min = {L_min['analytical']:.1f} m")
plt.plot(L, R["upwind"], "C0-", label=f"upwind, L_min = {L_min['upwind']:.1f} m")
plt.plot(L, R["mpdata"], "C3-", label=f"mpdata, L_min = {L_min['mpdata']:.1f} m")
plt.axhline(R_target, color="gray", lw=0.8)
plt.xlabel(r"$L$ [m]")
plt.ylabel(r"$R$")
plt.legend()
plt.tight_layout()
plt.show()