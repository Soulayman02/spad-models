import numpy as np
import matplotlib.pyplot as plt

# Figure 3: detection efficiency (PDE) vs excess bias
V_ex = np.linspace(0, 15, 300)           # volts
P_t = 1 - np.exp(-V_ex / 4.5)            # avalanche triggering probability

plt.figure()
plt.plot(V_ex, 100 * P_t, "k--", label="trigger probability")
plt.plot(V_ex, 100 * 0.55 * P_t, label="thin SPAD, 550 nm")
plt.plot(V_ex, 100 * 0.65 * P_t, label="thick SPAD, 800 nm")
plt.xlabel("Excess bias (V)")
plt.ylabel("Probability (%)")
plt.legend()
plt.savefig("pde.png", dpi=200)

# Figure 7: dark count rate (DCR) vs temperature
k = 8.617e-5                             # Boltzmann constant (eV/K)
T = np.linspace(210, 320, 300)           # kelvin

def thermal(T):
    return T**1.5 * np.exp(-0.56 / (k * T))

dcr_th = 3e3 * thermal(T) / thermal(300) # 3000 cps at 300 K
dcr_tun = np.full_like(T, 20)            # tunnelling floor

plt.figure()
plt.semilogy(1000 / T, dcr_th, label="thermal")
plt.semilogy(1000 / T, dcr_tun, label="tunnelling")
plt.semilogy(1000 / T, dcr_th + dcr_tun, "k", label="total")
plt.xlabel("1000 / T (1/K)")
plt.ylabel("Dark count rate (cps)")
plt.legend()
plt.savefig("dcr.png", dpi=200)

# Figure 12: BB84 quantum bit error rate (QBER) vs fibre length
L = np.linspace(0, 160, 300)             # km
eta, mu, e_opt = 0.10, 0.5, 0.01
T_ch = 10 ** (-0.2 * L / 10)             # fibre loss 0.2 dB/km
p_sig = mu * T_ch * eta

plt.figure()
for p_dc in (1e-6, 1e-5, 1e-4):          # dark counts per gate
    qber = (e_opt * p_sig + p_dc) / (p_sig + 2 * p_dc)
    plt.plot(L, 100 * qber, label=f"p_dc = {p_dc:.0e}")
plt.axhline(11, color="k", linestyle="--", label="11% limit")
plt.ylim(0, 30)
plt.xlabel("Fibre length (km)")
plt.ylabel("QBER (%)")
plt.legend()
plt.savefig("qber.png", dpi=200)

# Figure 10: dead time (the detector is blind for tau_d after each click)
tau_d = 50e-9                             # seconds
n = np.logspace(4, 8.5, 300)              # true event rate (counts/s)

plt.figure()
plt.loglog(n, n, ":", label="ideal")
plt.loglog(n, n / (1 + n * tau_d), label="non-paralysable")
plt.loglog(n, n * np.exp(-n * tau_d), label="paralysable")
plt.ylim(1e4, 1e8)
plt.xlabel("True rate (cps)")
plt.ylabel("Measured rate (cps)")
plt.legend()
plt.savefig("dead_time.png", dpi=200)

# Figure 13: Hong-Ou-Mandel dip
tau_c = 90                                # coherence time (fs)
delay = np.linspace(-300, 300, 500)

plt.figure()
for V in (0.95, 0.70):                    # visibility
    plt.plot(delay, 0.5 * (1 - V * np.exp(-(delay / tau_c) ** 2)), label=f"V = {V}")
plt.xlabel("Relative delay (fs)")
plt.ylabel("Coincidence probability")
plt.legend()
plt.savefig("hom_dip.png", dpi=200)
plt.show()
