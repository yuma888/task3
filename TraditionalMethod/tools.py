import numpy as np

def dbm_to_watt(p_dbm):
    p_dbm = np.asarray(p_dbm, dtype=np.float64)
    return 10 ** ((p_dbm - 30.0) / 10.0)


def watt_to_dbm(p_w):
    p_w = np.maximum(np.asarray(p_w, dtype=np.float64), 1e-12)
    return 10.0 * np.log10(p_w) + 30.0


def unit_modulus(z):
    return z / (np.abs(z) + 1e-12)


def angle_project(theta_complex):
    return np.exp(1j * np.angle(theta_complex))


def mix_phase(theta_old, theta_new, alpha):
    ang_old = np.angle(theta_old)
    ang_new = np.angle(theta_new)
    # wrap to shortest direction
    d = np.angle(np.exp(1j * (ang_new - ang_old)))
    ang = ang_old + alpha * d
    return np.exp(1j * ang)