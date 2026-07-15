import numpy as np
from numba import njit

@njit(cache=True)
def gcc_phat_numba(sig, refsig, fs=1.0, max_tau=None, interp=16):
    """
    Numba-optimized GCC-PHAT for time delay estimation.

    Parameters:
        sig (np.ndarray): Signal from mic 1 (float64)
        refsig (np.ndarray): Signal from mic 2 (float64)
        fs (float): Sampling frequency in Hz
        max_tau (float): Maximum expected delay (seconds)
        interp (int): Interpolation factor

    Returns:
        tau (float): Estimated delay in seconds
        cc (np.ndarray): Cross-correlation array
    """
    n = sig.shape[0] + refsig.shape[0]

    # FFT
    SIG = np.fft.rfft(sig, n)
    REFSIG = np.fft.rfft(refsig, n)

    # Cross-power spectrum
    R = SIG * np.conj(REFSIG)

    # PHAT weighting
    denom = np.abs(R)
    for i in range(denom.shape[0]):
        if denom[i] < 1e-10:
            denom[i] = 1e-10
    R /= denom

    # Inverse FFT with interpolation
    cc = np.fft.irfft(R, n=interp * n)

    # Limit search range
    max_shift = interp * n // 2
    if max_tau is not None:
        max_shift = min(int(interp * fs * max_tau), max_shift)

    # Rearrange for peak search
    cc = np.concatenate((cc[-max_shift:], cc[:max_shift + 1]))

    # Find peak
    shift = np.argmax(cc) - max_shift
    tau = shift / float(interp * fs)

    return tau, cc


if __name__ == "__main__":
    fs = 16000
    delay_sec = 0.0025
    samples_delay = int(delay_sec * fs)

    # Test signals
    t = np.linspace(0, 1, fs, endpoint=False)
    refsig = np.sin(2 * np.pi * 440 * t).astype(np.float64)
    sig = np.concatenate((np.zeros(samples_delay), refsig[:-samples_delay]))

    # First call compiles the function
    tau_est, cc = gcc_phat_numba(sig, refsig, fs=fs, max_tau=0.01)
    print(f"True delay: {delay_sec:.6f} s, Estimated delay: {tau_est:.6f} s")
