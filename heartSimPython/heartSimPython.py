import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# grid size
N = 50
D = 1.0        # diffusion rate (how fast signal spreads)
dt = 0.1       # time step
steps = 1000    # number of simulation steps

# initialize grids
v = np.zeros((N, N))
w = np.zeros((N, N))

# A normal "pacemaker" stimulus
v[:, 0:5] = 1.0

# Arrythmia stimulus
arr_time = 50          # time step to introduce arrhythmia (must be mid-wave)
arr_size = 20           # size of the arrhythmia stimulus
arr_applied = False     # flag to check if arrhythmia stimulus has been applied (only fires once)

def laplacian(Z):
    # approximates how much each cell differs from its neighbors
    return (
        np.roll(Z, 1, axis=0) + np.roll(Z, -1, axis=0) +
        np.roll(Z, 1, axis=1) + np.roll(Z, -1, axis=1) - 4*Z
    )

frames = []
ecg_signal = []

for step in range(steps):
    if step == arr_time and not arr_applied:
        v[N//2:, 0:N//2] = 1.0
        arr_applied = True  # ensure arrhythmia stimulus is only applied once
    
    lap = laplacian(v)
    dv = v - (v**3)/3 - w + D * lap
    dw = 0.08 * (v + 0.7 - 0.8*w)
    v += dt * dv
    w += dt * dw

    ecg_signal.append(np.sum(v))

    if step % 5 == 0:
        frames.append(v.copy())

# animate the result
fig, ax = plt.subplots()
im = ax.imshow(frames[0], cmap='hot', vmin=-1, vmax=1)

def update(i):
    im.set_array(frames[i])
    return [im]

ani = animation.FuncAnimation(fig, update, frames=len(frames), interval=50)
plt.title("Digital Heart Tissue — Electrical Wave Propagation with Arrhythmia")
plt.show()

# plot the ECG signal
time_axis = np.arange(steps) * dt

plt.figure(figsize=(10, 4))
plt.plot(time_axis, ecg_signal)
plt.xlabel("Time")
plt.ylabel("Summed Voltage (pseudo-ECG)")
plt.title("Synthetic ECG Signal")
plt.axvline(x=arr_time*dt, color='r', linestyle='--', label='S2 stimulus')
plt.legend()
plt.show()