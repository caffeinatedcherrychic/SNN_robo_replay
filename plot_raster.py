import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

path = "data"

# spikes_raster = np.load(f'{path}/spikes_raster.npy', allow_pickle=True)
spike_times, spike_neurons = [], []

fig, ax = plt.subplots(1, 1, figsize=(10, 6))
im_raster = ax.scatter(spike_times * 100, spike_neurons, s=1, alpha=0.7)
# ax.set_ylim(0, 99)
ax.title.set_text("Poisson Neuron Raster Plot")
ax.grid(True, alpha=0.3)
# plt.savefig("poisson_raster_plot.png")
fig_raster = plt.gcf()


def updatefig_raster(*args):
    global spike_times, spike_neurons
    try:
        spikes_raster = np.load(f"{path}/spikes_raster.npy", allow_pickle=True)
        spike_times, spike_neurons = spikes_raster[0], spikes_raster[1]
        ax.clear()
        im_raster = ax.scatter(spike_times * 100, spike_neurons, s=1, alpha=0.7)
        return im_raster
    except:
        pass


ani_spikes = animation.FuncAnimation(fig_raster, updatefig_raster, interval=10, cache_frame_data=False)
plt.show()
