#!/usr/bin/python3
import sys
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from functions import read_json


argv = sys.argv[1:]
if len(argv) == 0:
    path = "data"
else:
    path = argv[0]

options = read_json("options.json")

########################################################################################################################
# Place cell figure setup
number_action_cells = options["num_acs"]
number_place_cells = options["num_pcs"]
pcs_per_row = int(np.sqrt(number_place_cells))

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5, 8))
# fig.canvas.set_window_title('Network Plots')

plot_rates = np.zeros((10, 10))
plot_intrinsic_es = np.zeros((10, 10))

im1 = ax1.imshow(plot_rates, cmap="YlOrRd", origin="lower", interpolation="nearest", vmin=0, vmax=100, animated=True)
ax1.title.set_text("Network Rates")
ax1.set_xticks(range(0, 10))
ax1.set_xticklabels(range(1, 11))
ax1.set_yticks(range(0, 10))
ax1.set_yticklabels(range(1, 11))
cbar = fig.colorbar(im1, ax=ax1)
cbar.set_label("Hz", rotation=0, labelpad=5)

im2 = ax2.imshow(plot_intrinsic_es, cmap="Blues", origin="lower", interpolation="nearest", vmin=0, vmax=4)
ax2.title.set_text("Intrinsic Plasticity")
ax2.set_xticks(range(0, 10))
ax2.set_xticklabels(range(1, 11))
ax2.set_yticks(range(0, 10))
ax2.set_yticklabels(range(1, 11))
cbar = fig.colorbar(im2, ax=ax2)
cbar.set_label("$\sigma$", rotation=0, labelpad=5)


def updatefig_live(*args):
    global plot_rates, plot_intrinsic_es
    try:
        rates = np.load(f"{path}/rates_data.npy", allow_pickle=True)
        # rates = np.load(f'{path}/spikes.npy', allow_pickle=True) * 100
        if np.size(rates) == number_place_cells:
            plot_rates = np.flip(np.reshape(rates, (pcs_per_row, pcs_per_row)), 0)
    except:
        pass
    try:
        intrinsic_es = np.load(f"{path}/intrinsic_e.npy", allow_pickle=True)
        if np.size(intrinsic_es) == number_place_cells:
            plot_intrinsic_es = np.flip(np.reshape(intrinsic_es, (10, 10)), 0)
    except:
        pass
    im1.set_array(plot_rates)
    im2.set_array(plot_intrinsic_es)
    return im1, im2


# plot_spikes = np.zeros((10, 10))

# fig_spikes, ax3 = plt.subplots(1, 1)
# im3 = ax3.imshow(plot_spikes, cmap="YlOrRd", origin="lower", interpolation="nearest", vmin=0, vmax=100, animated=True)
# ax3.title.set_text("Spikes")
# ax3.set_xticks(range(0, 10))
# ax3.set_xticklabels(range(1, 11))
# ax3.set_yticks(range(0, 10))
# ax3.set_yticklabels(range(1, 11))
# cbar = fig_spikes.colorbar(im3, ax=ax3)
# cbar.set_label("Hz", rotation=0, labelpad=5)


# def updatefig_spikes(*args):
#     global plot_spikes
#     try:
#         rates = np.load(f"{path}/rates_data.npy", allow_pickle=True)
#         spikes = np.load(f"{path}/spikes.npy", allow_pickle=True) * rates
#         if np.size(spikes) == 100:
#             plot_spikes = np.flip(np.reshape(spikes, (10, 10)), 0)
#     except:
#         pass
#     im3.set_array(plot_spikes)
#     return im3


fig_weights_arbitrary, ax_weights_arbitrary = plt.subplots(1, 1)
ax_weights_arbitrary.title.set_text("Weight vectors")
weights_arbitrary = np.zeros((number_action_cells, number_place_cells))
weight_vectors_x_components_arbitrary = np.zeros(number_place_cells)
weight_vectors_y_components_arbitrary = np.zeros(number_place_cells)
EE = np.sqrt(weight_vectors_x_components_arbitrary**2 + weight_vectors_y_components_arbitrary**2)
x_coords = np.arange(10) / 5 - 0.9
y_coords = np.flip(np.arange(10) / 5 - 0.9)
x, y = np.meshgrid(x_coords, y_coords)
im_weights_arbitrary = ax_weights_arbitrary.quiver(
    x, y, weight_vectors_x_components_arbitrary, weight_vectors_y_components_arbitrary, EE, scale=20, clim=(0, 4)
)
cbar = fig_weights_arbitrary.colorbar(im_weights_arbitrary, ax=ax_weights_arbitrary)


def updatefig_live_weights_arbitrary(*args):
    global weight_vectors_x_components_arbitrary
    global weight_vectors_y_components_arbitrary
    try:
        weight_vectors_x_components_arbitrary = np.zeros(number_place_cells)
        weight_vectors_y_components_arbitrary = np.zeros(number_place_cells)
        magnitudes = np.zeros(number_place_cells)
        weights_arbitrary = np.load(f"{path}/weights.npy", allow_pickle=True)
        if np.size(weights_arbitrary) == number_place_cells * number_action_cells:
            angles = np.radians(np.arange(0, 360, 360 // number_action_cells))
            for i in range(number_place_cells):
                for j in range(number_action_cells):
                    weight_vectors_x_components_arbitrary[i] += weights_arbitrary[j, i] * np.cos(angles[j])
                    weight_vectors_y_components_arbitrary[i] += weights_arbitrary[j, i] * np.sin(angles[j])
                # Compute magnitudes and normalise the vectors
                magnitudes[i] = np.sqrt(
                    weight_vectors_x_components_arbitrary[i] ** 2 + weight_vectors_y_components_arbitrary[i] ** 2
                )
                weight_vectors_x_components_arbitrary[i] = weight_vectors_x_components_arbitrary[i] / magnitudes[i]
                weight_vectors_y_components_arbitrary[i] = weight_vectors_y_components_arbitrary[i] / magnitudes[i]
    except:
        pass
    im_weights_arbitrary.set_UVC(
        weight_vectors_x_components_arbitrary, weight_vectors_y_components_arbitrary, magnitudes
    )
    im_weights_arbitrary.set_cmap("Blues")
    return im_weights_arbitrary


fig_elig_arbitrary, ax_elig_arbitrary = plt.subplots(1, 1)
ax_elig_arbitrary.title.set_text("Eligibility trace vectors")
elig_arbitrary = np.zeros((number_action_cells, number_place_cells))
elig_vectors_x_components_arbitrary = np.zeros(number_place_cells)
elig_vectors_y_components_arbitrary = np.zeros(number_place_cells)

x_coords = np.arange(10) / 5 - 0.9
y_coords = np.flip(np.arange(10) / 5 - 0.9)
x, y = np.meshgrid(x_coords, y_coords)
im_elig_arbitrary = ax_elig_arbitrary.quiver(
    x, y, elig_vectors_x_components_arbitrary, elig_vectors_y_components_arbitrary, EE, scale=20, clim=(0, 0.5)
)
cbar_elig = fig_elig_arbitrary.colorbar(im_elig_arbitrary, ax=ax_elig_arbitrary)


def updatefig_live_elig_arbitrary(*args):
    global elig_vectors_x_components_arbitrary
    global elig_vectors_y_components_arbitrary
    try:
        elig_vectors_x_components_arbitrary = np.zeros(number_place_cells)
        elig_vectors_y_components_arbitrary = np.zeros(number_place_cells)
        elig_magnitudes = np.zeros(number_place_cells)
        elig_arbitrary = np.load(f"{path}/eligibility_trace.npy", allow_pickle=True)
        if np.size(elig_arbitrary) == number_place_cells * number_action_cells:
            angles = np.radians(np.arange(0, 360, 360 // number_action_cells))
            for i in range(number_place_cells):
                for j in range(number_action_cells):
                    elig_vectors_x_components_arbitrary[i] += elig_arbitrary[j, i] * np.cos(angles[j])
                    elig_vectors_y_components_arbitrary[i] += elig_arbitrary[j, i] * np.sin(angles[j])
                # Compute magnitudes and normalise the vectors
                elig_magnitudes[i] = np.sqrt(
                    elig_vectors_x_components_arbitrary[i] ** 2 + elig_vectors_y_components_arbitrary[i] ** 2
                )
                elig_vectors_x_components_arbitrary[i] = elig_vectors_x_components_arbitrary[i] / elig_magnitudes[i]
                elig_vectors_y_components_arbitrary[i] = elig_vectors_y_components_arbitrary[i] / elig_magnitudes[i]
    except:
        pass
    im_elig_arbitrary.set_UVC(elig_vectors_x_components_arbitrary, elig_vectors_y_components_arbitrary, elig_magnitudes)
    return im_elig_arbitrary


# fig_raster, ax_raster = plt.subplots(1, 1, figsize=(10, 6))
# spike_times = []
# spike_neurons = []
# coordinates = [[], []]
# im_raster = ax_raster.scatter(spike_times * 100, spike_neurons, s=1, alpha=0.7)
# ax_raster.set_xlabel('Time (ms)')
# ax_raster.set_xticks(range(0,101, 5))
# ax_raster.set_yticks(range(1,101, 5))
# ax_raster.set_ylabel('Neuron Index')
# ax_raster.set_title("Poisson Neuron Raster Plot")
# ax_raster.grid(True, alpha=0.3)

# def updatefig_raster(*args):
# 	global spike_times, spike_neurons, coordinates
# 	try:
# 		spikes_raster = np.load(f'{path}/spikes_raster.npy', allow_pickle=True)
# 		spike_times, spike_neurons = spikes_raster[0], spikes_raster[1]
# 		im_raster = ax_raster.scatter(spike_times * 100, spike_neurons, s=1, alpha=0.7)
# 	except:
# 		pass
# 	return im_raster

try: 
    plot_live = options["plots"]
except KeyError: 
    plot_live = True

if plot_live:
    ani_live = animation.FuncAnimation(fig, updatefig_live, interval=10, blit=True, cache_frame_data=False)
    # ani_spikes = animation.FuncAnimation(fig_spikes, updatefig_spikes, interval=10, cache_frame_data=False)
    # ani_raster = animation.FuncAnimation(fig_raster, updatefig_raster, interval=10, cache_frame_data=False)
    ani_live_weights_arbitrary = animation.FuncAnimation(
        fig_weights_arbitrary, updatefig_live_weights_arbitrary, cache_frame_data=False
    )
    ani_live_elig_arbitrary = animation.FuncAnimation(
        fig_elig_arbitrary, updatefig_live_elig_arbitrary, cache_frame_data=False
    )

    plt.show()
