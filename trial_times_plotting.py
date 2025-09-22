import numpy as np
import matplotlib.pyplot as plt
import csv
import functions as f

# etas = f.get_eta()
# tau_es = f.get_tau_e()
num_trials = f.get_num_trials()
time_max = 120

random_samples = [(5, 0.01), (1, 1), (0.2, 0.001), (5, 10), (0.04, 10)]

for tau_e, eta in random_samples:
    for d in [True, False]:
        results_replay = []
        means_replay = []
        medians_replay = []
        std_devs_replay = []
        percentiles_replay = []
        print(f"eta: {eta}, tau_e: {tau_e}")

        a = "w" if d else "wo"
        # Storing the data
        with open(f"data_{a}_spike/trial_times_tau_e{tau_e}_eta{eta}.csv", newline="") as file:
            data = csv.reader(file, delimiter=",")
            for i, row in enumerate(data):
                # if (2 <= i < 102):
                results_replay.append([float(j) for j in row[1:]])

        results_change_up_replay = []
        try:
            for trial_no in range(len(results_replay[0])):
                trial_result_replay = []
                for experiment_no in range(len(results_replay)):
                    temp_1 = results_replay[experiment_no]
                    temp = temp_1[trial_no]
                    trial_result_replay.append(temp)
                results_change_up_replay.append(trial_result_replay)
            results_replay = results_change_up_replay
        except IndexError:
            print(IndexError)
            continue

        # Computing the means and standard deviations
        for trial_no in range(len(results_replay)):
            means_replay.append(np.mean(results_replay[trial_no]))
            std_devs_replay.append(np.std(results_replay[trial_no]))

        # Getting moving averages from the data
        means_replay_mov_avg = []
        std_devs_replay_mov_avg = []
        for i in range(num_trials):
            if i == 0:
                means_replay_mov_avg.append((means_replay[0] + means_replay[1]) / 2)
                std_devs_replay_mov_avg.append((std_devs_replay[0] + std_devs_replay[1]) / 2)
            elif i == num_trials - 1:
                means_replay_mov_avg.append((means_replay[num_trials - 2] + means_replay[num_trials - 1]) / 2)
                std_devs_replay_mov_avg.append((std_devs_replay[num_trials - 2] + std_devs_replay[num_trials - 1]) / 2)
            else:
                means_replay_mov_avg.append((means_replay[i - 1] + means_replay[i] + means_replay[i + 1]) / 3)
                std_devs_replay_mov_avg.append(
                    (std_devs_replay[i - 1] + std_devs_replay[i] + std_devs_replay[i + 1]) / 3
                )

        # plot averages
        label = "With Spike" if d else "Without Spike"
        plt.plot(np.arange(1, num_trials + 1), means_replay_mov_avg, label=label)
        plt.title(f"Plot of Trial Times - tau_e: {tau_e}, eta: {eta}")
        plt.ylim(0, time_max)
        plt.xlim(1, num_trials)
        plt.xlabel("Trial No.")
        plt.ylabel("Time (s)")

        # plot standard deviations
        plt.fill_between(
            np.arange(1, num_trials + 1),
            np.array(means_replay_mov_avg) - np.array(std_devs_replay_mov_avg),
            np.array(means_replay_mov_avg) + np.array(std_devs_replay_mov_avg),
            alpha=0.4,
        )
        plt.legend()
        plt.savefig(f"figs_{a}/t_{tau_e}e_{eta}.png")
        plt.close()
