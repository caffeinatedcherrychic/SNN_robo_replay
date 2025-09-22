import numpy as np
from spiking_network import SpikingNetwork
import functions as f


class SpikingReplayAgent:
    def __init__(self, env, tau_e, eta, experiment_number):
        self.env = env

        self.network = SpikingNetwork(tau_e, eta)

        self.env.reward = 0
        self.replay = False
        self.delta_t = 0.01

        self.head_random_start_position = False

        self.t_trial = 0
        self.t_replay = 0
        self.t_last_angle_change = 0
        self.t = 0  # Time in seconds
        self.t_last_command = 0  # we send a command every 0.5 seconds

        self.num_trials = f.get_num_trials()
        self.trial_times = []

        self.experiment_number = experiment_number

        self.spike_times = []
        self.spike_neurons = []

        self.curr_trial = 0

    def reset(self):
        self.replay = False
        self.network.initialise_psi()
        self.network.eligibility_trace.fill(0)

    def random_walk(self, current_theta):
        """
        current_theta is in radians
        returned theta is in degrees
        """
        # new angle to aim for will be current_angle +- rand, where rand is in the range [-1, 1]
        #
        self.t_last_angle_change = self.t
        current_theta = np.degrees(current_theta)
        # +- 50 degrees
        new_theta = (current_theta + np.random.uniform(-50, 50)) % 360
        # Convert to one of the 4 angles: 0, 90, 180, 270
        # else:
        #     new_theta = np.degrees(current_theta)
        return self.theta_to_theta_4(new_theta)

    def theta_to_theta_4(self, theta, degrees=False):
        """
        Convert theta to one of the 4 angles: 0, 90, 180, 270.
        Theta is in radians, unless degrees=True.
        """
        if not degrees:
            theta = np.degrees(theta)
        theta = theta % 360

        # Find the closest cardinal angle
        cardinals = [0, 90, 180, 270]
        closest = min(cardinals, key=lambda x: min(abs(x - theta), 360 - abs(x - theta)))

        return closest

    def avoid_wall(self):
        reward = -1
        for i in range(5):
            self.network.pc_ac_weights = self.network.update_weights(
                reward, self.network.eligibility_trace, self.delta_t
            )
        self.env.move_agent(-1)
        self.network.eligibility_trace.fill(0)
        # select a random theta
        self.env.target_theta = np.random.choice([0, 90, 180, 270])

    def move_agent(self):
        self.t += self.delta_t

        movement = np.array_equal(self.env.agent_pos, self.env.prev_pos)

        prev = {
            "pc_rates": self.network.rates.copy(),
            "theta": self.env.target_theta,
            "ac_vals": self.network.ac_values.copy(),
            "ac_vals_noise": self.network.ac_values_noise.copy(),
            "pc_ac_weights": self.network.pc_ac_weights.copy(),
            "eligibility_trace": self.network.eligibility_trace.copy(),
            "pc_spikes": self.network.spikes.copy(),
        }

        if self.env.reward == 0:
            self.replay = False
            self.t_replay = 0
            self.t_trial += self.delta_t

            # place cell functions
            self.network.update_currents(self.delta_t)
            self.network.calculate_rates()
            self.network.generate_spikes(self.delta_t)
            self.network.update_psi(self.delta_t, prev["pc_spikes"] / self.delta_t)
            self.network.stp_d, self.network.stp_f = self.network.update_STP(
                self.delta_t, prev["pc_spikes"] / self.delta_t
            )
            self.network.I_place = self.network.calculate_I_place(self.env.agent_pos, movement)

            # action cell functions
            self.network.ac_values = self.network.calculate_ac_values(
                prev["pc_ac_weights"], prev["pc_spikes"] / self.delta_t
            )
            self.network.t = self.t
            self.network.spikes_ac = self.network.lif_step_action_cells(
                prev["pc_spikes"], self.delta_t, prev["pc_ac_weights"]
            )
            self.network.ac_rates = self.network.update_ac_rates(self.delta_t)

            if self.network.num_acs == 4:
                self.network.ac_values_noise = self.network.theta_to_ac_4(prev["theta"])
            else:
                self.network.ac_values_noise = self.network.theta_to_ac(prev["theta"])
            self.network.ac_values_noise = self.network.add_noise_to_ac_rates()

            self.network.update_eligibility_trace(
                prev["ac_vals_noise"],
                prev["ac_vals"],
                prev["pc_spikes"] / self.delta_t,
                self.delta_t,
            )

        else:
            if not self.replay:
                # print("Running reverse replay event")
                input()
                self.trial_times.append(round(self.t_trial, 2))
                self.t_trial = 0
                self.et_at_reward = np.where(self.network.eligibility_trace > 0, 0.1, 0)
            self.replay = True
            self.t_replay += self.delta_t

            if self.delta_t * 10 < self.t_replay < self.delta_t * 15:
                # To run reverse replays
                I_place = 2 * self.network.I_place
            else:
                I_place = np.zeros(self.network.num_pcs)

            # place cell functions
            self.network.update_currents(self.delta_t, I_place=I_place, replay=self.replay)
            self.network.calculate_rates()
            self.network.update_psi(self.delta_t, prev["pc_spikes"] / self.delta_t)
            self.network.update_STP(self.delta_t, prev["pc_spikes"] / self.delta_t)

            # action cell functions
            self.network.pc_ac_weights = self.network.update_weights(
                self.env.reward, prev["eligibility_trace"], self.delta_t
            )
            self.network.update_eligibility_trace(
                prev["ac_vals_noise"],
                prev["ac_vals"],
                prev["pc_spikes"] / self.delta_t,
                self.delta_t,
            )
            # self.network.ac_values = self.network.calculate_ac_values(
            #     prev["pc_ac_weights"], prev["pc_spikes"] / self.delta_t
            # )
            self.network.t = self.t
            self.network.spikes_ac = self.network.lif_step_action_cells(
                prev["pc_spikes"], self.delta_t, prev["pc_ac_weights"]
            )
            self.network.ac_rates = self.network.update_ac_rates(self.delta_t)

            self.network.spikes_ac = self.network.lif_step_action_cells(
                prev["pc_spikes"], self.delta_t, prev["pc_ac_weights"] + self.et_at_reward
            )
            self.network.ac_values_noise = self.network.update_ac_rates(self.delta_t)

            if self.t_replay > self.delta_t * 20:
                input()
                self.replay = False
                self.reset()
                self.head_random_start_position = True

        if self.t_trial > 120:
            # print("Trial time exceeded 120 seconds, resetting environment")
            self.reset()
            self.head_random_start_position = True
            self.trial_times.append(round(self.t_trial, 2))
            self.t_trial = 0

        if self.head_random_start_position:
            # print("Moving to random start position")
            self.env.curr_trial += 1
            self.env.reset()
            self.head_random_start_position = False

        if not self.replay:
            if self.t - self.t_last_command > self.delta_t * 4:
                self.env.random_walk = True
                if self.network.num_acs == 4:
                    ac_magnitude = np.sqrt(
                        (self.network.ac_rates[0] - self.network.ac_rates[2]) ** 2
                        + (self.network.ac_rates[1] - self.network.ac_rates[3]) ** 2
                    )
                    if ac_magnitude > 0.2:
                        target_theta = self.network.ac_to_theta_4(self.network.ac_rates)
                        self.env.target_theta = self.theta_to_theta_4(target_theta)
                        self.env.random_walk = False
                else:
                    ac_direction, ac_magnitude = self.network.ac_to_theta(self.network.ac_rates)
                    if ac_magnitude >= 0.1:
                        ac_direction_noise = self.network.add_noise_to_acs()
                        target_theta, _ = self.network.ac_to_theta(ac_direction_noise)
                        self.env.target_theta = self.theta_to_theta_4(target_theta)
                        self.env.random_walk = False

                if self.env.is_random_walking():
                    self.env.target_theta = self.random_walk(
                        self.env.target_theta,
                    )

            if self.t - self.t_last_command > self.delta_t * 12:
                self.t_last_command = self.t

                wall = not self.env.move_agent(1)
                if wall:
                    self.avoid_wall()

        np.save("data/weights.npy", self.network.pc_ac_weights, allow_pickle=True)
        np.save("data/intrinsic_e.npy", self.network.psi, allow_pickle=True)
        np.save("data/rates_data.npy", self.network.rates, allow_pickle=True)
        np.save("data/place_data.npy", self.network.I_place, allow_pickle=True)
        np.save("data/action_cells_vals.npy", self.network.ac_rates, allow_pickle=True)
        np.save("data/weights.npy", self.network.pc_ac_weights, allow_pickle=True)
        np.save("data/eligibility_trace.npy", self.network.eligibility_trace, allow_pickle=True)
        np.save("data/spikes.npy", self.network.spikes, allow_pickle=True)

        if self.env.curr_trial != self.curr_trial:
            self.curr_trial = self.env.curr_trial
            self.spike_neurons, self.spike_times = [], []

        spiking_neurons = np.where(self.network.spikes == 1)[0]
        self.spike_times.extend([self.t_trial] * len(spiking_neurons))
        self.spike_neurons.extend(spiking_neurons)

        cutoff_time = self.t_trial - 1 / self.delta_t
        valid_indices = [i for i, spike_time in enumerate(self.spike_times) if spike_time > cutoff_time]
        self.spike_times = [self.spike_times[i] for i in valid_indices]
        self.spike_neurons = [self.spike_neurons[i] for i in valid_indices]

        np.save("data/spikes_raster.npy", np.array([self.spike_times, self.spike_neurons]), allow_pickle=True)

        self.env.prev_pos = self.env.agent_pos.copy()

        if len(self.trial_times) >= self.num_trials:
            file_name = f"data/results/trial_times_tau_e{self.network.tau_e}_eta{self.network.eta}.csv"
            f.write_to_csv([self.experiment_number] + self.trial_times, file_name)
            print("Experiment finished. Trial times are \n")
            print(self.trial_times)
            print(f"\n {'-' * 80} \n")
            self.env.running = False
