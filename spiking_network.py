import numpy as np
import functions as f

# This class is the same as the original Network class, but uses Poisson spikes instead of the place cells


class SpikingNetwork:
    def __init__(self, tau_e, eta):
        self.num_pcs, self.num_acs = f.get_network_architecture()
        self.grid_size = f.get_grid_size()

        # place cell values
        self.pcs_per_row = np.sqrt(self.num_pcs)

        if self.pcs_per_row != np.floor(self.pcs_per_row):
            exit("ERROR: Number of place cells has to be a perfect square")

        self.currents = np.zeros(self.num_pcs)  # I_j's
        self.rates = np.zeros(self.num_pcs)  # place cell rates, x_j's

        self.stp_d = np.ones(self.num_pcs)
        self.stp_f = np.ones(self.num_pcs) * 0.6
        self.initialise_psi()  # psi_j's

        self.get_neighbours()  # self.neighbours, Shape: (num_pcs, 8)
        self.initialise_weights()  # self.weights - w_{ij}'s
        self.ac_values = np.zeros(self.num_acs)  # y_i's
        self.ac_rates = np.zeros(self.num_acs)  # y_i's
        self.ac_values_noise = np.zeros(self.num_acs)
        self.generate_spikes(0.01)  # TODO don't hardcode

        self.I_place = np.zeros(self.num_pcs)  # I^{place}_j's

        # action cell values
        self.pc_ac_weights = self.normalise_weights(np.random.random((self.num_acs, self.num_pcs)))
        self.eligibility_trace = np.zeros((self.num_acs, self.num_pcs))  # e_{ij}'s

        self.sigma = 0.1  # standard deviation for action cell noise
        self.eta = eta
        self.alpha = 1
        self.epsilon = 2

        # rates
        self.upper_bound_pc = 100
        self.lower_bound_pc = 0

        # STP
        self.tau_STD, self.tau_STF, self.U = 1.5, 1, 0.6

        # currents
        self.tau_I = 0.05

        # ac values
        self.c1, self.c2 = 0.1, 20  # TODO c2 = 60 vs 20

        # eligibility trace
        self.tau_e = tau_e

        # psi - intrinsic plasticity
        self.tau_psi = 10
        self.psi_ss = 0.1
        self.psi_max = 4
        self.x_psi = 10
        self.beta = 1

        # i place
        self.d = 1  # TODO Place field size
        self.I_p_max = 50

        # theta to ac
        self.theta_d = 10
        self.y_max = 1

        ### LIF ####
        self.V_rest = -65.0
        self.V_reset = -65.0
        self.V_th = -50.0
        self.tau_m = 0.020  # 20 ms
        self.refractory_period = 0.002  # 2 ms
        self.last_spike_time_ac = np.ones(self.num_acs) * -1e9

        self.V_ac = np.ones(self.num_acs) * self.V_rest
        self.spikes_ac = np.zeros(self.num_acs, dtype=int)
        self.syn_current_ac = np.zeros(self.num_acs)  # input current from place cells

    #### Place cell functions ####
    def get_neighbours(self):
        n = self.pcs_per_row

        # Precompute all neighbours (100 x 8)
        indices = np.arange(self.num_pcs).reshape(-1, 1)
        directions = np.arange(8).reshape(1, -1)

        # Compute all neighbours at
        rows = indices // n
        cols = indices % n

        # Direction offsets (8 x 2)
        dir_offsets = np.array(
            [
                [0, -1],  # 0: West
                [-1, -1],  # 1: Northwest
                [-1, 0],  # 2: North
                [-1, 1],  # 3: Northeast
                [0, 1],  # 4: East
                [1, 1],  # 5: Southeast
                [1, 0],  # 6: South
                [1, -1],  # 7: Southwest
            ]
        )

        # Compute new rows and cols for all (i, j)
        new_rows = rows + dir_offsets[directions, 0]
        new_cols = cols + dir_offsets[directions, 1]

        # Check bounds (valid neighbours)
        valid = (new_rows >= 0) & (new_rows < n) & (new_cols >= 0) & (new_cols < n)

        self.neighbours = np.where(valid, new_rows * n + new_cols, -1).astype(int)

    def initialise_weights(self):
        # Initialise weights (1.0 if neighbor is valid, else 0.0)
        weights = (self.neighbours != -1).astype(float)

        # Normalize each row to sum to 8
        row_sums = weights.sum(axis=1, keepdims=True)
        weights = weights / row_sums * 8

        self.weights = weights

    def calculate_rates(self):
        self.rates = np.clip(
            self.alpha * (self.currents - self.epsilon),
            self.lower_bound_pc,
            self.upper_bound_pc,
        )

    import numpy as np

    def generate_spikes(self, delta_t, binary=False, rng=None):
        """
        Generate Poisson spikes for each place cell given its rate.

        Parameters
        ----------
        delta_t : float
            Timestep in seconds.
        binary : bool, default=True
            - If True: returns 0/1 spikes per cell (Bernoulli sampling).
            - If False: returns integer spike counts (Poisson sampling).
        rng : np.random.Generator or None
            Random number generator for reproducibility. If None, uses default.

        Returns
        -------
        spikes : np.ndarray, shape (num_cells,)
            Spike vector (0/1 or counts).
        """
        rng = np.random.default_rng(rng)

        if binary:
            # Exact Bernoulli probability (keeps p in [0,1])
            probs = 1 - np.exp(-self.rates * delta_t)
            spikes = (rng.random(self.num_pcs) < probs).astype(int)
        else:
            # Poisson count sampling
            lam = self.rates * delta_t
            spikes = rng.poisson(lam)

        self.spikes = spikes
        return spikes

    def is_computable(self, i, j):  # from paper
        no_cells_per_row = int(self.pcs_per_row)

        if i % no_cells_per_row == 0 and (j == 0 or j == 1 or j == 7):  # no W connections
            return False
        elif i in range(no_cells_per_row) and (j == 1 or j == 2 or j == 3):  # no N connections
            return False
        elif (i + 1) % no_cells_per_row == 0 and (j == 3 or j == 4 or j == 5):  # no E connections
            return False
        elif i in range(self.num_pcs - no_cells_per_row, self.num_pcs) and (j == 5 or j == 6 or j == 7):  # no S
            # connections
            return False
        else:  # it's a valid computation
            return True

    def neighbour_index(self, i, j):  # from paper
        no_cells_per_row = int(np.sqrt(self.num_pcs))

        if j == 0:  # W connection
            return i - 1
        elif j == 1:  # NW connection
            return i - (no_cells_per_row + 1)
        elif j == 2:  # N connection
            return i - no_cells_per_row
        elif j == 3:  # NE connection
            return i - (no_cells_per_row - 1)
        elif j == 4:  # E connection
            return i + 1
        elif j == 5:  # SE connection
            return i + (no_cells_per_row + 1)
        elif j == 6:  # S connection
            return i + no_cells_per_row
        elif j == 7:  # SW connection
            return i + (no_cells_per_row - 1)
        else:
            return IndexError

    def update_currents(self, delta_t, I_place=None, replay=False):  # from paper
        currents = self.currents.copy()
        intrinsic_e = self.psi
        weights = self.weights
        stp_d = self.stp_d
        stp_f = self.stp_f
        I_inh = 0
        if I_place is None:
            I_place = self.I_place
        rates = self.rates

        tau_I = 0.05  # s
        currents_update = np.zeros(self.num_pcs)
        g = 0
        for i in range(self.num_pcs):
            sum_w_r_df = 0
            if (
                replay
            ):  # g is only nonzero during replays, so if there is no replay it's pointless summing neighbour rates
                for j in range(8):
                    if self.is_computable(i, j):
                        neighbour = self.neighbour_index(i, j)
                        sum_w_r_df += weights[i, j] * rates[neighbour] * stp_d[neighbour] * stp_f[neighbour]
                g = intrinsic_e[i]
            currents_update[i] = currents[i] + (-currents[i] + g * sum_w_r_df - I_inh + I_place[i]) * delta_t / tau_I

        self.currents = currents_update

    def initialise_psi(self):
        self.psi = np.ones(self.num_pcs) * 0.1

    def update_psi(self, dt, rates):
        # Parameters for the psi update
        self.psi += (
            ((self.psi_ss - self.psi) / self.tau_psi)
            + (self.psi_max - 1) / (1 + np.exp(-self.beta * (rates - self.x_psi)))
        ) * dt

        self.psi = np.minimum(self.psi, self.psi_max)

    def update_STP(self, delta_t, rates):
        D = self.stp_d
        F = self.stp_f

        # decay factors (exact analytic solution for linear part)
        exp_D = np.exp(-delta_t / (self.tau_STD + 1e-12))
        exp_F = np.exp(-delta_t / (self.tau_STF + 1e-12))

        # exponential relaxation toward baselines (1 for D, U for F)
        D = 1.0 - (1.0 - D) * exp_D
        F = self.U - (self.U - F) * exp_F

        # apply spike-driven jumps where spikes == 1
        sp_mask = self.spikes > 0
        if np.any(sp_mask):
            # D_post = D_pre * (1 - F_pre)
            D[sp_mask] = D[sp_mask] * (1.0 - F[sp_mask])
            # F_post = F_pre + U*(1 - F_pre)
            F[sp_mask] = F[sp_mask] + self.U * (1.0 - F[sp_mask])

        # safety clip (keeps numeric round-off from escaping the bounds)
        D = np.clip(D, 0.0, 1.0)
        F = np.clip(F, 0.0, 1.0)

        return D, F

    def calculate_I_place(self, miro_coords, movement=False, reward=0):
        # Create a 10x10 grid of j_coords (shape: 10x10x2)
        if not hasattr(self, "coords_matrix"):
            self.coords_matrix = np.stack(
                np.meshgrid(np.arange(self.pcs_per_row), np.arange(self.pcs_per_row)),
                axis=-1,
            ) * (self.grid_size[0] / self.pcs_per_row) + (self.grid_size[0] / self.pcs_per_row / 4)

        I_p_max = self.I_p_max if movement or reward != 0 else 0

        # Squared Euclidean distance (vectorized)
        diff = miro_coords - self.coords_matrix  # Shape (10, 10, 2)
        euclidean_distance_sq = np.sum(diff**2, axis=2)  # Sum over last axis → shape (10, 10)

        # Gaussian place field (vectorized)
        return (I_p_max * np.exp(-euclidean_distance_sq / (2 * self.d**2))).flatten()

    #### Action cell functions ####
    def normalise_weights(self, weights):  # TODO test
        weights = weights.copy()
        weights = np.where(weights < 0, 0, weights)
        weights /= np.sqrt((np.square(weights)).sum(axis=0, keepdims=True))
        return weights

    def calculate_ac_values(self, weights, rates):  # equation 11
        return 1 / (1 + np.exp(-self.c1 * (np.dot(weights, rates) - self.c2)))

    def theta_to_ac_4(self, theta):
        # converts an angular pose for MiRo into action cell values
        north_south = np.sin(theta)
        east_west = np.cos(theta)
        (e, n, w, s) = (0.0, 0.0, 0.0, 0.0)
        if north_south >= 0:
            n = north_south
        else:
            s = -north_south
        if east_west >= 0:
            e = east_west
        else:
            w = -east_west
        return np.array((e, n, w, s))

    def theta_to_ac(self, theta):
        # converts an angular pose for MiRo into action cell values using vectorized operations
        target_theta = theta  # Convert radians into degrees
        action_cells_centres = np.arange(0, 360, 360 // self.num_acs)

        # Calculate absolute differences
        diff = np.abs(target_theta - action_cells_centres)

        # Handle circular discontinuity (wrapping around 360 degrees)
        diff = np.minimum(diff, 360 - diff)

        # Compute exponential in vectorized form
        action_cells = self.y_max * np.exp(-((diff) ** 2) / self.theta_d**2)

        return action_cells

    def update_weights(self, reward_pred_error, elig, delta_t):
        weights_current = self.pc_ac_weights
        weights_updated = weights_current.copy()
        sigma_squared = self.sigma**2
        for i in range(len(weights_current[:, 0])):  # iterate through rows, four of them, with index i
            for j in range(len(weights_current[0, :])):  # iterate through columns, 100 of them, with index j
                weights_updated[i, j] += (self.eta * reward_pred_error * (1 / sigma_squared) * elig[i, j]) * delta_t

        return self.normalise_weights(weights_updated)

    def ac_to_theta_4(self, ac_values):
        e, n, w, s = ac_values
        if e + w == 0:
            east_west = 0
        else:
            east_west = (e - w) / (e + w)
        if n + s == 0:
            north_south = 0
        else:
            north_south = (n - s) / (n + s)
        return np.arctan2(north_south, east_west)

    def ac_to_theta(self, ac_values):
        """Convert action cell values into a target theta angle (in radians) and magnitude.

        Returns:
            tuple: (target_theta, magnitude) where:
                - target_theta is in radians [0, 2π)
                - magnitude is the computed vector length
        """

        angles = np.radians(np.arange(0, 360, 360 // self.num_acs))
        east_west = np.sum(ac_values * np.cos(angles))
        north_south = np.sum(ac_values * np.sin(angles))

        magnitude = np.hypot(east_west, north_south)  # more numerically stable than sqrt(x² + y²)
        target_theta = np.arctan2(north_south, east_west)  # returns angle in [-π, π]

        # Convert to [0, 2π) range
        if target_theta < 0:
            target_theta += 2 * np.pi

        return target_theta, magnitude

    def update_eligibility_trace(self, y, y_tilde, x, dt):
        # Vectorized calculation of Y
        et = self.eligibility_trace
        Y = ((y - y_tilde) * (1 - y_tilde) * y_tilde)[:, np.newaxis] * x
        self.eligibility_trace = et + (-et / self.tau_e + Y) * dt

    def add_noise_to_acs(self):
        """
        :param action_cell_values: numpy array, 72x1
        :return: numpy array, 72x1 array of the action cells with added Gaussian white noise
        """

        noise = np.random.normal(0, self.sigma, self.num_acs)
        action_cell_values_noise = np.zeros(self.num_acs)
        for i in range(len(self.ac_values)):
            action_cell_values_noise[i] = min(max(self.ac_values[i] + noise[i], 0), 1)  # concatonate between 0 and 1
        return action_cell_values_noise

    def lif_step_action_cells(self, pc_spikes, dt, weights=None):
        if weights is None:
            weights = self.pc_ac_weights

        # 1. Synaptic input current from place cell spikes
        # Sum weighted pre-synaptic spikes (instantaneous curre1nt)
        input_current = np.dot(self.pc_ac_weights, pc_spikes)

        # Add to synaptic current (with exponential decay if desired)
        self.syn_current_ac *= np.exp(-dt / 0.005)  # synaptic time constant ~5ms
        self.syn_current_ac += input_current

        # 2. Update membrane potentials
        refractory_mask = (self.t - self.last_spike_time_ac) < self.refractory_period
        self.V_ac[refractory_mask] = self.V_reset

        dV = ((self.V_rest - self.V_ac) + self.syn_current_ac) * (dt / self.tau_m)
        self.V_ac += dV

        # 3. Check for spikes
        spikes = self.V_ac >= self.V_th
        self.spikes_ac = spikes.astype(int)

        # Reset spiking neurons
        if np.any(spikes):
            self.last_spike_time_ac[spikes] = self.t
            self.V_ac[spikes] = self.V_reset

        return self.spikes_ac

    def update_ac_rates(self, dt, tau_filter=0.1):
        """
        Low-pass filter action cell spikes to get rates for decoding.
        """
        if not hasattr(self, "ac_rates"):
            self.ac_rates = np.zeros(self.num_acs)

        self.ac_rates *= np.exp(-dt / tau_filter)
        self.ac_rates += self.spikes_ac / dt * (1 - np.exp(-dt / tau_filter))

        return self.ac_rates

    def add_noise_to_ac_rates(self):
        noise = np.random.normal(0, self.sigma, self.num_acs)
        noisy_rates = np.clip(self.ac_rates + noise, 0, None)
        return noisy_rates
