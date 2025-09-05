import os
import json
import csv


def write_to_csv(data, filename):
    """
    Write data to a CSV file
    Args:
        data: List of ints to write to CSV
        filename: Name/path of the CSV file
    """
    # Convert integers to strings
    data = [str(x) for x in data]

    # check if file exists
    file_exists = os.path.isfile(filename)
    mode = "a" if file_exists else "w"

    with open(filename, mode, newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(data)


def read_json(file_path):
    """
    Load contents from a JSON file or create an empty file if it doesn't exist.
    Args:
        file_path (str): Path to the JSON file
    Returns:
        dict: Dictionary containing the JSON options
    """
    try:
        # Check if file exists
        if os.path.exists(file_path):
            with open(file_path, "r") as f:
                config = json.load(f)
            return config
        else:
            # Create empty JSON file
            with open(file_path, "w") as f:
                json.dump({}, f)
            return {}
    except json.JSONDecodeError:
        # Handle case for invalid JSON
        print(f"Warning: {file_path} contains invalid JSON. Returning empty dictionary.")
        return {}
    except Exception as e:
        print(f"Error loading file: {e}")
        return {}


options = read_json("options.json")


def is_render():
    """
    Checks if rendering is enabled in options.
    Returns:
        bool: True if enabled, False otherwise
    """
    return options["render"]


def get_network_architecture():
    return options["num_pcs"], options["num_acs"]


def get_grid_size():
    return options["grid_size"]


def get_num_trials():
    return options["num_trials"]


def is_spiking():
    if "spiking" not in options:
        return False
    return options["spiking"]


########################################################################################################################
def get_tau_e():
    return options["tau_e"]


def get_eta():
    return options["eta"]


def get_default_options():
    # TODO replace with default options and use in main script in absence of options.json
    return {
        "render": False,
        "grid_size": [10, 10],
        "num_pcs": 100,
        "num_acs": 72,
        "tau_e": [5, 1, 0.2, 0.04],
        "eta": [10, 1, 0.1, 0.01, 0.001],
        "num_trials": 30,
    }
