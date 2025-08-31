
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
    mode = 'a' if file_exists else 'w'
    
    with open(filename, mode, newline='') as csvfile:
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
            with open(file_path, 'r') as f:
                config = json.load(f)
            return config
        else:
            # Create empty JSON file
            with open(file_path, 'w') as f:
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
    '''
    Checks if rendering is enabled in options.
    Returns: 
        bool: True if enabled, False otherwise
    '''
    return options["render"]

def get_network_architecture():
    return options["num_pcs"], options["num_acs"]

def get_grid_size():
    return options['grid_size']

def get_stp_values(): 
    return options["tau_STD"], options["tau_STF"], options["U"] 

def get_num_trials():
    return options["num_trials"]

def get_tau_e(): 
    return options["tau_e"]

def get_eta():
    return options["eta"]

def get_default_options(): #TODO replace with default options 
    return {
        "render": True,
        "grid_size": [10, 10],
        "num_pcs": 100,
        "num_acs": 4,
        "start position":[8, 8],
        "goal position": [1, 1],
        "tau_STD": 1.5,
        "tau_STF": 1,
        "U": 0.6, 
        "tau_e": "1", 
        "num_trials": 20
    }
