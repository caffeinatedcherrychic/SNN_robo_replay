import numpy as np
import functions as f
def random_sampling(list_a, list_b, num_pairs=5):
    
    max_pairs = len(list_a) * len(list_b)
    if num_pairs > max_pairs:
        print(f"Warning: Only {max_pairs} pairs available, returning all")
        num_pairs = max_pairs
    
    a_indices = np.arange(len(list_a))
    b_indices = np.arange(len(list_b))
    
    # Create all possible index pairs
    all_index_pairs = np.array(np.meshgrid(a_indices, b_indices)).T.reshape(-1, 2)
    
    # Randomly select indices
    selected_indices = np.random.choice(len(all_index_pairs), num_pairs, replace=False)
    selected_pairs = all_index_pairs[selected_indices]
    
    # Convert indices to actual values
    result = [(list_a[i], list_b[j]) for i, j in selected_pairs]
    return result


print(random_sampling(f.get_tau_e(), f.get_eta()))