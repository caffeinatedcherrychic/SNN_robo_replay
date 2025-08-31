# IMPORTS 
import os
os.environ['PYGAME_HIDE_SUPPORT_PROMPT'] = '1' # supress pygame message
import sys
import json
import time
import pygame 
import signal 
import matplotlib.pyplot as plt
import functions as f
from grid_world import GridWorld
from replay_agent import ReplayAgent
import numpy as np

###################### main ######################
def print_usage():
    print("\nUsage: python grid_world.py [OPTIONS]")
    print("Options:")
    print("  -o, --options FILE_NAME\tChoose options json file.")
    print("  -h, --help\t\t\tPrint this menu and exit.")
    print("  -s, --seed SEED\t\tSet random seed.")
    print("  -e, --experiment-number EXPERIMENT_NUMBER\tSet experiment number.")

def get_arguments(): 
    argv = sys.argv[1:]
    args = { "o" : "options.json", "s": None, "e": 0 }
    i = 0
    # defaults
    if len(argv) == 0: 
        args["a"] = "robo"
    while i < len(argv):
        if argv[i] in ["-h", "--help"]:
            print_usage()
            exit(1)
        if argv[i] in ["-o", "--options"]:
            if len(argv) - i == 1:
                print_usage()
                exit(1)  
            else: 
                args["o"] = argv[i+1]
                if not args["o"].endswith(".json"):
                    args["o"] += ".json"
                i += 2 
        elif argv[i] in ["-s", "--seed"]:
            if len(argv) - i == 1:
                print_usage()
                exit(1)
            else:
                args["s"] = int(argv[i+1])
                i += 2
        elif argv[i] in ["-e", "--experiment-number"]:
            if len(argv) - i == 1:
                print_usage()
                exit(1)
            else:
                args["e"] = int(argv[i+1])
                i += 2
        else:
            print_usage()
            exit(1)
    return args


if __name__ == "__main__":
    args = get_arguments()

    # set the seed 
    if args["s"] is not None: 
        np.random.seed(args["s"])

    render = f.is_render()
    
    grid_size = f.get_grid_size()

    tau_e = f.get_tau_e()
    eta = f.get_eta()

    count = 1
    for t_e in tau_e:
        for e in eta: 
            print(f"Experiment {count}, tau_e: {t_e}, eta: {e}")
            count += 1
            # agent
            env = GridWorld(grid_size=grid_size, render=render)
            agent = ReplayAgent(env, t_e, e, args["e"])

            if render:    
                clock = pygame.time.Clock()
                env.render()

            while env.is_running():
                if render:
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            env.running = False
                            continue
                        if event.type == pygame.KEYDOWN:
                            if event.key == pygame.K_ESCAPE:
                                env.running = False
                                continue

                agent.move_agent()  

                if render:
                    env.render()
                    clock.tick(10) # FPS  

                if env.check_goal():
                    env.reward = 1
                else:
                    env.reward = 0 

    if render:
        pygame.quit()
        
    sys.exit()



