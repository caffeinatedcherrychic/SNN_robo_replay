#!/bin/bash
#SBATCH --job-name=SNN_r_r_results
#SBATCH --nodes=1 
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --output=./Output/output.txt 
#SBATCH --mail-user=dhdavey1@sheffield.ac.uk
#SBATCH --time=23:59:59
#SBATCH --mail-type=ALL
source ~/.scripts/dissy.sh
cd SNN_reverse_replay/

exit_handler(){
    rm -rf __pycache__/
    if [ "$PLOTS" = true ]; then
        kill %1
    fi
}

cleanup() {
    echo ""
    echo "main.sh: The process was interrupted by user."
    exit 1
}

# Set up trap for SIGINT (Ctrl+C) and SIGTERM
trap cleanup SIGINT SIGTERM
trap exit_handler EXIT

# make directory data/results
mkdir -p data/results

echo "################################"
echo "       Without Spiking"
echo "################################"
for i in {1..30}
do
    echo "Running iteration $i"
    python main.py -e $i $@
    if [ $? -eq 1 ]; then
        echo "Error occurred in iteration $i"
        exit 1
    fi
    echo "----------------------"
done
mv data data_wo_spike

mkdir -p data/results

echo "################################"
echo "          With Spiking"
echo "################################"
for i in {1..30}
do
    echo "Running iteration $i"
    python main.py -e $i $@ --spiking 
    if [ $? -eq 1 ]; then
        echo "Error occurred in iteration $i"
        exit 1
    fi
    echo "----------------------"
done

mv data data_w_spike

mkdir -p figs
python best_case_plotting.py 

# kill %1
exit $?
