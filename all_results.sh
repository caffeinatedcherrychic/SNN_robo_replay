#!/usr/bin/bash

cleanup() {
    rm -r __pycache__
    echo ""
    echo "main.sh: The process was interrupted by user."
    # Add any cleanup commands here
    exit 1
}

exit_handler() {
    date
}

# Set up trap for SIGINT (Ctrl+C) and SIGTERM
trap cleanup SIGINT SIGTERM
trap exit_handler EXIT

date

# make directory data/results
mkdir -p data/results


mkdir -p data_wo_spike
echo "################################"
echo "       Without Spiking"
echo "################################"
for i in {1..10}
do
    echo "Running iteration $i"
    python main.py -e $i $@
    if [ $? -eq 1 ]; then
        echo "Error occurred in iteration $i"
        exit 1
    fi
    echo "----------------------"
done
mv ./data/results/* ./data_wo_spike/

# mkdir -p data_w_spike
# echo "################################"
# echo "          With Spiking"
# echo "################################"
# for i in {1..10}
# do
#     echo "Running iteration $i"
#     python main.py -e $i $@ --spiking 
#     if [ $? -eq 1 ]; then
#         echo "Error occurred in iteration $i"
#         exit 1
#     fi
#     echo "----------------------"
# done
# mv ./data/results/* ./data_w_spike/

# mkdir -p figs
# python trial_times_plotting.py 

# kill %1
exit $?
