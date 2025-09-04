#!/usr/bin/bash

cleanup() {
    echo ""
    echo "main.sh: The process was interrupted by user."
    # Add any cleanup commands here
    kill %1
    exit 1
}

# Set up trap for SIGINT (Ctrl+C) and SIGTERM
trap cleanup SIGINT SIGTERM

# make directory for data/results if it doesn't exist
mkdir -p data/results

python live_plotting.py &
for i in {1..5}
do
    echo "Running iteration $i"
    python main.py -e $i $@
    if [ $? -eq 1 ]; then
        echo "Error occurred in iteration $i"
        kill %1
        exit 1
    fi
    echo "----------------------"
done
exit $?
