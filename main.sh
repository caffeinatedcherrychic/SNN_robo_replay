#!/usr/bin/bash

PLOTS=true

cleanup() {
    echo ""
    echo "main.sh: The process was interrupted by user."
    # Add any cleanup commands here
    exit 1
}

exit_handler(){
    if [ "$PLOTS" = true ]; then
        kill %1
        # kill %2
    fi
}

# Set up trap for SIGINT (Ctrl+C) and SIGTERM
trap cleanup SIGINT SIGTERM
trap exit_handler EXIT

# make directory data/results
mkdir -p data/results

if [ "$PLOTS" = true ]; then
    python live_plotting.py &
    # python plot_raster.py &
fi

python main.py $@
echo "----------------------"

exit $?
