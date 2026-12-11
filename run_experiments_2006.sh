#!/bin/sh

EXEC_NAIVE="./sciara-fv2_naive"
INPUT_CONFIG="./data/2006/2006_000000000000.cfg"
OUTPUT_CONFIG_NAIVE="./data/2006/output_naive_2006"
STEPS="1000"
REDUCE_INTERVAL="1000"
THICKNESS_THRESHOLD="1.0" #resulting in 16000 steps

source run_common_code.sh

EXE=${EXEC_NAIVE}
OUTPUT_CONFIG=${OUTPUT_CONFIG_NAIVE}
MESSAGE="TESSINA_EXPERIMENTS_naive"
OUTPUT_FILE=results_2006_naive_${SIMULATION_STEPS}steps_`date +"%Y-%m-%d_%T"`.csv
print_info
run_experiments