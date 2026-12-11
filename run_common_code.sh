if [ "$1" != "-steps" ] || [ "$2" == "" ] || [ "$3" != "-thick" ] || [ "$4" == "" ] || [ "$5" != "-rep" ] || [ "$6" == "" ] || [ "$7" != "-gpu" ] || [ "$8" == "" ]
then
  echo ""
  echo "Usage: sh $0 -steps <simulation_steps> -thick <flow_thickness_stopping_threshold> -rep <number_of_repetitions> -gpu <gpu_id>"
  echo ""
  echo "Example:"
  echo "  1000 steps, thickness stopping threshold 1.0 (resulting in 16.000 steps), 10 repetitions on gpu 0:"
  echo "    bash $0 -steps 1000 -thick 1.0 -rep 10 -gpu 0"
  echo ""
  exit 0
fi

X_VALUES=(8 16 32)
Y_VALUES=(8 16 32)
SIMULATION_STEPS="$2"
THICKNESS_THRESHOLD="$4"
REPETITIONS="$6"
GPU_ID="$8"
# OUTPUT_FILE=results_2006_naive_${SIMULATION_STEPS}steps_`date +"%Y-%m-%d_%T"`.csv

print_info()
{
  SYSYTEM_GPUS=`nvidia-smi -L`
  SYSYTEM_GPUS="${SYSYTEM_GPUS// /_}" 
  echo "HOSTNAME:${HOSTNAME}" | tee -a $OUTPUT_FILE
  echo "${SYSYTEM_GPUS}" | tee -a $OUTPUT_FILE
  echo "Used_GPU:${GPU_ID}" | tee -a $OUTPUT_FILE
  echo "" | tee -a $OUTPUT_FILE

  echo "Input_to_the_simulation:${INPUT_CONFIG}" | tee -a $OUTPUT_FILE
  echo "    simulation_steps:$SIMULATION_STEPS" | tee -a $OUTPUT_FILE
  echo "    reduce_step_inteval:$REDUCE_INTERVAL" | tee -a $OUTPUT_FILE
  echo "    flow_thickness_stopping_threshold:$THICKNESS_THRESHOLD" | tee -a $OUTPUT_FILE
  echo "" | tee -a $OUTPUT_FILE
}

run_experiments()
{
  # make clean
  make
  echo "" | tee -a ./$OUTPUT_FILE
  echo "${MESSAGE}" | tee -a ./$OUTPUT_FILE
  echo "Current_directory:`pwd`" | tee -a ./$OUTPUT_FILE
  echo "run;BLOCK_SIZE_X;BLOCK_SIZE_Y,elapsed_time_[s]" | tee -a ./$OUTPUT_FILE
  for BLOCK_SIZE_X in ${X_VALUES[@]}; do
    for BLOCK_SIZE_Y in ${Y_VALUES[@]}; do
        for ((N=1; N<=$REPETITIONS; N++)); do
         #echo -n "$N;" | tee -a ./$OUTPUT_FILE
          printf '%2d;' $N | tee -a ./$OUTPUT_FILE
          CUDA_VISIBLE_DEVICES=$GPU_ID $EXE ${INPUT_CONFIG} ${OUTPUT_CONFIG} ${STEPS} ${REDUCE_INTERVAL} ${THICKNESS_THRESHOLD} $BLOCK_SIZE_X $BLOCK_SIZE_Y | tee -a ./$OUTPUT_FILE
        done
      done
    done
}