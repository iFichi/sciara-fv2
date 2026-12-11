ncu \
  --target-processes all \
  --profile-from-start on \
  --kernel-name-base demangled \
  --kernel-name "emit_lava|outflows|massBalance|temperatureDrop" \
  --launch-skip 10 \
  --launch-count 4 \
  --set full \
  --csv \
  --log-file profile_naive.csv \
  ./sciara-fv2_naive \
  ./data/2006/2006_000000000000.cfg \
  ./data/2006/output_naive_2006 \
  15 15 1.0 16 16
