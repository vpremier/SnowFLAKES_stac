max_runtime=24h  # Set this above the normal runtime of main.sh

for ((run = 1; run <= 10; run++)); do
    printf '\n[%s] Starting run %d/10\n' "$(date '+%F %T')" "$run"

    if timeout --kill-after=30s "$max_runtime" \
        bash main.sh ./config/SNOWCOP/config_30.json; then
        printf 'Run %d finished successfully\n' "$run"
    else
        status=$?
        printf 'Run %d ended with exit code %d\n' "$run" "$status"
    fi

    if ((run < 10)); then
        echo "Waiting 5 minutes before the next run..."
        sleep 5m
    fi
done
