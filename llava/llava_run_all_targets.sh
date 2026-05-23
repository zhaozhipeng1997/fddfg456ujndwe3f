#!/bin/bash

# # List of all available target objects
TARGETS=(
    "hammer"
    "wrench" 
    "electric_drill"
    "screwdriver"
    "pliers"
    "handsaw"
    "axe"
    "plunger"
    "tennis_racket"
    "dumbbell"
    "t_square"
    "steel_ruler"
    "metal_cup"
    "toolbox"
    "iron_nail"
)

# # Log file
LOG_FILE="batch_analysis.log"

# # Start time
echo "=== Batch analysis started at: $(date) ===" | tee -a "$LOG_FILE"

# # Iterate over all target objects
for TARGET in "${TARGETS[@]}"; do
    echo "" | tee -a "$LOG_FILE"
    echo "=== Starting analysis for target object: $TARGET ===" | tee -a "$LOG_FILE"
    echo "# Start time: $(date)" | tee -a "$LOG_FILE"
    
    # # Run analysis
    python CNA_select_llava_batch.py --target "$TARGET" 2>&1 | tee -a "$LOG_FILE"
    
    # # Check if successful
    if [ ${PIPESTATUS[0]} -eq 0 ]; then
        echo "=== $TARGET analysis completed at: $(date) ===" | tee -a "$LOG_FILE"
    else
        echo "!!! $TARGET analysis failed at: $(date) !!!" | tee -a "$LOG_FILE"
    fi
    
    # # Wait a bit to avoid resource conflicts
    sleep 2
done

# # End time
echo "" | tee -a "$LOG_FILE"
echo "=== Batch analysis completed at: $(date) ===" | tee -a "$LOG_FILE"
echo "All analysis results saved to corresponding JSON files" | tee -a "$LOG_FILE"