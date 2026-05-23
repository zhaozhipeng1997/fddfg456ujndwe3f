#!/bin/bash

# # Default target object list (modify to select which targets to run)
SELECTED_TARGETS=(
    "hammer"
    "wrench"
    "electric_drill"
    "screwdriver"
    "pliers"
    "handsaw"
    "axe"
    # "plunger"
    # "tennis_racket"
    # "dumbbell"
    # "t_square"
    # "steel_ruler"
    # "metal_cup"
    # "toolbox"
    # "iron_nail"
)

# # If command-line arguments are provided, use them as target objects
if [ $# -gt 0 ]; then
    SELECTED_TARGETS=("$@")
fi

# # Log file
LOG_FILE="selected_analysis_$(date +%Y%m%d_%H%M%S).log"

# # Start time
echo "=== Selective analysis started at: $(date) ===" | tee -a "$LOG_FILE"
echo "Target objects for analysis: ${SELECTED_TARGETS[*]}" | tee -a "$LOG_FILE"

# # Iterate over selected target objects
for TARGET in "${SELECTED_TARGETS[@]}"; do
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
echo "=== Selective analysis completed at: $(date) ===" | tee -a "$LOG_FILE"
echo "Analysis results saved to corresponding JSON files" | tee -a "$LOG_FILE"
echo "Detailed log available at: $LOG_FILE" | tee -a "$LOG_FILE"