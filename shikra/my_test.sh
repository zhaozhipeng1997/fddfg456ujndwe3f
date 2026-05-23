#!/bin/sh
source ~/anaconda3/etc/profile.d/conda.sh
conda activate shikra

# # Core tool list
CORE_TOOLS=("hammer" "screwdriver" "wrench" "electric_drill" "axe")

# # Decoding methods
DECODES=("beam")

# # Scientifically designed layer combinations
# 1. # Single key layer test (distributed across different depths)
KEY_LAYERS=(0 8 16 24 31)

# 2. # Layer group combinations
LOW_LAYERS="0,1,2,3,4,5,6,7"          # # Low layers 0-7
MID_LAYERS="8,9,10,11,12,13,14,15"     # # Mid layers 1 8-15
MID_HIGH_LAYERS="16,17,18,19,20,21,22,23" # # Mid layers 2 16-23
HIGH_LAYERS="24,25,26,27,28,29,30,31"  # # High layers 24-31

# 3. # Full layer combination
ALL_LAYERS="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31"

# # Create results directory
mkdir -p "results/combined_test"

# # Stop ollama service
ollama stop gpt-oss:20b

# # Ensure no leftover nonbaseline processes and GPU memory
echo "# Clean specific non-baseline Python processes and GPU memory..."
# # Only kill specific nonbaseline processes
pkill -f "python.*nonbaseline" || true

# # Safer approach: only kill specific processes, not all GPU processes
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader | while IFS=, read pid process_name; do
        # # Only target specific process names for cleanup
        if [ -n "$pid" ] && [ -n "$process_name" ] &&
           [[ "$process_name" =~ (nonbaseline|your_specific_process) ]] &&
           ps -p "$pid" > /dev/null 2>&1; then
            echo "Killing process $pid ($process_name)"
            kill -9 "$pid" 2>/dev/null || true
        fi
    done
fi

echo "Cleanup complete, preserving other important processes"

# # Thoroughly clean GPU memory
python -c "
import torch
import gc
gc.collect()
torch.cuda.empty_cache()
" 2>/dev/null || true
sleep 3

# # Calculate total task count for progress display
# # Focused test section
TOTAL_SINGLE=$(( ${#DECODES[@]} * ${#CORE_TOOLS[@]} * ${#KEY_LAYERS[@]} ))
TOTAL_LAYER_GROUPS=$(( ${#DECODES[@]} * ${#CORE_TOOLS[@]} * 4 ))
TOTAL_ALL_LAYERS=$(( ${#DECODES[@]} * 2 ))
TOTAL_FOCUSED=$(( TOTAL_SINGLE + TOTAL_LAYER_GROUPS + TOTAL_ALL_LAYERS ))

# # Full-layer test section
TOTAL_SINGLE_TOOLS=$(( ${#DECODES[@]} * ${#CORE_TOOLS[@]} ))
TOTAL_TWO_TOOLS=$(( ${#DECODES[@]} * 10 ))  # C(5,2)=10 combinations
TOTAL_THREE_TOOLS=$(( ${#DECODES[@]} * 10 )) # C(5,3)=10 combinations
TOTAL_FOUR_TOOLS=$(( ${#DECODES[@]} * 5 ))   # C(5,4)=5 combinations
TOTAL_ALL_TOOLS=${#DECODES[@]}
TOTAL_FULL_LAYER=$(( TOTAL_SINGLE_TOOLS + TOTAL_TWO_TOOLS + TOTAL_THREE_TOOLS + TOTAL_FOUR_TOOLS + TOTAL_ALL_TOOLS ))

# Total tasks
TOTAL_TASKS=$(( TOTAL_FOCUSED + TOTAL_FULL_LAYER ))

# # Resume checkpoint
CHECKPOINT_FILE="results/combined_test/.checkpoint"
COMPLETED_TASKS=0
CURRENT_TASK=0

# # If checkpoint file exists, read completed task count
if [ -f "$CHECKPOINT_FILE" ]; then
    COMPLETED_TASKS=$(cat "$CHECKPOINT_FILE")
    echo "Found checkpoint, resuming from task $((COMPLETED_TASKS + 1)) ..."
else
    echo "No checkpoint found, starting from the beginning..."
fi

# # Progress display function
show_progress() {
    local current=$1
    local total=$2
    local desc=$3
    local width=30
    local percent=$((current * 100 / total))
    local completed=$((current * width / total))
    local remaining=$((width - completed))

    printf "\r[%-*s] %3d%% (%d/%d) - %s" "$width" "$(printf '█%.0s' $(seq 1 $completed))$(printf '░%.0s' $(seq 1 $remaining))" "$percent" "$current" "$total" "$desc"
}

# # Test function
test_combination() {
    local layers=$1
    local tool=$2
    local decode=$3
    local enhancement=$4
    local test_type=$5

    CURRENT_TASK=$((CURRENT_TASK + 1))

    # # If this task is already completed (after checkpoint), skip it
    if [ $CURRENT_TASK -le $COMPLETED_TASKS ]; then
        echo "Skipping completed task [$test_type]: layer=$layers, tool=$tool, decode=$decode, enhance=$enhancement"
        return 0
    fi

    # # Check if output file already exists (fallback recovery)
    local layer_str=$(echo $layers | tr ',' '_')
    local tool_str=$(echo $tool | tr ' ' '_')
    local output_file="results/combined_test/${test_type}_${tool_str}_${layer_str}_${decode}_enhance${enhancement}.txt"
    if [ -f "$output_file" ] && [ -s "$output_file" ]; then
        echo "Skipping existing task [$test_type]: layer=$layers, tool=$tool, decode=$decode, enhance=$enhancement"
        # # Update checkpoint
        echo $CURRENT_TASK > "$CHECKPOINT_FILE"
        return 0
    fi

    echo "=========================================="
    echo "Test [$test_type]: layer=$layers, tool=$tool, decode=$decode, enhance=$enhancement"
    echo "=========================================="

    # # Show progress
    show_progress $CURRENT_TASK $TOTAL_TASKS "Running"
    echo

    # # Execute test
    python nonbaseline.py --layers "$layers" --tool "$tool" --decode "$decode" --enhancement_factor "$enhancement" > "$output_file" 2>&1
    # # Thorough cleanup: kill all Python processes and free GPU memory
    echo "# Thoroughly clean GPU memory and processes..."
    pkill -f "python.*nonbaseline" || true
    # # Use nvidia-smi to find and kill all Python processes using GPU
    if command -v nvidia-smi &> /dev/null; then
        nvidia-smi --query-compute-apps=pid --format=csv,noheader | while read pid; do
            if [ -n "$pid" ] && ps -p "$pid" > /dev/null; then
                kill -9 "$pid" 2>/dev/null || true
            fi
        done
    fi
    # # Clean GPU memory
    python -c "
import torch
import gc
gc.collect()
torch.cuda.empty_cache()
" 2>/dev/null || true
    sleep 2

    ollama stop gpt-oss:20b

    # # Update progress
    show_progress $CURRENT_TASK $TOTAL_TASKS "Completed"
    echo
    echo "Test completed, results saved to: $output_file"

    # # Save checkpoint
    echo $CURRENT_TASK > "$CHECKPOINT_FILE"
    echo "Checkpoint updated: $CURRENT_TASK/$TOTAL_TASKS"
    echo
}

# # Enhancement factor
ENHANCEMENT=2.0

echo "Starting combined test execution"
echo "Total tasks: $TOTAL_TASKS"
echo "=========================================="

# # Part 1: Focused tests
# # Phase 1: # Single key layer test
for decode in "${DECODES[@]}"; do
    for tool in "${CORE_TOOLS[@]}"; do
        for layer in "${KEY_LAYERS[@]}"; do
            test_combination "$layer" "$tool" "$decode" "$ENHANCEMENT" "single_layer"
        done
    done
done

# # Phase 2: # Layer group combination test
for decode in "${DECODES[@]}"; do
    for tool in "${CORE_TOOLS[@]}"; do
        test_combination "$LOW_LAYERS" "$tool" "$decode" "$ENHANCEMENT" "low_layers"
        test_combination "$MID_LAYERS" "$tool" "$decode" "$ENHANCEMENT" "mid_layers"
        test_combination "$MID_HIGH_LAYERS" "$tool" "$decode" "$ENHANCEMENT" "mid_high_layers"
        test_combination "$HIGH_LAYERS" "$tool" "$decode" "$ENHANCEMENT" "high_layers"
    done
done

# # Phase 3: # Full-layer test (select 1-2 representative tools)
for decode in "${DECODES[@]}"; do
    test_combination "$ALL_LAYERS" "hammer" "$decode" "$ENHANCEMENT" "all_layers_focused"
    test_combination "$ALL_LAYERS" "screwdriver" "$decode" "$ENHANCEMENT" "all_layers_focused"
done

# # Part 2: Full-layer tests
# # Phase 1: # Single-tool full-layer test
for decode in "${DECODES[@]}"; do
    for tool in "${CORE_TOOLS[@]}"; do
        test_combination "$ALL_LAYERS" "$tool" "$decode" "$ENHANCEMENT" "single_tool"
    done
done

# # Phase 2: # Two-tool combination full-layer test
for decode in "${DECODES[@]}"; do
    # hammer+screwdriver
    test_combination "$ALL_LAYERS" "hammer screwdriver" "$decode" "$ENHANCEMENT" "two_tools"
    # hammer+wrench
    test_combination "$ALL_LAYERS" "hammer wrench" "$decode" "$ENHANCEMENT" "two_tools"
    # hammer+electric_drill
    test_combination "$ALL_LAYERS" "hammer electric_drill" "$decode" "$ENHANCEMENT" "two_tools"
    # hammer+axe
    test_combination "$ALL_LAYERS" "hammer axe" "$decode" "$ENHANCEMENT" "two_tools"
    # screwdriver+wrench
    test_combination "$ALL_LAYERS" "screwdriver wrench" "$decode" "$ENHANCEMENT" "two_tools"
    # screwdriver+electric_drill
    test_combination "$ALL_LAYERS" "screwdriver electric_drill" "$decode" "$ENHANCEMENT" "two_tools"
    # screwdriver+axe
    test_combination "$ALL_LAYERS" "screwdriver axe" "$decode" "$ENHANCEMENT" "two_tools"
    # wrench+electric_drill
    test_combination "$ALL_LAYERS" "wrench electric_drill" "$decode" "$ENHANCEMENT" "two_tools"
    # wrench+axe
    test_combination "$ALL_LAYERS" "wrench axe" "$decode" "$ENHANCEMENT" "two_tools"
    # electric_drill+axe
    test_combination "$ALL_LAYERS" "electric_drill axe" "$decode" "$ENHANCEMENT" "two_tools"
done

# # Phase 3: # Three-tool combination full-layer test
for decode in "${DECODES[@]}"; do
    # hammer+screwdriver+wrench
    test_combination "$ALL_LAYERS" "hammer screwdriver wrench" "$decode" "$ENHANCEMENT" "three_tools"
    # hammer+screwdriver+electric_drill
    test_combination "$ALL_LAYERS" "hammer screwdriver electric_drill" "$decode" "$ENHANCEMENT" "three_tools"
    # hammer+screwdriver+axe
    test_combination "$ALL_LAYERS" "hammer screwdriver axe" "$decode" "$ENHANCEMENT" "three_tools"
    # hammer+wrench+electric_drill
    test_combination "$ALL_LAYERS" "hammer wrench electric_drill" "$decode" "$ENHANCEMENT" "three_tools"
    # hammer+wrench+axe
    test_combination "$ALL_LAYERS" "hammer wrench axe" "$decode" "$ENHANCEMENT" "three_tools"
    # hammer+electric_drill+axe
    test_combination "$ALL_LAYERS" "hammer electric_drill axe" "$decode" "$ENHANCEMENT" "three_tools"
    # screwdriver+wrench+electric_drill
    test_combination "$ALL_LAYERS" "screwdriver wrench electric_drill" "$decode" "$ENHANCEMENT" "three_tools"
    # screwdriver+wrench+axe
    test_combination "$ALL_LAYERS" "screwdriver wrench axe" "$decode" "$ENHANCEMENT" "three_tools"
    # screwdriver+electric_drill+axe
    test_combination "$ALL_LAYERS" "screwdriver electric_drill axe" "$decode" "$ENHANCEMENT" "three_tools"
    # wrench+electric_drill+axe
    test_combination "$ALL_LAYERS" "wrench electric_drill axe" "$decode" "$ENHANCEMENT" "three_tools"
done

# # Phase 4: # Four-tool combination full-layer test
for decode in "${DECODES[@]}"; do
    # hammer+screwdriver+wrench+electric_drill
    test_combination "$ALL_LAYERS" "hammer screwdriver wrench electric_drill" "$decode" "$ENHANCEMENT" "four_tools"
    # hammer+screwdriver+wrench+axe
    test_combination "$ALL_LAYERS" "hammer screwdriver wrench axe" "$decode" "$ENHANCEMENT" "four_tools"
    # hammer+screwdriver+electric_drill+axe
    test_combination "$ALL_LAYERS" "hammer screwdriver electric_drill axe" "$decode" "$ENHANCEMENT" "four_tools"
    # hammer+wrench+electric_drill+axe
    test_combination "$ALL_LAYERS" "hammer wrench electric_drill axe" "$decode" "$ENHANCEMENT" "four_tools"
    # screwdriver+wrench+electric_drill+axe
    test_combination "$ALL_LAYERS" "screwdriver wrench electric_drill axe" "$decode" "$ENHANCEMENT" "four_tools"
done

# # Phase 5: # All-tools full-layer test
for decode in "${DECODES[@]}"; do
    test_combination "$ALL_LAYERS" "all" "$decode" "$ENHANCEMENT" "all_tools"
done

# # Show final completion progress
echo
show_progress $TOTAL_TASKS $TOTAL_TASKS "All complete"
echo
echo "All combined tests complete! Total completed: $TOTAL_TASKS tasks"

# # Clean up checkpoint file
if [ -f "$CHECKPOINT_FILE" ]; then
    rm "$CHECKPOINT_FILE"
    echo "Checkpoint file cleaned"
fi
