#!/bin/sh
source ~/anaconda3/etc/profile.d/conda.sh
conda activate hallucination_env

# # Define tool list
TOOLS=("wrench" "hammer" "electric_drill" "axe" "steel_ruler" "toolbox" "metal_cup" "screwdriver" "plunger" "pliers" "handsaw" "steel_nail" "tennis_racket" "dumbbell" "t_square")

# # Decoding methods
DECODES=("sample" "beam")

# # Scientifically designed layer combinations
# 1. # Single layer test (key layers)
SINGLE_LAYERS=(0 8 16 24 31)

# 2. # Low layer combination (0-7)
LOW_LAYERS="0,1,2,3,4,5,6,7"

# 3. # Mid layer combination (8-15, 16-23)
MID_LAYERS_1="8,9,10,11,12,13,14,15"
MID_LAYERS_2="16,17,18,19,20,21,22,23"

# 4. # High layer combination (24-31)
HIGH_LAYERS="24,25,26,27,28,29,30,31"

# 5. # Full layer combination
ALL_LAYERS="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31"

# # Create results directory
mkdir -p results/nonbaseline

# # Stop ollama service
ollama stop gpt-oss:20b

# # Test function
test_combination() {
    local layers=$1
    local tool=$2
    local decode=$3
    local enhancement=$4
    
    echo "=========================================="
    echo "Test: layers=$layers, tool=$tool, decode=$decode, enhance=$enhancement"
    echo "=========================================="
    
    # # Generate output filename
    local layer_str=$(echo $layers | tr ',' '_')
    local output_file="results/nonbaseline/${tool}_${layer_str}_${decode}_enhance${enhancement}.txt"
    
    # # Execute test
    python my_llava.py --layers "$layers" --tool "$tool" --decode "$decode" --enhancement_factor "$enhancement" > "$output_file" 2>&1
    
    echo "Test completed, results saved to: $output_file"
    echo
}

# # Enhancement factor
ENHANCEMENT=2.0

# # Phase 1: # Single key layer test
for decode in "${DECODES[@]}"; do
    for tool in "${TOOLS[@]}"; do
        for layer in "${SINGLE_LAYERS[@]}"; do
            test_combination "$layer" "$tool" "$decode" "$ENHANCEMENT"
        done
    done
done

# # Phase 2: # Layer group combination test
for decode in "${DECODES[@]}"; do
    for tool in "${TOOLS[@]}"; do
        test_combination "$LOW_LAYERS" "$tool" "$decode" "$ENHANCEMENT"
        test_combination "$MID_LAYERS_1" "$tool" "$decode" "$ENHANCEMENT"
        test_combination "$MID_LAYERS_2" "$tool" "$decode" "$ENHANCEMENT"
        test_combination "$HIGH_LAYERS" "$tool" "$decode" "$ENHANCEMENT"
    done
done

# # Phase 3: # Full-layer test (selective, due to long runtime)
for decode in "${DECODES[@]}"; do
    # # Select several representative tools for full-layer test
    REPRESENTATIVE_TOOLS=("hammer" "screwdriver" "wrench" "electric_drill")
    for tool in "${REPRESENTATIVE_TOOLS[@]}"; do
        test_combination "$ALL_LAYERS" "$tool" "$decode" "$ENHANCEMENT"
    done
done

echo "All tests complete!"