#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RESULT_DIR="$ROOT_DIR/results"

mkdir -p "$RESULT_DIR/instructblip" "$RESULT_DIR/llava" "$RESULT_DIR/shikra"

run_python() {
	local workdir="$1"
	local script_name="$2"
	shift 2

	(
		cd "$ROOT_DIR/$workdir"
		python "$script_name" "$@"
	)
}

run_baseline_experiments() {
	echo "=== Running baseline experiments ==="

	# instructblip
	run_python instructblip baseline_sample.py > "$RESULT_DIR/instructblip/baseline_sample.txt"
	run_python instructblip baseline_beam.py > "$RESULT_DIR/instructblip/baseline_beam.txt"
	run_python instructblip baseline_vcd.py > "$RESULT_DIR/instructblip/baseline_vcd.txt"
	run_python instructblip baseline_opera.py > "$RESULT_DIR/instructblip/baseline_opera.txt"
	run_python instructblip baseline_AGLA.py > "$RESULT_DIR/instructblip/baseline_AGLA.txt"
	run_python instructblip baseline_SID.py > "$RESULT_DIR/instructblip/baseline_SID.txt"
	run_python instructblip baseline_ICD.py > "$RESULT_DIR/instructblip/baseline_ICD.txt"

	# llava
	run_python llava llava_baseline_sample.py > "$RESULT_DIR/llava/baseline_sample.txt"
	run_python llava llava_baseline_beam.py > "$RESULT_DIR/llava/baseline_beam.txt"
	run_python llava llava_baseline_vcd.py > "$RESULT_DIR/llava/baseline_vcd.txt"
	run_python llava llava_baseline_opera.py > "$RESULT_DIR/llava/baseline_opera.txt"
	run_python llava baseline_AGLA.py > "$RESULT_DIR/llava/baseline_AGLA.txt"
	run_python llava llava_baseline_SID.py > "$RESULT_DIR/llava/baseline_SID.txt"
	run_python llava llava_baseline_ICD.py > "$RESULT_DIR/llava/baseline_ICD.txt"

	# shikra
	run_python shikra baseline_sample.py > "$RESULT_DIR/shikra/baseline_sample.txt"
	run_python shikra baseline_beam.py > "$RESULT_DIR/shikra/baseline_beam.txt"
	run_python shikra baseline_opera.py > "$RESULT_DIR/shikra/baseline_opera.txt"
	run_python shikra baseline_SID.py > "$RESULT_DIR/shikra/baseline_SID.txt"
	run_python shikra baseline_ICD.py > "$RESULT_DIR/shikra/baseline_ICD.txt"
}

run_my_experiments() {
	echo "=== Running my experiments ==="

	run_python instructblip my_instructblip.py > "$RESULT_DIR/instructblip/my_instructblip.txt"
	run_python llava my_llava.py > "$RESULT_DIR/llava/my_llava.txt"
	run_python shikra my_shikra.py > "$RESULT_DIR/shikra/my_shikra.txt"
}

main() {
	run_baseline_experiments
	run_my_experiments
}

main "$@"
