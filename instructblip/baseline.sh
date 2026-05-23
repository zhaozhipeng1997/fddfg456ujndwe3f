source ~/anaconda3/etc/profile.d/conda.sh
#conda activate neural &&
##ollama stop gpt-oss:20b &&
#python baseline_sample.py > results/baseline_smaple.txt &&
#python hallu_mmhal_eval.py --decode sample >> results/baseline_smaple.txt &&
#ollama stop gpt-oss:20b &&
#python baseline_beam.py > results/baseline_beam.txt &&
#python hallu_mmhal_eval.py --decode beam >> results/baseline_beam.txt &&
#ollama stop gpt-oss:20b &&
#python baseline_vcd.py > results/baseline_vcd.txt &&
#python hallu_mmhal_eval.py --decode vcd >> results/baseline_vcd.txt
#conda activate opera &&
#python baseline_opera.py > results/baseline_opera.txt &&
#conda activate hallucination_env &&
#python baseline_AGLA.py > results/baseline_AGLA.txt &&
conda activate SID &&
#python baseline_SID.py > results/baseline_SID.txt &&
python baseline_ICD.py > results/baseline_ICD.txt
