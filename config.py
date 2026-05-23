from __future__ import annotations

import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent
HOME_ROOT = Path(os.getenv("HOME_ROOT", "your path /"))
os.environ.setdefault("HOME_ROOT", str(HOME_ROOT))

# Semantic aliases for code that treats the same base storage differently.
MODEL_ROOT = HOME_ROOT
DATA_ROOT = HOME_ROOT
TOOL_DATASET_ROOT = Path(os.getenv("TOOL_DATASET_ROOT", str(REPO_ROOT / "self_built_tool_dataset")))



LLAVA_15_7B_HF = str(HOME_ROOT / "llava-1.5-7b-hf") # https://huggingface.co/liuhaotian/llava-v1.5-7b
LLAVA_BENCH_IN_THE_WILD = str(HOME_ROOT / "llava-bench-in-the-wild") # https://huggingface.co/datasets/lmms-lab/llava-bench-in-the-wild, case study data

OPERA_ROOT = str(Path(os.getenv("OPERA_ROOT", HOME_ROOT / "code" / "OPERA")))
SHIKRA_REPO_ROOT = str(Path(os.getenv("SHIKRA_REPO_ROOT", HOME_ROOT / "code" / "shikra")))

INSTRUCTBLIP_VICUNA_7B = str(HOME_ROOT / "instructblip-vicuna-7b") #https://huggingface.co/Salesforce/instructblip-vicuna-7b
INSTRUCTBLIP_FLAN_T5_XL = str(HOME_ROOT / "instructblip-flan-t5-xl")

SHIKRA_7B = str(HOME_ROOT / "shikra-7b") # https://huggingface.co/shikras/shikra-7b-delta-v1, need merge

COCO_VAL2014 = str(HOME_ROOT / "val2014")
COCO_ANNOTATIONS_ROOT = str(HOME_ROOT / "annotations_trainval2014" / "annotations")
COCO_VAL2014_ANNOTATIONS = str(
    HOME_ROOT / "annotations_trainval2014" / "annotations" / "instances_val2014.json"
)

POPE_RANDOM_JSON = str(HOME_ROOT / "pope_coco" / "coco_pope_random.json")
POPE_POPULAR_JSON = str(HOME_ROOT / "pope_coco" / "coco_pope_popular.json")
POPE_ADVERSARIAL_JSON = str(HOME_ROOT / "pope_coco" / "coco_pope_adversarial.json")

MMHAL_IMAGES = str(HOME_ROOT / "MMHal-Bench" / "images")
HALLUSIONBENCH_JSON = str(HOME_ROOT / "HallusionBench" / "HallusionBench.json")
HALLUSIONBENCH_IMAGES = str(HOME_ROOT / "HallusionBench" / "hallusion_bench")

MMMU_DATASETS = str(HOME_ROOT / "MMMU_Datasets")
MMMU_CONFIG = str(HOME_ROOT / "MMMU" / "mmmu" / "configs" / "llava1.5.yaml")

# ============= Output Directories =============
# These directories are created automatically at runtime

# Experiment results and outputs
RESULTS_DIR = str(REPO_ROOT / "results")
CASE_STUDY_DIR = str(REPO_ROOT / "case_study")
INFER_DIR = str(REPO_ROOT / "infer_dir")
MMMU_OUT_DIR = str(REPO_ROOT / "mmmu_out")
CHAIR_OUT_DIR = str(REPO_ROOT / "chair_out")
HALLUSION_BENCH_TEMP_DIR = str(REPO_ROOT / "hallusion_bench_temp")


def ensure_output_dirs():
    """Automatically create all output directories if they don't exist."""
    import os
    for dir_path in [RESULTS_DIR, CASE_STUDY_DIR, INFER_DIR, MMMU_OUT_DIR, CHAIR_OUT_DIR, HALLUSION_BENCH_TEMP_DIR]:
        os.makedirs(dir_path, exist_ok=True)
