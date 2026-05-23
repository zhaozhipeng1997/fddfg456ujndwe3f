# Overview

This is a research codebase for studying error trade-offs in vision-language models (LVLMs). The core idea is to use category-targeted neuron editing to probe how different types of hallucination — language hallucination (LH) and visual illusion (VI) — respond to weight-level interventions. The codebase supports experiments across three model architectures (InstructBLIP, LLaVA-1.5, Shikra) and multiple benchmarks (POPE, CHAIR, MMMU, HallusionBench, MMHal-Bench), with configurable layer selection, decoding strategies, and neuron enhancement factors. It also includes a self-built tool dataset with 15 object categories organized by shape similarity, material similarity, scene sharing, and tool classification, used for neuron importance analysis via CLIP-filtered activation comparisons.


# Required Datasets

- **HallusionBench dataset**
  - Download from: https://huggingface.co/datasets/lmms-lab/HallusionBench
- **MMHalBench dataset**
  - Download from: https://huggingface.co/datasets/Shengcao1006/MMHal-Bench
- **CHAIR dataset**
  - Download from: http://images.cocodataset.org/annotations/annotations_trainval2014.zip
  - Download from: http://images.cocodataset.org/zips/val2014.zip
- **POPE dataset**
  - Download from: https://huggingface.co/datasets/lmms-lab/POPE
- **MMMU dataset**
  - Download from: https://huggingface.co/datasets/MMMU/MMMU

# LLM Evaluation Tool

HallusionBench and MMHalBench rely on a third-party LLM for auxiliary evaluation, which requires either a locally deployed LLM service or an LLM API. This project uses the **Ollama + gpt-oss:20b** setup.

# Hardware Requirements

- At least one NVIDIA RTX 4090 GPU with 24GB VRAM

# Environment Installation

Install the required Python dependencies and install the local transformers package:

```bash
pip install -r requirements.txt
```
## Configuration Setup

From the repository root, extract and index the neurons from each layer of the VLM by running:

```bash
cd instructblip && \
python CNA_select_InstructBLIP_batch.py && \
cd ../llava && \
python CNA_select_llava_batch.py && \
cd ../shikra && \
python CNA_select_shikra_batch.py
```

Before running the experiments, configure the dataset and model paths in `config.py`.

Open `config.py` and update the paths to match your local file system. The example values below are placeholders and should be replaced with your actual paths:

```bash
vim config.py
```

```bash
LLAVA_15_7B_HF = str(HOME_ROOT / "llava-1.5-7b-hf") # https://huggingface.co/liuhaotian/llava-v1.5-7b
LLAVA_BENCH_IN_THE_WILD = str(HOME_ROOT / "llava-bench-in-the-wild") # https://huggingface.co/datasets/lmms-lab/llava-bench-in-the-wild, case study data

INSTRUCTBLIP_VICUNA_7B = str(HOME_ROOT / "instructblip-vicuna-7b") #https://huggingface.co/Salesforce/instructblip-vicuna-7b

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
```


## Run the Project

From the repository root, run the main script to execute both the baseline and custom experiments:

```bash
chmod +x run.sh
./run.sh
```
