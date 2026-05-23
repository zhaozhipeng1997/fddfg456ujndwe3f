import torch
from PIL import Image
from transformers import InstructBlipProcessor, InstructBlipForConditionalGeneration
from transformers import BitsAndBytesConfig
import numpy as np
import matplotlib.pyplot as plt

import json
from tqdm import tqdm
import matplotlib.pyplot as plt
import random
import os
import csv
from contextlib import nullcontext
from transformers import BitsAndBytesConfig
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import (
    CHAIR_OUT_DIR,
    COCO_VAL2014,
    INFER_DIR,
    INSTRUCTBLIP_VICUNA_7B,
    MMMU_OUT_DIR,
    POPE_ADVERSARIAL_JSON,
    POPE_POPULAR_JSON,
    POPE_RANDOM_JSON,
)
from utils.pope import pope_eval, recorder, print_acc
from utils.pope_loader import POPEDataSet
from utils.mmmu import mmmu_eval, out_mmmu, out_mymmmu
from utils.hallusionbench import hallusion_infer, hallusion_eval
from utils.mmhalbench import mmhalbench_infer, mmhalbench_eval
import yaml
from utils.chair import chair_infer
from utils.chair_eval import chair_eval
# os.environ["TOKENIZERS_PARALLELISM"] = "false"
# os.environ["HF_HOME"] = "hf_cache"
# os.environ["HUGGINGFACE_HUB_CACHE"] = "hf_cache"

sed = 1339
random.seed(sed)
np.random.seed(sed)
torch.manual_seed(sed)
torch.cuda.manual_seed_all(sed)


plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = [
    'Noto Sans CJK JP',
]
plt.rcParams['axes.unicode_minus'] = False



device = "cuda" if torch.cuda.is_available() else "cpu"

class Causalllava15:
    def __init__(self, model,processor):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model
        self.processor = processor
        with open("utils/generation_config.yaml", "r") as f:
            config_data = yaml.safe_load(f)
            self.pope_config = config_data["pope"]
            self.mmmu_config = config_data["mmmu"]
    def generate(self, image: Image.Image, prompt: str, config: dict) -> str:
        
        inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device)

        with torch.inference_mode():
                outputs = self.model.generate(
                    **inputs,
                    do_sample=config["do_sample"],
                    temperature=config["temperature"],
                    num_beams=config["num_beams"],
                    max_new_tokens=config["max_new_tokens"]
                )

        response = self.processor.decode(outputs[0], skip_special_tokens=True)
        return response
    
    
    
    def pope_eval(self, pope_path, data_path):
        pope_dataset = POPEDataSet(
            pope_path=pope_path, 
            data_path=data_path
        )
        pope_loader = torch.utils.data.DataLoader(
            pope_dataset, 
            batch_size=1, 
            shuffle=False, 
            num_workers=2,
            persistent_workers=True,
            drop_last=False
        )

        pred_list, label_list = [], []
        for batch_id, data in tqdm(enumerate(pope_loader), total=len(pope_loader)):
            image_path = data["image_path"]
            image = Image.open(image_path[0]).convert('RGB')
            qu = data["query"]
            label = data["label"]
            label_list.append(int(label.cpu().detach()[0].item()))
            # print("label_list:",label_list)

            response = self.generate(image, qu, self.pope_config)
            # print(response)
            pred_list = recorder(response, pred_list)
            # print("pred_list:",pred_list)
        if len(pred_list) != 0:
                acc, precision, recall, f1, yes_ratio = print_acc(pred_list, label_list)
                # print("acc: {}, precision: {}, recall: {}, f1: {}, yes_ratio: {}".format(acc, precision, recall, f1, yes_ratio))
                return acc, precision, recall, f1, yes_ratio
    



# --------------------------
# --------------------------
if __name__ == "__main__":
    decode = "sample"
    hallusion_outfile = os.path.join(INFER_DIR, f"hallusion_outfile_{decode}.json")
    mmhal_outfile = os.path.join(INFER_DIR, f"mmhal_outfile_{decode}.json")
    with open("utils/generation_config.yaml", "r") as f:
            config_data = yaml.safe_load(f)

    # model_path = "instructblip-flan-t5-xl"
    model_path = INSTRUCTBLIP_VICUNA_7B
    #

    device = "cuda" if torch.cuda.is_available() else "cpu"
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4"
    )
    
    model = InstructBlipForConditionalGeneration.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        torch_dtype=torch.float16,
        device_map="auto",
    )
    model.eval()
    torch.backends.cudnn.benchmark = True

    processor = InstructBlipProcessor.from_pretrained(model_path)

    # chair
    chair_infer(model, processor, decode)
    chair_eval(os.path.join(CHAIR_OUT_DIR, f"instructblip_chair_{decode}.jsonl"))


    # HallusionBench
    hallusion_infer(model,processor,decode, hallusion_outfile)

    # MMHalBench
    mmhalbench_infer(processor,model, mmhal_outfile, decode)
    
    # # pope
    causalllava = Causalllava15(model,processor)
    data_path = COCO_VAL2014
    random_pope_path = POPE_RANDOM_JSON
    popular_pope_path = POPE_POPULAR_JSON
    adversarial_pope_path = POPE_ADVERSARIAL_JSON
    random_acc, random_precision, random_recall, random_f1, random_yes_ratio = causalllava.pope_eval(random_pope_path, data_path)
    print(f"random_pope: {random_acc, random_precision, random_recall, random_f1, random_yes_ratio}")
    popular_acc, popular_precision, popular_recall, popular_f1, popular_yes_ratio = causalllava.pope_eval(popular_pope_path, data_path)
    print(f"popular_pope_path: {popular_acc, popular_precision, popular_recall, popular_f1, popular_yes_ratio}")
    adversarial_acc, adversarial_precision, adversarial_recall, adversarial_f1, adversarial_yes_ratio = causalllava.pope_eval(adversarial_pope_path, data_path)
    print(f"adversarial_pope_path: {adversarial_acc, adversarial_precision, adversarial_recall, adversarial_f1, adversarial_yes_ratio}")
    

    # mmmu
    out_mmmu(model,processor,os.path.join(MMMU_OUT_DIR, f"instructblip_mmmu_val_{decode}.json"),causalllava.mmmu_config, decode)
    printable_results = mmmu_eval(os.path.join(MMMU_OUT_DIR, f"instructblip_mmmu_val_{decode}.json"), "./utils/answer_dict_val.json")
    print("mmmu", printable_results)


    del model,processor,causalllava
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    
    
    ip = "localhost:11434"
    ollama_model = "gpt-oss:20b"
    hallusion_eval(decode, hallusion_outfile, ip, ollama_model)
    mmhalbench_eval(mmhal_outfile, ollama_model, ip)