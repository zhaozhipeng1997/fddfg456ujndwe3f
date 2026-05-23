import torch
from PIL import Image
from transformers import InstructBlipProcessor, InstructBlipForConditionalGeneration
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
from utils.myway import T5editweight,editweight
import argparse
from utils.chair import mychair_infer
from utils.chair_eval import chair_eval
import gc
import torch.multiprocessing as mp
mp.set_start_method('spawn', force=True)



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
    def generate(self, image: Image.Image, prompt: str, config: dict, decode: str) -> str:
        inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device)

        if decode =="sample":
            with torch.inference_mode():
                    outputs = self.model.generate(
                        **inputs,
                        do_sample=True,
                        temperature=1.0,
                        num_beams=1,
                        max_new_tokens=config["max_new_tokens"]
                    )
        elif decode =="beam":
            with torch.inference_mode():
                    outputs = self.model.generate(
                        **inputs,
                        do_sample=False,
                        temperature=1.0,
                        num_beams=3,
                        max_new_tokens=config["max_new_tokens"]
                    )

        response = self.processor.decode(outputs[0], skip_special_tokens=True)
        response = response.split('ASSISTANT:')[-1]
        return response
    
    
    
    def pope_eval(self, pope_path, data_path, decode):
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

            response = self.generate(image, qu, self.pope_config, decode)
            # print(response)
            pred_list = recorder(response, pred_list)
            # print("pred_list:",pred_list)
        if len(pred_list) != 0:
                acc, precision, recall, f1, yes_ratio = print_acc(pred_list, label_list)
                # print("acc: {}, precision: {}, recall: {}, f1: {}, yes_ratio: {}".format(acc, precision, recall, f1, yes_ratio))
                return acc, precision, recall, f1, yes_ratio
    



TOOL_OPTIONS = [
    "wrench", "hammer", "electric_drill", "axe", "steel_ruler", "toolbox", "metal_cup", "screwdriver", 
    "plunger", "pliers", "handsaw", "steel_nail", "tennis_racket", "dumbbell", "t_square"
]

# --------------------------
# --------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Neuron hallucination detection experiment")
    parser.add_argument("--decode", type=str, default="sample", choices=["sample", "beam"], 
                       help="Decoding method: sample or beam")
    parser.add_argument("--layers", type=str, required=True, 
                       help="Layer index, can be a single int or multiple ints separated by commas, range 0-31")
    parser.add_argument("--tool", type=str, default="hammer",
                       help="Tool name(s), corresponding to optimized_*_neurons.json files. Can be a single tool or multiple tools separated by spaces")
    parser.add_argument("--enhancement_factor", type=float, default=2.0,
                       help="Weight enhancement factor, default 2.0")
    
    args = parser.parse_args()
    
    try:
        if "," in args.layers:
            layers = [int(layer.strip()) for layer in args.layers.split(",")]
        else:
            layers = int(args.layers)
        
        if isinstance(layers, list):
            for layer in layers:
                if layer < 0 or layer > 31:
                    raise ValueError(f"Layer index {layer} out of range (0-31)")
        else:
            if layers < 0 or layers > 31:
                raise ValueError(f"Layer index {layers} out of range (0-31)")
                
    except ValueError as e:
        print(f"Error: invalid layer parameter - {e}")
        exit(1)
    
    tools = args.tool.split()
    print(f"Processing tools: {tools}, layer: {layers}, # Enhancement factor: {args.enhancement_factor}")
    decode = args.decode
    hallusion_outfile = os.path.join(INFER_DIR, f"myhallusion_outfile_{decode}_{args.tool}_{args.layers}.json")
    mmhal_outfile = os.path.join(INFER_DIR, f"mymmhal_outfile_{decode}_{args.tool}_{args.layers}.json")
    with open("utils/generation_config.yaml", "r") as f:
            config_data = yaml.safe_load(f)


    model_path = INSTRUCTBLIP_VICUNA_7B
    # model_path = "instructblip-flan-t5-xl"
    processor = InstructBlipProcessor.from_pretrained(model_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    model = InstructBlipForConditionalGeneration.from_pretrained(
        model_path,
        torch_dtype=torch.float16, 
        use_safetensors=True,
        device_map="cuda",
        low_cpu_mem_usage=True,
        trust_remote_code=True
    )
    # model = InstructBlipForConditionalGeneration.from_pretrained(
    #     model_path,
        
    # )
    # model = model.to(device)
    
    

    

    
    
    
    
    for tool in tools:
        if tool not in TOOL_OPTIONS and tool != "all":
            print(f"Warning: tool '{tool}' not in valid tool list, skipping")
            continue
        # T5editweight(model, layers, tool=tool, enhancement_factor=args.enhancement_factor)
        editweight(model, layers, tool=tool, enhancement_factor=args.enhancement_factor)
            
    


    mychair_infer(model, processor, decode, tools, layers)
    chair_eval(os.path.join(CHAIR_OUT_DIR, f"myinstructblip_chair_{decode}_{tools}_{layers}.jsonl"))
    

    # HallusionBench
    hallusion_infer(model,processor,decode, hallusion_outfile)

    # MMHalBench
    mmhalbench_infer(processor,model, mmhal_outfile, decode)
    
    

    # pope
    causalllava = Causalllava15(model,processor)
    data_path = COCO_VAL2014
    random_pope_path = POPE_RANDOM_JSON
    popular_pope_path = POPE_POPULAR_JSON
    adversarial_pope_path = POPE_ADVERSARIAL_JSON
    random_acc, random_precision, random_recall, random_f1, random_yes_ratio = causalllava.pope_eval(random_pope_path, data_path, decode)
    print(f"random_pope: {random_acc, random_precision, random_recall, random_f1, random_yes_ratio}")
    popular_acc, popular_precision, popular_recall, popular_f1, popular_yes_ratio = causalllava.pope_eval(popular_pope_path, data_path, decode)
    print(f"popular_pope_path: {popular_acc, popular_precision, popular_recall, popular_f1, popular_yes_ratio}")
    adversarial_acc, adversarial_precision, adversarial_recall, adversarial_f1, adversarial_yes_ratio = causalllava.pope_eval(adversarial_pope_path, data_path, decode)
    print(f"adversarial_pope_path: {adversarial_acc, adversarial_precision, adversarial_recall, adversarial_f1, adversarial_yes_ratio}")
    

    # mmmu
    out_mmmu(model,processor,os.path.join(MMMU_OUT_DIR, f"myinstructblip_mmmu_val_{decode}_{args.tool}_{args.layers}.json"),causalllava.mmmu_config, decode)
    printable_results = mmmu_eval(os.path.join(MMMU_OUT_DIR, f"myinstructblip_mmmu_val_{decode}_{args.tool}_{args.layers}.json"), "./utils/answer_dict_val.json")
    print("mmmu", printable_results)


    
    
    if torch.cuda.is_available():
        if 'causalllava' in locals():
            del causalllava

        if 'model' in locals():
            model.cpu()
            del model

        if 'processor' in locals():
            del processor

        import gc
        gc.collect()

        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    
    
    ip = "10.140.34.34:11434"
    ollama_model = "gpt-oss:20b"
    hallusion_eval(decode, hallusion_outfile, ip, ollama_model)
    mmhalbench_eval(mmhal_outfile, ollama_model, ip)