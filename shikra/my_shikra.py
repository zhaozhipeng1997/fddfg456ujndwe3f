import torch
from PIL import Image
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
from config import COCO_VAL2014, INFER_DIR, POPE_ADVERSARIAL_JSON, POPE_POPULAR_JSON, POPE_RANDOM_JSON, SHIKRA_7B, SHIKRA_REPO_ROOT
from utils.pope import pope_eval, recorder, print_acc
from utils.pope_loader import POPEDataSet
from utils.mmmu import mmmu_eval, out_mmmu, out_mymmmu
from utils.hallusionbench import hallusion_infer, hallusion_eval
from utils.mmhalbench import mmhalbench_infer, mmhalbench_eval
import yaml
from utils.myway import editweight
import argparse
from utils.chair import mychair_infer
from utils.chair_eval import chair_eval
import gc
import torch.multiprocessing as mp
mp.set_start_method('spawn', force=True)
REPO_ROOT = SHIKRA_REPO_ROOT
import sys
sys.path.insert(0, str(REPO_ROOT))
import sys, pathlib
import mllm.dataset.process_function
from mmengine import Config
from mllm.dataset.process_function import PlainBoxFormatter
from mllm.dataset.builder import prepare_interactive
from mllm.models.builder.build_shikra import load_pretrained_shikra
from mllm.dataset.utils.transform import expand2square, box_xyxy_expand2square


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
    def __init__(self, model,preprocessor,model_args,tokenizer):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model
        self.preprocessor = preprocessor
        self.model_args = model_args
        self.tokenizer = tokenizer
        with open("utils/generation_config.yaml", "r") as f:
            config_data = yaml.safe_load(f)
            self.pope_config = config_data["pope"]
            self.mmmu_config = config_data["mmmu"]
    def generate(self, pil_img: Image.Image, prompt: str, config: dict, decode: str) -> str:
        if decode == "sample":
            prompt = prompt[0]
            ds = prepare_interactive(self.model_args, self.preprocessor)
            ds.set_image(expand2square(pil_img))
            ds.append_message(role=ds.roles[0], message=prompt, boxes=[], boxes_seq=[])
            model_inputs = ds.to_model_input()
            model_inputs["images"] = model_inputs["images"].half().cuda()

            gen_kwargs = dict(
                use_cache=True,
                do_sample=False,
                max_new_tokens=128,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            torch.cuda.synchronize()
            with torch.inference_mode():
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    output_ids = self.model.generate(**model_inputs, **gen_kwargs)

            response = self.tokenizer.batch_decode(
                output_ids[:, model_inputs["input_ids"].shape[1]: ], skip_special_tokens=True)[0]
        elif decode == "beam":
            prompt = prompt[0]
            ds = prepare_interactive(self.model_args, self.preprocessor)
            ds.set_image(expand2square(pil_img))
            ds.append_message(role=ds.roles[0], message=prompt, boxes=[], boxes_seq=[])
            model_inputs = ds.to_model_input()
            model_inputs["images"] = model_inputs["images"].half().cuda()

            gen_kwargs = dict(
                use_cache=True,
                do_sample=False,
                max_new_tokens=128,
                num_beams=3,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            torch.cuda.synchronize()
            with torch.inference_mode():
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    output_ids = self.model.generate(**model_inputs, **gen_kwargs)

            response = self.tokenizer.batch_decode(
                output_ids[:, model_inputs["input_ids"].shape[1]: ], skip_special_tokens=True)[0]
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


    model_path = SHIKRA_7B
    load_8bit = False

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_args = Config(dict(
        type="shikra", version="v1",
        model_name_or_path=model_path,
        vision_tower="openai/clip-vit-large-patch14",
        mm_vision_select_layer=-2,
        image_token_len=256,
        is_multimodal=True,
        mm_use_im_start_end=True,
        conv_template="vicuna_v1.1",
        target_processor=dict(
            boxes=dict(type='PlainBoxFormatter'),
        ),
        cache_dir=None,
        freeze_backbone=False,
        model_max_length=128,
        freeze_mm_mlp_adapter=False,
        mm_vision_select_feature="patch",
        num_query=256,
        pretrain_mm_mlp_adapter=None,
        tune_mm_mlp_adapter=False,
        sep_image_conv_front=False,
        conv_args=dict(
            conv_template="vicuna_v1.1",
            conv_system_msg=None,
            use_conv_prompt=True,
        ),
        process_func_args=dict(
            conv=dict(type="ShikraConvProcess"),
            target=dict(type="BoxFormatProcess"),
            text=dict(type="ShikraTextProcess"),
            image=dict(type="ShikraImageProcessor"),
        )


    ))
    train_args = Config(dict(fp16=True, bf16=False, device="cuda", fsdp=None))

    quant_cfg = ({ "quantization_config":
                BitsAndBytesConfig(load_in_8bit=True), "device_map": "auto" } if load_8bit else {})

    print("Loading model …")
    model, preprocessor = load_pretrained_shikra(model_args, train_args, **quant_cfg)

    from mllm.dataset.process_function import prepare_target_processor
    model, preprocessor = prepare_target_processor(model, preprocessor, model_args, train_args)

    if not getattr(model, "is_quantized", False):
        model.to(dtype=torch.float16, device="cuda")
    tokenizer = preprocessor["text"]
    
    

    

    
    
    
    
    for tool in tools:
        if tool not in TOOL_OPTIONS and tool != "all":
            print(f"Warning: tool '{tool}' not in valid tool list, skipping")
            continue
        # T5editweight(model, layers, tool=tool, enhancement_factor=args.enhancement_factor)
        editweight(model, layers, tool=tool, enhancement_factor=args.enhancement_factor)
            
    


    mychair_infer(model,preprocessor,model_args,tokenizer, decode, tools, layers)
    chair_eval(os.path.join("chair_out", f"myshikra_chair_{decode}_{tools}_{layers}.jsonl"))
    

    # HallusionBench
    # hallusion_infer(model,processor,decode, hallusion_outfile)

    # MMHalBench
    # mmhalbench_infer(processor,model, mmhal_outfile, decode)
    
    

    # pope
    causalllava = Causalllava15(model,preprocessor,model_args,tokenizer)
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
    out_mmmu(model,preprocessor,model_args,tokenizer,f"mmmu_out/myshikra_mmmu_val_{decode}_{args.tool}_{args.layers}.json",causalllava.mmmu_config, decode)
    printable_results = mmmu_eval(f"mmmu_out/myshikra_mmmu_val_{decode}_{args.tool}_{args.layers}.json", "./utils/answer_dict_val.json")
    print("mmmu", printable_results)


    
    
    # if torch.cuda.is_available():
    #     if 'causalllava' in locals():
    #         del causalllava

    #     if 'model' in locals():
    #         model.cpu()
    #         del model

    #     if 'processor' in locals():
    #         del processor

    #     import gc
    #     gc.collect()

    #     torch.cuda.empty_cache()
    
    
    # ip = "10.140.34.34:11434"
    # ollama_model = "gpt-oss:20b"
    # hallusion_eval(decode, hallusion_outfile, ip, ollama_model)
    # mmhalbench_eval(mmhal_outfile, ollama_model, ip)