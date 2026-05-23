import torch
from PIL import Image

import numpy as np
import matplotlib.pyplot as plt
import argparse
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

from config import CHAIR_OUT_DIR, COCO_VAL2014, INFER_DIR, POPE_ADVERSARIAL_JSON, POPE_POPULAR_JSON, POPE_RANDOM_JSON
from utils.pope import pope_eval, recorder, print_acc
from utils.pope_loader import POPEDataSet
from utils.mmmu import mmmu_eval, SID_ICD_out_mmmu, out_mymmmu
from utils.hallusionbench import SID_ICD_hallusion_infer, hallusion_eval
from utils.mmhalbench import SID_ICD_mmhalbench_infer, mmhalbench_eval
from utils.ICD import ICD
import yaml
from minigpt4SID.common.dist_utils import get_rank
from minigpt4SID.models import load_preprocess

from minigpt4SID.common.config import Config
from minigpt4SID.common.dist_utils import get_rank
from minigpt4SID.common.registry import registry

# imports modules for registration
from minigpt4SID.datasets.builders import *
from minigpt4SID.models import *
from minigpt4SID.processors import *
from minigpt4SID.runners import *
from minigpt4SID.tasks import *

from utils.chair import SID_ICD_chair_infer
from utils.chair_eval import chair_eval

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
    def __init__(self, model, vis_processors):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model
        self.vis_processors = vis_processors
        
        with open("utils/generation_config.yaml", "r") as f:
            config_data = yaml.safe_load(f)
            self.pope_config = config_data["pope"]
            self.mmmu_config = config_data["mmmu"]
    def generate(self, image: Image.Image, prompt: str, config: dict) -> str:
        template = "USER: <im_start><ImageHere><im_end> <question> ASSISTANT:"
        qu = template.replace("<question>", prompt)
        output_text = ICD(self.vis_processors(image).unsqueeze(0).cuda(), qu, self.model, 2)
        # print(output_text)
        return output_text
    
    
    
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
            qu = data["query"][0]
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
    


def parse_args():
    parser = argparse.ArgumentParser(description="POPE-Adv evaluation on LVLMs.")
    parser.add_argument("--model", type=str, default="llava-1.5", help="model")
    parser.add_argument("--gpu-id", type=int, default=0, help="specify the gpu to load the model.")
    parser.add_argument("--data-path", type=str, default="", help="data path")
    parser.add_argument("--batch-size", type=int, default=1, help="batch size")
    parser.add_argument("--num_workers", type=int, default=1, help="num workers")
    parser.add_argument("--answers-file", type=str, default="")
    parser.add_argument("--options")
    args = parser.parse_args()
    return args
# --------------------------
# --------------------------
if __name__ == "__main__":
    decode = "ICD"
    hallusion_outfile = os.path.join(INFER_DIR, f"hallusion_outfile_{decode}.json")
    mmhal_outfile = os.path.join(INFER_DIR, f"mmhal_outfile_{decode}.json")
    with open("utils/generation_config.yaml", "r") as f:
        config_data = yaml.safe_load(f)


    args = parse_args()
    args.cfg_path = "utils/shikra_eval.yaml"
    cfg = Config(args)
    model_config = cfg.model_cfg
    model_config.device_8bit = 0
    model_cls = registry.get_model_class(model_config.arch)
    model = model_cls.from_config(model_config).to(device)
    model.eval()
    
    vis_processors, txt_processors = load_preprocess(cfg.get_config().preprocess)
    # vis_processors.do_normalize = False
    print(vis_processors["eval"].transform)
    causalllava = Causalllava15(model,vis_processors["eval"])


    # CHAIR
    SID_ICD_chair_infer(model, vis_processors["eval"], decode)
    chair_eval(os.path.join(CHAIR_OUT_DIR, f"shikra_chair_{decode}.jsonl"))

    # HallusionBench
    SID_ICD_hallusion_infer(model,vis_processors["eval"], decode, hallusion_outfile)

    # MMHalBench
    SID_ICD_mmhalbench_infer(model,vis_processors["eval"], mmhal_outfile, decode)
    
    

    # pope
    data_path = COCO_VAL2014
    random_pope_path = POPE_RANDOM_JSON
    popular_pope_path = POPE_POPULAR_JSON
    adversarial_pope_path = POPE_ADVERSARIAL_JSON
    popular_pope_path = POPE_POPULAR_JSON
    adversarial_pope_path = POPE_ADVERSARIAL_JSON
    random_acc, random_precision, random_recall, random_f1, random_yes_ratio = causalllava.pope_eval(random_pope_path, data_path)
    print(f"random_pope: {random_acc, random_precision, random_recall, random_f1, random_yes_ratio}")
    popular_acc, popular_precision, popular_recall, popular_f1, popular_yes_ratio = causalllava.pope_eval(popular_pope_path, data_path)
    print(f"popular_pope_path: {popular_acc, popular_precision, popular_recall, popular_f1, popular_yes_ratio}")
    adversarial_acc, adversarial_precision, adversarial_recall, adversarial_f1, adversarial_yes_ratio = causalllava.pope_eval(adversarial_pope_path, data_path)
    print(f"adversarial_pope_path: {adversarial_acc, adversarial_precision, adversarial_recall, adversarial_f1, adversarial_yes_ratio}")
    

    # mmmu
    SID_ICD_out_mmmu(model,vis_processors["eval"],f"mmmu_out/shikra_mmmu_val_{decode}.json",causalllava.mmmu_config,decode)
    printable_results = mmmu_eval(f"mmmu_out/shikra_mmmu_val_{decode}.json", "./utils/answer_dict_val.json")
    print("mmmu", printable_results)


    if torch.cuda.is_available():
        model.cpu()
        del model,model_cls,cfg,model_config, vis_processors, txt_processors, causalllava
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
    
    
    ip = "127.0.0.1:11434"
    ollama_model = "gpt-oss:20b"
    hallusion_eval(decode, hallusion_outfile, ip, ollama_model)
    mmhalbench_eval(mmhal_outfile, ollama_model, ip)