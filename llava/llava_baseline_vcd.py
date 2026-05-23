import torch
import torch.nn.functional as F
from PIL import Image
from transformers import LlavaForConditionalGeneration, AutoProcessor
from transformers import CLIPModel, CLIPProcessor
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
    LLAVA_15_7B_HF,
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
from utils.vcd import add_diffusion_noise, vcd_logits_processing, vcd_generate_step, vcd_generate
import yaml
from utils.chair import chair_infer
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
    def __init__(self, model,processor):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model
        self.processor = processor
        with open("utils/generation_config.yaml", "r") as f:
            config_data = yaml.safe_load(f)
            self.pope_config = config_data["pope"]
            self.mmmu_config = config_data["mmmu"]
    def generate(self, image: Image.Image, prompt: str, config: dict) -> str:
        inputs = self.processor(
            text=f"USER: <image>\n{prompt}\nASSISTANT:",
            images=image,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.device)

        use_vcd = config.get("use_vcd", True)
        cd_alpha = config.get("cd_alpha", 0.5)
        cd_beta = config.get("cd_beta", 0.1)
        noise_step = config.get("noise_step", 500)

        if use_vcd:
            image_tensor = inputs["pixel_values"]
            noisy_image = self._add_diffusion_noise(image_tensor, noise_step)
            
            with torch.inference_mode():
                outputs = vcd_generate(
                    self.model,
                    **inputs,
                    images=image_tensor,
                    images_cd=noisy_image,
                    cd_alpha=cd_alpha,
                    cd_beta=cd_beta,
                    do_sample=True,
                    temperature=1.0,
                    num_beams=3,
                    max_new_tokens=config["max_new_tokens"]
                )
        else:
            with torch.inference_mode():
                outputs = self.model.generate(
                    **inputs,
                    do_sample=True,
                    temperature=1.0,
                    num_beams=3,
                    max_new_tokens=config["max_new_tokens"]
                )
        

        response = self.processor.decode(outputs[0], skip_special_tokens=True)
        response = response.split('ASSISTANT:')[-1]
        return response
    
    def _add_diffusion_noise(self, image_tensor, noise_step=500):
        
        num_steps = 1000
        
        betas = torch.linspace(-6, 6, num_steps, device=self.device)
        betas = torch.sigmoid(betas) * (0.5e-2 - 1e-5) + 1e-5
        
        alphas = 1 - betas
        alphas_prod = torch.cumprod(alphas, dim=0)
        alphas_bar_sqrt = torch.sqrt(alphas_prod)
        one_minus_alphas_bar_sqrt = torch.sqrt(1 - alphas_prod)
        
        def q_x(x_0, t):
            
            noise = torch.randn_like(x_0)
            alphas_t = alphas_bar_sqrt[t]
            alphas_1_m_t = one_minus_alphas_bar_sqrt[t]
            return alphas_t * x_0 + alphas_1_m_t * noise
        
        return add_diffusion_noise(image_tensor, self.device, noise_step)
    
    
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
    decode = "vcd"
    hallusion_outfile = os.path.join(INFER_DIR, f"hallusion_outfile_{decode}.json")
    mmhal_outfile = os.path.join(INFER_DIR, f"mmhal_outfile_{decode}.json")
    with open("utils/generation_config.yaml", "r") as f:
            config_data = yaml.safe_load(f)

    model_path = LLAVA_15_7B_HF
    quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_storage=torch.float16)
    model = LlavaForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            # quantization_config=quant_config,
            # attn_implementation="flash_attention_2",
            attn_implementation="eager",
            device_map="auto",
        ).eval()
    
        
    processor = AutoProcessor.from_pretrained(model_path)

    chair_infer(model, processor, decode)
    chair_eval(os.path.join(CHAIR_OUT_DIR, f"llava_chair_{decode}.jsonl"))


    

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
    random_acc, random_precision, random_recall, random_f1, random_yes_ratio = causalllava.pope_eval(random_pope_path, data_path)
    print(f"random_pope: {random_acc, random_precision, random_recall, random_f1, random_yes_ratio}")
    popular_acc, popular_precision, popular_recall, popular_f1, popular_yes_ratio = causalllava.pope_eval(popular_pope_path, data_path)
    print(f"popular_pope_path: {popular_acc, popular_precision, popular_recall, popular_f1, popular_yes_ratio}")
    adversarial_acc, adversarial_precision, adversarial_recall, adversarial_f1, adversarial_yes_ratio = causalllava.pope_eval(adversarial_pope_path, data_path)
    print(f"adversarial_pope_path: {adversarial_acc, adversarial_precision, adversarial_recall, adversarial_f1, adversarial_yes_ratio}")
    

    # mmmu
    out_mmmu(model,processor,f"mmmu_out/llava1.5_mmmu_val_{decode}.json",causalllava.mmmu_config,decode)
    printable_results = mmmu_eval(f"mmmu_out/llava1.5_mmmu_val_{decode}.json", "./utils/answer_dict_val.json")
    print("mmmu", printable_results)


    del model,processor, causalllava
    torch.cuda.empty_cache()
    
    
    ip = "127.0.0.1:11434"
    ollama_model = "gpt-oss:20b"
    hallusion_eval(decode, hallusion_outfile, ip, ollama_model)
    mmhalbench_eval(mmhal_outfile, ollama_model, ip)