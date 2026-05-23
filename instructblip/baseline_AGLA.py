import torch
import torch.nn.functional as F
from PIL import Image
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init
from llava.mm_utils import tokenizer_image_token, get_model_name_from_path, KeywordsStoppingCriteria    
from lavis.models import load_model_and_preprocess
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
    MMMU_OUT_DIR,
    POPE_ADVERSARIAL_JSON,
    POPE_POPULAR_JSON,
    POPE_RANDOM_JSON,
)
from utils.pope import pope_eval, recorder, print_acc
from utils.pope_loader import POPEDataSet
from utils.mmmu import mmmu_eval, AGLA_out_mmmu, out_mymmmu
from utils.hallusionbench import AGLA_hallusion_infer, hallusion_eval
from utils.mmhalbench import AGLA_mmhalbench_infer, mmhalbench_eval
from utils.vcd import add_diffusion_noise, vcd_logits_processing, vcd_generate_step, vcd_generate
import yaml
from lavis.models import load_model_and_preprocess
from utils.augmentation import augmentation
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.conversation import conv_templates, SeparatorStyle
from llava.mm_utils import tokenizer_image_token, get_model_name_from_path, KeywordsStoppingCriteria  
from torchvision import transforms
from utils.chair import AGLA_chair_infer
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
    def __init__(self, model, vis_processors,image_processors, text_processors,model_itm):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model
        self.model_itm = model_itm
        self.vis_processors = vis_processors
        self.text_processors = text_processors
        self.image_processors = image_processors
        self.loader = transforms.Compose([transforms.ToTensor()])
        with open("utils/generation_config.yaml", "r") as f:
            config_data = yaml.safe_load(f)
            self.pope_config = config_data["pope"]
            self.mmmu_config = config_data["mmmu"]
    def generate(self, input_image: Image.Image, prompt: str, config: dict, alpha=2.0, beta=0.5, temperature=1.0, top_p=1, top_k=None, conv_mode="llava_v1", model_base=None, use_agla=True) -> str:

        
        raw_image = input_image
        if type(prompt) == list:
            prompt = prompt[0]

        image_tensor = self.vis_processors["eval"](raw_image).unsqueeze(0).cuda()
        tensor_image = self.loader(raw_image.resize((384,384)))
        image = self.image_processors["eval"](raw_image).unsqueeze(0).cuda()
        question = self.text_processors["eval"](prompt)
        tokenized_text = self.model_itm.tokenizer(question, padding=True, max_length=35, truncation=True, return_tensors="pt").to('cuda')
        augmented_image = augmentation(image, question, tensor_image, self.model_itm, tokenized_text, raw_image)
        image_tensor_cd = self.vis_processors["eval"](augmented_image).unsqueeze(0).cuda()
        with torch.inference_mode():
            outputs = self.model.generate({"image": image_tensor, "prompt": prompt},
                use_nucleus_sampling=True, num_beams=1,
                top_p = top_p, repetition_penalty=1,max_length=163,
                images_cd=image_tensor_cd, cd_alpha = alpha, cd_beta = beta, temperature=temperature)
        outputs = outputs[0]
        return outputs
    
    
    
    
    def pope_eval(self, pope_path, data_path):
        pope_dataset = POPEDataSet(
            pope_path=pope_path, 
            data_path=data_path
        )
        pope_loader = torch.utils.data.DataLoader(
            pope_dataset, 
            batch_size=1, 
            shuffle=False, 
            num_workers=1,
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
    decode = "AGLA"
    hallusion_outfile = os.path.join(INFER_DIR, f"hallusion_outfile_{decode}.json")
    mmhal_outfile = os.path.join(INFER_DIR, f"mmhal_outfile_{decode}.json")
    with open("utils/generation_config.yaml", "r") as f:
            config_data = yaml.safe_load(f)


    model, vis_processors, _ = load_model_and_preprocess(name="blip2_vicuna_instruct", model_type="vicuna7b", is_eval=True, device=device)
    # model, vis_processors, _ = load_model_and_preprocess(name="blip2_vicuna_instruct", model_type="vicuna7b", is_eval=True, device=device)

    device = 'cuda'
    # model_class = registry.get_model_class('blip_image_text_matching')
    # model_class.PRETRAINED_MODEL_CONFIG_DICT['large'] = '/workspace/model/blip_itm_large/blip_itm_large.yaml'
    model_itm, image_processors, text_processors = load_model_and_preprocess("blip_image_text_matching", "large", device=device, is_eval=True)
    tokenizer = model_itm.tokenizer
    image_processor = image_processors["eval"]
    context_len = getattr(model, "max_txt_len", 2048)
    causalllava = Causalllava15(model, vis_processors,image_processors, text_processors,model_itm)

    # CHAIR
    AGLA_chair_infer(model, vis_processors,image_processors, text_processors,model_itm, decode)
    chair_eval(os.path.join(CHAIR_OUT_DIR, f"instructblip_chair_{decode}.jsonl"))


    # HallusionBench
    AGLA_hallusion_infer(tokenizer, model, image_processor, context_len, model_itm, vis_processors, text_processors, hallusion_outfile)

    # MMHalBench
    AGLA_mmhalbench_infer(tokenizer, model, image_processor, context_len, model_itm, vis_processors, text_processors, mmhal_outfile, decode)
    
    

    # pope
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
    AGLA_out_mmmu(model, vis_processors,image_processors, text_processors,model_itm,os.path.join(MMMU_OUT_DIR, f"instructblip_mmmu_val_{decode}.json"),causalllava.mmmu_config,decode)
    printable_results = mmmu_eval(os.path.join(MMMU_OUT_DIR, f"instructblip_mmmu_val_{decode}.json"), "./utils/answer_dict_val.json")
    print("mmmu", printable_results)

    del tokenizer, model, image_processor, context_len, model_itm, vis_processors, text_processors, causalllava
    torch.cuda.empty_cache()
    
    
    ip = "127.0.0.1:11434"
    ollama_model = "gpt-oss:20b"
    hallusion_eval(decode, hallusion_outfile, ip, ollama_model)
    mmhalbench_eval(mmhal_outfile, ollama_model, ip)
