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
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import CHAIR_OUT_DIR, COCO_VAL2014, INFER_DIR, OPERA_ROOT, POPE_ADVERSARIAL_JSON, POPE_POPULAR_JSON, POPE_RANDOM_JSON, SHIKRA_REPO_ROOT
from utils.pope import pope_eval, recorder, print_acc
from utils.pope_loader import POPEDataSet

from utils.mmmu import mmmu_eval, out_mmmu, out_mymmmu

# from utils.hallusionbench import hallusion_infer, hallusion_eval
# from utils.mmhalbench import mmhalbench_infer, mmhalbench_eval
import yaml
from torchvision import transforms
import argparse
import sys
sys.path.append(OPERA_ROOT)
from minigpt4.common.config import Config
from minigpt4.common.dist_utils import get_rank
from minigpt4.common.registry import registry
from minigpt4.models import load_preprocess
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
    def __init__(self, model, processor, vis_processors):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = model
        self.processor = processor
        self.vis_processors = vis_processors
        with open("utils/generation_config.yaml", "r") as f:
            config_data = yaml.safe_load(f)
            self.pope_config = config_data["pope"]
            self.mmmu_config = config_data["mmmu"]
    def generate(self, image: Image.Image, prompt: str, config: dict) -> str:
        mean = (0.48145466, 0.4578275, 0.40821073)
        std = (0.26862954, 0.26130258, 0.27577711)
        norm = transforms.Normalize(mean, std)
        image = self.vis_processors["eval"](image).unsqueeze(0)
        image = image.cuda()
        qu = f"USER: <im_start><ImageHere><im_end> {prompt} ASSISTANT:"

        with torch.inference_mode(), torch.cuda.amp.autocast():
            out1 = self.model.generate(
                {"image": norm(image), "prompt":qu},
                use_nucleus_sampling=False,
                num_beams=3,
                max_new_tokens=128,
                output_attentions=True,
                opera_decoding=True,
                scale_factor=50,
                threshold=15.0,
                num_attn_candidates=3,
            )
        print(out1[0])
        
        response = out1[0]
        response = response.split('ASSISTANT:')[-1]
        
        # Clear memory after generation - explicitly delete all tensors
        del image, norm, qu
        if hasattr(out1, 'attentions') and out1.attentions is not None:
            del out1.attentions
        if isinstance(out1, tuple):
            # Handle case where output contains multiple elements
            for i, item in enumerate(out1):
                if hasattr(item, 'attentions') and item.attentions is not None:
                    del item.attentions
                del item
        else:
            del out1
        
        # Force garbage collection and clear cache
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        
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
            with torch.no_grad():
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
                
                # Clear memory after each sample
                del image, qu, label
                torch.cuda.empty_cache()
                
                # Force garbage collection every 5 samples to prevent memory buildup
                # Since output_attentions=True generates large attention matrices
                if batch_id % 5 == 0:
                    import gc
                    gc.collect()
                    torch.cuda.empty_cache()
                    
                # Reset CUDA memory allocator every 20 samples to prevent fragmentation
                if batch_id % 20 == 0 and batch_id > 0:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats()
        if len(pred_list) != 0:
                acc, precision, recall, f1, yes_ratio = print_acc(pred_list, label_list)
                # print("acc: {}, precision: {}, recall: {}, f1: {}, yes_ratio: {}".format(acc, precision, recall, f1, yes_ratio))
                return acc, precision, recall, f1, yes_ratio
    



# --------------------------
# --------------------------
if __name__ == "__main__":
    decode = "opera"
    hallusion_outfile = os.path.join(INFER_DIR, f"hallusion_outfile_{decode}.json")
    mmhal_outfile = os.path.join(INFER_DIR, f"mmhal_outfile_{decode}.json")
    with open("utils/generation_config.yaml", "r") as f:
            config_data = yaml.safe_load(f)

    
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, default='response_template.json', help='template file containing images and questions')
    parser.add_argument('--output', type=str, default='infer_dir/response_llava_opera.json', help='output file containing model responses')
    parser.add_argument('--mymodel', type=str)
    parser.add_argument("--gpu-id", type=int, help="specify the gpu to load the model.")
    parser.add_argument(
    "--options",
    nargs="+",
    help="override some settings in the used config, the key-value pair "
    "in xxx=yyy format will be merged into config file (deprecate), "
    "change to --cfg-options instead.",
)
    args = parser.parse_args()

    args.cfg_path = "utils/shikra_eval.yaml"
    cfg = Config(args)
    args.gpu_id = "0"
    device = torch.device("cuda") if torch.cuda.is_available() else "cpu"
    model_config = cfg.model_cfg
    model_config.device_8bit = None
    model_cls = registry.get_model_class(model_config.arch)
    model = model_cls.from_config(model_config).to(device)
    model.eval()
    processor_cfg = cfg.get_config().preprocess
    processor_cfg.vis_processor.eval.do_normalize = False
    vis_processors, txt_processors = load_preprocess(processor_cfg)
    print(vis_processors["eval"].transform)
    print("Done!")


    SID_ICD_chair_infer(model, vis_processors, decode)
    chair_eval(os.path.join(CHAIR_OUT_DIR, f"shikra_chair_{decode}.jsonl"))
        
    causalllava = Causalllava15(model, processor_cfg, vis_processors)

    # HallusionBench
    hallusion_infer(model,vis_processors,decode, hallusion_outfile)

    # MMHalBench
    mmhalbench_infer(vis_processors,model, mmhal_outfile, decode)
    
    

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
    out_mmmu(model,vis_processors,f"mmmu_out/shikra_mmmu_val_{decode}.json",causalllava.mmmu_config, decode)
    printable_results = mmmu_eval(f"mmmu_out/shikra_mmmu_val_{decode}.json", "./utils/answer_dict_val.json")
    print("mmmu", printable_results)


    del causalllava, model,processor_cfg, vis_processors, txt_processors 
    torch.cuda.empty_cache()
    
    
    ip = "127.0.0.1:11434"
    ollama_model = "gpt-oss:20b"
    hallusion_eval(decode, hallusion_outfile, ip, ollama_model)
    mmhalbench_eval(mmhal_outfile, ollama_model, ip)