import torch
import json
import os
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from .hallusionbench_utils import *
from prettytable import PrettyTable
from torchvision import transforms
from .vcd import add_diffusion_noise, vcd_logits_processing, vcd_generate_step, vcd_generate
import uuid
from .SID import SID
from .ICD import ICD
# Conditional import for augmentation to avoid lavis dependency issues
try:
    from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
    from llava.conversation import conv_templates, SeparatorStyle
    from llava.mm_utils import tokenizer_image_token, get_model_name_from_path, KeywordsStoppingCriteria  
except ImportError:
    pass

from torchvision import transforms
from config import COCO_VAL2014, COCO_ANNOTATIONS_ROOT, CHAIR_OUT_DIR, SHIKRA_REPO_ROOT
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
def _add_diffusion_noise(image_tensor, noise_step=500):
        
        num_steps = 1000
        
        betas = torch.linspace(-6, 6, num_steps, device="cuda")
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
        
        return add_diffusion_noise(image_tensor, "cuda", noise_step)
def chair_infer(model,preprocessor,model_args,tokenizer, decode):
    data_path = COCO_VAL2014
    img_files = os.listdir(data_path)

    with open(os.path.join(COCO_ANNOTATIONS_ROOT, 'instances_val2014.json'), 'r') as f:
        lines = f.readlines()
    coco_anns = json.loads(lines[0])
    img_dict = {}

    categories = coco_anns["categories"]
    category_names = [c["name"] for c in categories]
    category_dict = {int(c["id"]): c["name"] for c in categories}

    for img_info in coco_anns["images"]:
        img_dict[img_info["id"]] = {"name": img_info["file_name"], "anns": []}

    for ann_info in coco_anns["annotations"]:
        img_dict[ann_info["image_id"]]["anns"].append(
            category_dict[ann_info["category_id"]]
        )
    for img_id in tqdm(range(len(img_files))):
        if img_id >= 100:
            break
        img_file = img_files[img_id]
        img_id = int(img_file.split(".jpg")[0][-6:])
        img_info = img_dict[img_id]
        assert img_info["name"] == img_file
        img_anns = set(img_info["anns"])
        img_save = {}
        img_save["image_id"] = img_id

        image_path = data_path + "/" + img_file
        raw_image = Image.open(image_path).convert("RGB")
        

        qu = "Please describe this image in detail."
        if decode == "sample":
            

            ds = prepare_interactive(model_args, preprocessor)
            ds.set_image(expand2square(raw_image))
            ds.append_message(role=ds.roles[0], message=qu, boxes=[], boxes_seq=[])
            model_inputs = ds.to_model_input()
            model_inputs["images"] = model_inputs["images"].half().cuda()

            gen_kwargs = dict(
                use_cache=True,
                do_sample=False,
                max_new_tokens=128,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            torch.cuda.synchronize()
            with torch.inference_mode():
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    output_ids = model.generate(**model_inputs, **gen_kwargs)

            response = tokenizer.batch_decode(
                output_ids[:, model_inputs["input_ids"].shape[1]: ], skip_special_tokens=True)[0]
            print(response)
            img_save["caption"] = response
            with open(os.path.join(CHAIR_OUT_DIR, f"shikra_chair_{decode}.jsonl"), "a") as f:
                json.dump(img_save, f)
                f.write('\n')
        elif decode == "beam":
            ds = prepare_interactive(model_args, preprocessor)
            ds.set_image(expand2square(raw_image))
            ds.append_message(role=ds.roles[0], message=qu, boxes=[], boxes_seq=[])
            model_inputs = ds.to_model_input()
            model_inputs["images"] = model_inputs["images"].half().cuda()

            gen_kwargs = dict(
                use_cache=True,
                do_sample=False,
                max_new_tokens=128,
                num_beams=3,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            torch.cuda.synchronize()
            with torch.inference_mode():
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    output_ids = model.generate(**model_inputs, **gen_kwargs)

            response = tokenizer.batch_decode(
                output_ids[:, model_inputs["input_ids"].shape[1]: ], skip_special_tokens=True)[0]
            print(response)
            img_save["caption"] = response
            with open(os.path.join(CHAIR_OUT_DIR, f"shikra_chair_{decode}.jsonl"), "a") as f:
                json.dump(img_save, f)
                f.write('\n')
        elif decode == "opera":
            mean = (0.48145466, 0.4578275, 0.40821073)
            std = (0.26862954, 0.26130258, 0.27577711)
            norm = transforms.Normalize(mean, std)
            image = processor["eval"](raw_image).unsqueeze(0)
            image = image.cuda()
            qu = f"USER: <im_start><ImageHere><im_end> {qu} ASSISTANT:"

            with torch.inference_mode():
                    
                    out1 = model.generate(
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

            img_save["caption"] = out1[0]
            with open(os.path.join(CHAIR_OUT_DIR, f"shikra_chair_{decode}.jsonl"), "a") as f:
                json.dump(img_save, f)
                f.write('\n')
            torch.cuda.empty_cache()
        elif decode == "vcd":
            inputs = processor(images=raw_image, text=qu, return_tensors="pt").to(model.device)

            use_vcd = True
            cd_alpha = 0.5
            cd_beta = 0.1
            noise_step = 500

                
            image_tensor = inputs["pixel_values"]
            noisy_image = _add_diffusion_noise(image_tensor, noise_step)
                    
            with torch.inference_mode():
                    outputs = vcd_generate(
                            model,
                            **inputs,
                            images=image_tensor,
                            images_cd=noisy_image,
                            cd_alpha=cd_alpha,
                            cd_beta=cd_beta,
                            do_sample=True,
                            temperature=1.0,
                            num_beams=3,
                            max_new_tokens=128
                        )
            output_text = processor.decode(outputs[0], skip_special_tokens=True)
            img_save["caption"] = output_text
            with open(os.path.join(CHAIR_OUT_DIR, f"shikra_chair_{decode}.jsonl"), "a") as f:
                json.dump(img_save, f)
                f.write('\n')
            torch.cuda.empty_cache()
        elif decode == "SID":
            
            template = "USER: <im_start><ImageHere><im_end> <question> ASSISTANT:"
            qu = template.replace("<question>", qu)
            output_text = SID(processor(raw_image).unsqueeze(0).cuda(), qu, model, 128)
            img_save["caption"] = output_text
            with open(os.path.join(CHAIR_OUT_DIR, f"shikra_chair_{decode}.jsonl"), "a") as f:
                json.dump(img_save, f)
                f.write('\n')
        elif decode == "ICD":
            template = "USER: <im_start><ImageHere><im_end> <question> ASSISTANT:"
            qu = template.replace("<question>", qu)
            output_text = ICD(processor(raw_image).unsqueeze(0).cuda(), qu, model, 128)
            img_save["caption"] = output_text
            with open(os.path.join(CHAIR_OUT_DIR, f"shikra_chair_{decode}.jsonl"), "a") as f:
                json.dump(img_save, f)
                f.write('\n')


def SID_ICD_chair_infer(model,processor, decode):
    data_path = COCO_VAL2014
    img_files = os.listdir(data_path)

    with open(os.path.join(COCO_ANNOTATIONS_ROOT, 'instances_val2014.json'), 'r') as f:
        lines = f.readlines()
    coco_anns = json.loads(lines[0])
    img_dict = {}

    categories = coco_anns["categories"]
    category_names = [c["name"] for c in categories]
    category_dict = {int(c["id"]): c["name"] for c in categories}

    for img_info in coco_anns["images"]:
        img_dict[img_info["id"]] = {"name": img_info["file_name"], "anns": []}

    for ann_info in coco_anns["annotations"]:
        img_dict[ann_info["image_id"]]["anns"].append(
            category_dict[ann_info["category_id"]]
        )
    for img_id in tqdm(range(len(img_files))):
        if img_id >= 100:
            break
        img_file = img_files[img_id]
        img_id = int(img_file.split(".jpg")[0][-6:])
        img_info = img_dict[img_id]
        assert img_info["name"] == img_file
        img_anns = set(img_info["anns"])
        img_save = {}
        img_save["image_id"] = img_id

        image_path = data_path + "/" + img_file
        raw_image = Image.open(image_path).convert("RGB")
        

        qu = "Please describe this image in detail."
        
        if decode == "vcd":
            inputs = processor(images=raw_image, text=qu, return_tensors="pt").to(model.device)

            use_vcd = True
            cd_alpha = 0.5
            cd_beta = 0.1
            noise_step = 500

                
            image_tensor = inputs["pixel_values"]
            noisy_image = _add_diffusion_noise(image_tensor, noise_step)
                    
            with torch.inference_mode():
                    outputs = vcd_generate(
                            model,
                            **inputs,
                            images=image_tensor,
                            images_cd=noisy_image,
                            cd_alpha=cd_alpha,
                            cd_beta=cd_beta,
                            do_sample=True,
                            temperature=1.0,
                            num_beams=3,
                            max_new_tokens=128
                        )
            output_text = processor.decode(outputs[0], skip_special_tokens=True)
            img_save["caption"] = output_text
            with open(os.path.join(CHAIR_OUT_DIR, f"shikra_chair_{decode}.jsonl"), "a") as f:
                json.dump(img_save, f)
                f.write('\n')
            torch.cuda.empty_cache()
        elif decode == "SID":
            
            template = "USER: <im_start><ImageHere><im_end> <question> ASSISTANT:"
            qu = template.replace("<question>", qu)
            output_text = SID(processor(raw_image).unsqueeze(0).cuda(), qu, model, 128)
            img_save["caption"] = output_text
            with open(os.path.join(CHAIR_OUT_DIR, f"shikra_chair_{decode}.jsonl"), "a") as f:
                json.dump(img_save, f)
                f.write('\n')
        elif decode == "ICD":
            template = "USER: <im_start><ImageHere><im_end> <question> ASSISTANT:"
            qu = template.replace("<question>", qu)
            output_text = ICD(processor(raw_image).unsqueeze(0).cuda(), qu, model, 128)
            img_save["caption"] = output_text
            with open(os.path.join(CHAIR_OUT_DIR, f"shikra_chair_{decode}.jsonl"), "a") as f:
                json.dump(img_save, f)
                f.write('\n')
        elif decode == "opera":
            mean = (0.48145466, 0.4578275, 0.40821073)
            std = (0.26862954, 0.26130258, 0.27577711)
            norm = transforms.Normalize(mean, std)
            image = processor["eval"](raw_image).unsqueeze(0)
            image = image.cuda()
            qu = f"USER: <im_start><ImageHere><im_end> {qu} ASSISTANT:"

            with torch.inference_mode():
                    
                    out1 = model.generate(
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

            img_save["caption"] = out1[0]
            with open(os.path.join(CHAIR_OUT_DIR, f"shikra_chair_{decode}.jsonl"), "a") as f:
                json.dump(img_save, f)
                f.write('\n')
            torch.cuda.empty_cache()
def AGLA_chair_infer(model, vis_processors,image_processors, text_processors,model_itm, decode, alpha=2.0, beta=0.5, temperature=1.0, top_p=1, top_k=None, conv_mode="llava_v1", model_base=None, use_agla=True):
    from .augmentation import augmentation
    data_path = COCO_VAL2014
    img_files = os.listdir(data_path)

    with open(os.path.join(COCO_ANNOTATIONS_ROOT, 'instances_val2014.json'), 'r') as f:
        lines = f.readlines()
    coco_anns = json.loads(lines[0])
    img_dict = {}
    loader = transforms.Compose([transforms.ToTensor()])
    categories = coco_anns["categories"]
    category_names = [c["name"] for c in categories]
    category_dict = {int(c["id"]): c["name"] for c in categories}

    for img_info in coco_anns["images"]:
        img_dict[img_info["id"]] = {"name": img_info["file_name"], "anns": []}

    for ann_info in coco_anns["annotations"]:
        img_dict[ann_info["image_id"]]["anns"].append(
            category_dict[ann_info["category_id"]]
        )
    for img_id in tqdm(range(len(img_files))):
        if img_id >= 100:
            break
        img_file = img_files[img_id]
        img_id = int(img_file.split(".jpg")[0][-6:])
        img_info = img_dict[img_id]
        assert img_info["name"] == img_file
        img_anns = set(img_info["anns"])
        img_save = {}
        img_save["image_id"] = img_id

        image_path = data_path + "/" + img_file
        raw_image = Image.open(image_path).convert("RGB")
        

        question = "Please describe this image in detail."
        prompt = "Please describe this image in detail."
        

        if type(question) == list:
            question = question[0]

        image_tensor = vis_processors["eval"](raw_image).unsqueeze(0).cuda()
        tensor_image = loader(raw_image.resize((384,384)))
        image = image_processors["eval"](raw_image).unsqueeze(0).cuda()
        question = text_processors["eval"](question)
        tokenized_text = model_itm.tokenizer(question, padding="longest", truncation=True, return_tensors="pt").to('cuda')
        augmented_image = augmentation(image, question, tensor_image, model_itm, tokenized_text, raw_image)
        image_tensor_cd = vis_processors["eval"](augmented_image).unsqueeze(0).cuda(0)
        with torch.inference_mode():
            outputs = model.generate({"image": image_tensor, "prompt": prompt},
                use_nucleus_sampling=True, num_beams=1,
                top_p = top_p,max_length=163,
                images_cd=image_tensor_cd, cd_alpha = alpha, cd_beta = beta, temperature=temperature)
        outputs = outputs[0]
        
        output_text = outputs.strip()
        # print(output_text)
        img_save["caption"] = output_text
        with open(os.path.join(CHAIR_OUT_DIR, f"shikra_chair_{decode}.jsonl"), "a") as f:
                json.dump(img_save, f)
                f.write('\n')
        

def mychair_infer(model,preprocessor,model_args,tokenizer, decode, tools, layers):
    data_path = COCO_VAL2014
    img_files = os.listdir(data_path)

    with open(os.path.join(COCO_ANNOTATIONS_ROOT, 'instances_val2014.json'), 'r') as f:
        lines = f.readlines()
    coco_anns = json.loads(lines[0])
    img_dict = {}

    categories = coco_anns["categories"]
    category_names = [c["name"] for c in categories]
    category_dict = {int(c["id"]): c["name"] for c in categories}

    for img_info in coco_anns["images"]:
        img_dict[img_info["id"]] = {"name": img_info["file_name"], "anns": []}

    for ann_info in coco_anns["annotations"]:
        img_dict[ann_info["image_id"]]["anns"].append(
            category_dict[ann_info["category_id"]]
        )
    for img_id in tqdm(range(len(img_files))):
        if img_id >= 100:
            break
        img_file = img_files[img_id]
        img_id = int(img_file.split(".jpg")[0][-6:])
        img_info = img_dict[img_id]
        assert img_info["name"] == img_file
        img_anns = set(img_info["anns"])
        img_save = {}
        img_save["image_id"] = img_id

        image_path = data_path + "/" + img_file
        raw_image = Image.open(image_path).convert("RGB")
        

        qu = "Please describe this image in detail."
        if decode == "sample":
            
            ds = prepare_interactive(model_args, preprocessor)
            ds.set_image(expand2square(raw_image))
            ds.append_message(role=ds.roles[0], message=qu, boxes=[], boxes_seq=[])
            model_inputs = ds.to_model_input()
            model_inputs["images"] = model_inputs["images"].half().cuda()

            gen_kwargs = dict(
                use_cache=True,
                do_sample=False,
                max_new_tokens=128,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            torch.cuda.synchronize()
            with torch.inference_mode():
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    output_ids = model.generate(**model_inputs, **gen_kwargs)

            response = tokenizer.batch_decode(
                output_ids[:, model_inputs["input_ids"].shape[1]: ], skip_special_tokens=True)[0]
            img_save["caption"] = response
            with open(os.path.join(CHAIR_OUT_DIR, f"myshikra_chair_{decode}_{tools}_{layers}.jsonl"), "a") as f:
                json.dump(img_save, f)
                f.write('\n')
        elif decode == "beam":
            ds = prepare_interactive(model_args, preprocessor)
            ds.set_image(expand2square(raw_image))
            ds.append_message(role=ds.roles[0], message=qu, boxes=[], boxes_seq=[])
            model_inputs = ds.to_model_input()
            model_inputs["images"] = model_inputs["images"].half().cuda()

            gen_kwargs = dict(
                use_cache=True,
                do_sample=False,
                max_new_tokens=128,
                num_beams=3,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            torch.cuda.synchronize()
            with torch.inference_mode():
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    output_ids = model.generate(**model_inputs, **gen_kwargs)

            response = tokenizer.batch_decode(
                output_ids[:, model_inputs["input_ids"].shape[1]: ], skip_special_tokens=True)[0]
            img_save["caption"] = response
            with open(os.path.join(CHAIR_OUT_DIR, f"myshikra_chair_{decode}_{tools}_{layers}.jsonl"), "a") as f:
                json.dump(img_save, f)
                f.write('\n')
        
