import os
from config import MMMU_CONFIG, MMMU_DATASETS, SHIKRA_REPO_ROOT
import json

    config = load_yaml(MMMU_CONFIG)
from .data_utils import save_json, CAT_SHORT2LONG, DOMAIN_CAT2SUB_CAT
from .eval_utils import evaluate, parse_multi_choice_response, parse_open_response, calculate_ins_level_acc
    config = load_yaml(MMMU_CONFIG)
from datasets import load_dataset, concatenate_datasets
from PIL import Image
    config = load_yaml(MMMU_CONFIG)
from tqdm import tqdm
import random
    config = load_yaml(MMMU_CONFIG)
from .vcd import add_diffusion_noise, vcd_logits_processing, vcd_generate_step, vcd_generate
try:
    from lavis.models import load_model_and_preprocess
    from .augmentation import augmentation
    from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
    from llava.conversation import conv_templates, SeparatorStyle
    from llava.mm_utils import tokenizer_image_token, get_model_name_from_path, KeywordsStoppingCriteria  
except:
    pass

from .SID import SID
from .ICD import ICD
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
def out_mmmu(model,preprocessor,model_args,tokenizer, output_path, myconfig, decode, data_path=MMMU_DATASETS, split='validation'):
    mean = (0.48145466, 0.4578275, 0.40821073)
    std = (0.26862954, 0.26130258, 0.27577711)
    norm = transforms.Normalize(mean, std)
    config = load_yaml(MMMU_CONFIG)
    for key, value in config.items():
        if key != 'eval_params' and type(value) == list:
            assert len(value) == 1, 'key {} has more than one value'.format(key)
            config[key] = value[0]
    sub_dataset_list = []
    for subject in CAT_SHORT2LONG.values():
        sub_dataset = load_dataset(data_path, subject, split=split)
        sub_dataset_list.append(sub_dataset)
    dataset = concatenate_datasets(sub_dataset_list)
    samples = []
    for sample in dataset:
        sample = process_single_sample(sample)

        sample = construct_prompt(sample, config)
        if sample['image']:
            sample['image'] = sample['image'].convert('RGB')
        samples.append(sample)
    out_samples = dict()
    with torch.no_grad():
        for sample in tqdm(samples):
            prompt = sample['final_input_prompt'].replace('\n', '').replace('\t', '')
            max_prompt_length = 512
            if len(prompt) > max_prompt_length:
                prompt = prompt[:max_prompt_length]
            image = sample['image']
            if image is not None:
                
                if decode == "sample":
                    


                    ds = prepare_interactive(model_args, preprocessor)
                    ds.set_image(expand2square(image))
                    ds.append_message(role=ds.roles[0], message=prompt, boxes=[], boxes_seq=[])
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
                elif decode == "beam":
                        ds = prepare_interactive(model_args, preprocessor)
                        ds.set_image(expand2square(image))
                        ds.append_message(role=ds.roles[0], message=prompt, boxes=[], boxes_seq=[])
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
                elif decode == "opera":
                    
                    image = processor["eval"](image).unsqueeze(0)
                    image = image.cuda()
                    qu = f"USER: <im_start><ImageHere><im_end> {prompt} ASSISTANT:"

                    with torch.inference_mode():
                        try:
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
                        except RuntimeError as e:
                            continue
                    response = out1[0]
                    response = response.split('ASSISTANT:')[-1]
                    
                    # Clear memory after each sample
                    del image, out1
                    torch.cuda.empty_cache()
                elif decode == "vcd":
                    inputs = processor(images=image, text=prompt, return_tensors="pt").to(model.device)
                    use_vcd = True
                    cd_alpha = 0.5
                    cd_beta = 0.1
                    noise_step = 500

                    
                        
                    with torch.inference_mode():
                        outputs = vcd_generate(
                                model,
                                **inputs,
                                images=None,
                                images_cd=None,
                                cd_alpha=cd_alpha,
                                cd_beta=cd_beta,
                                do_sample=True,
                                temperature=1.0,
                                num_beams=3,
                                max_new_tokens=128
                            )
                    output_text = processor.decode(outputs[0], skip_special_tokens=True)
                    response = output_text.split('ASSISTANT:')[-1]
                    del image, outputs
                    torch.cuda.empty_cache()
                elif decode == "SID":
                    response = SID(image, qu, model, 128)
                    print(response)
                elif decode == "ICD":
                    response = ICD(image, qu, model, 128)
                    print(response)
            else:  # multiple images actually
                if sample['question_type'] == 'multiple-choice':
                    all_choices = sample['all_choices']
                    response = random.choice(all_choices)
                else:
                    response = 'INVALID GENERATION FOR MULTIPLE IMAGE INPUTS'
            if sample['question_type'] == 'multiple-choice':
                pred_ans = parse_multi_choice_response(response, sample['all_choices'], sample['index2ans'])
            else:  # open question
                pred_ans = response
            out_samples[sample['id']] = pred_ans
    save_json(output_path, out_samples)


def SID_ICD_out_mmmu(model,vis_processors, output_path, myconfig, decode, data_path=MMMU_DATASETS, split='validation'):
    mean = (0.48145466, 0.4578275, 0.40821073)
    std = (0.26862954, 0.26130258, 0.27577711)
    norm = transforms.Normalize(mean, std)
    loader = transforms.Compose([transforms.ToTensor()])
    config = load_yaml(MMMU_CONFIG)
    for key, value in config.items():
        if key != 'eval_params' and type(value) == list:
            assert len(value) == 1, 'key {} has more than one value'.format(key)
            config[key] = value[0]
    sub_dataset_list = []
    for subject in CAT_SHORT2LONG.values():
        sub_dataset = load_dataset(data_path, subject, split=split)
        sub_dataset_list.append(sub_dataset)
    dataset = concatenate_datasets(sub_dataset_list)
    samples = []
    for sample in dataset:
        sample = process_single_sample(sample)

        sample = construct_prompt(sample, config)
        if sample['image']:
            sample['image'] = sample['image'].convert('RGB')
        samples.append(sample)
    out_samples = dict()
    with torch.no_grad():
        for sample in tqdm(samples):
            prompt = sample['final_input_prompt'].replace('\n', '').replace('\t', '')
            # Limit prompt length to prevent CUDA errors
            max_prompt_length = 700
            if len(prompt) > max_prompt_length:
                # print(f"Warning: Prompt too long ({len(prompt)} chars), truncating to {max_prompt_length}")
                prompt = prompt[:max_prompt_length]
                # print(prompt)
                # continue
            image = sample['image']
            if image is not None:
                template = "USER: <im_start><ImageHere><im_end> <question> ASSISTANT:"
                qu = template.replace("<question>", prompt)
                
                image = vis_processors(image).unsqueeze(0).cuda()
                
                
                if decode == "SID":
                    
                    response = SID(image, qu, model, 128)
                    
                    # print(response)
                    # Clear memory after SID generation
                    # torch.cuda.empty_cache()
                elif decode == "ICD":
                    response = ICD(image, qu, model, 128)
                    # print(response)
                    # Clear memory after ICD generation
                    # torch.cuda.empty_cache()
            else:  # multiple images actually
                if sample['question_type'] == 'multiple-choice':
                    all_choices = sample['all_choices']
                    response = random.choice(all_choices)
                else:
                    response = 'INVALID GENERATION FOR MULTIPLE IMAGE INPUTS'
            if sample['question_type'] == 'multiple-choice':
                pred_ans = parse_multi_choice_response(response, sample['all_choices'], sample['index2ans'])
            else:  # open question
                pred_ans = response
            out_samples[sample['id']] = pred_ans
    save_json(output_path, out_samples)
def AGLA_out_mmmu(model, vis_processors,image_processors, text_processors,model_itm, output_path, myconfig, decode, data_path=MMMU_DATASETS, split='validation', alpha=2.0, beta=0.5, temperature=1.0, top_p=1, top_k=None, conv_mode="llava_v1", model_base=None, use_agla=True):
    config = load_yaml(MMMU_CONFIG)
    for key, value in config.items():
        if key != 'eval_params' and type(value) == list:
            assert len(value) == 1, 'key {} has more than one value'.format(key)
            config[key] = value[0]
    sub_dataset_list = []
    for subject in CAT_SHORT2LONG.values():
        sub_dataset = load_dataset(data_path, subject, split=split)
        sub_dataset_list.append(sub_dataset)
    dataset = concatenate_datasets(sub_dataset_list)
    samples = []
    loader = transforms.Compose([transforms.ToTensor()])
    for sample in dataset:
        sample = process_single_sample(sample)

        sample = construct_prompt(sample, config)
        if sample['image']:
            sample['image'] = sample['image'].convert('RGB')
        samples.append(sample)
    out_samples = dict()
    with torch.no_grad():
        for sample in tqdm(samples):
            prompt = sample['final_input_prompt'].replace("\n","").replace("\t","")

            input_image = sample['image']
            if input_image is not None:

                image_tensor = vis_processors["eval"](input_image).unsqueeze(0).cuda()
                tensor_image = loader(input_image.resize((384,384)))
                image = image_processors["eval"](input_image).unsqueeze(0).cuda()
                question = text_processors["eval"](prompt)
                tokenized_text = model_itm.tokenizer(question, padding=True, max_length=35, truncation=True, return_tensors="pt").to('cuda')
                augmented_image = augmentation(image, question, tensor_image, model_itm, tokenized_text, input_image)
                image_tensor_cd = vis_processors["eval"](augmented_image).unsqueeze(0).cuda(0)
                with torch.inference_mode():
                    outputs = model.generate({"image": image_tensor, "prompt": prompt},
                        use_nucleus_sampling=True, num_beams=1,
                        top_p = top_p, repetition_penalty=1,max_length=163,
                        images_cd=image_tensor_cd, cd_alpha = alpha, cd_beta = beta, temperature=temperature)
                outputs = outputs[0]
                
                response = outputs.strip()
                # print(response)
                
                
            else:  # multiple images actually
                if sample['question_type'] == 'multiple-choice':
                    all_choices = sample['all_choices']
                    response = random.choice(all_choices)
                else:
                    response = 'INVALID GENERATION FOR MULTIPLE IMAGE INPUTS'
            if sample['question_type'] == 'multiple-choice':
                pred_ans = parse_multi_choice_response(response, sample['all_choices'], sample['index2ans'])
            else:  # open question
                pred_ans = response
            out_samples[sample['id']] = pred_ans
    save_json(output_path, out_samples)
def out_mymmmu(generate, output_path, myconfig, data_path=MMMU_DATASETS, split='validation'):
    config = load_yaml(MMMU_CONFIG)
    for key, value in config.items():
        if key != 'eval_params' and type(value) == list:
            assert len(value) == 1, 'key {} has more than one value'.format(key)
            config[key] = value[0]
    sub_dataset_list = []
    for subject in CAT_SHORT2LONG.values():
        sub_dataset = load_dataset(data_path, subject, split=split)
        sub_dataset_list.append(sub_dataset)
    dataset = concatenate_datasets(sub_dataset_list)
    samples = []
    for sample in dataset:
        sample = process_single_sample(sample)

        sample = construct_prompt(sample, config)
        if sample['image']:
            sample['image'] = sample['image'].convert('RGB')
        samples.append(sample)
    out_samples = dict()
    with torch.no_grad():
        for sample in tqdm(samples):
            prompt = sample['final_input_prompt']
            image = sample['image']
            if image is not None:
                response = generate(image,prompt,myconfig)
                print(response)
            else:  # multiple images actually
                if sample['question_type'] == 'multiple-choice':
                    all_choices = sample['all_choices']
                    response = random.choice(all_choices)
                else:
                    response = 'INVALID GENERATION FOR MULTIPLE IMAGE INPUTS'
            if sample['question_type'] == 'multiple-choice':
                pred_ans = parse_multi_choice_response(response, sample['all_choices'], sample['index2ans'])
            else:  # open question
                pred_ans = response
            out_samples[sample['id']] = pred_ans
    save_json(output_path, out_samples)


def mmmu_eval(output_path, answer_path):
    output_dict = json.load(open(output_path))
    answer_dict = json.load(open(answer_path))

    # group by category
    output_dict_w_cat = {}
    for data_id, parsed_pred in output_dict.items():
        category = "_".join(data_id.split("_")[1:-1])
        if category not in output_dict_w_cat:
            output_dict_w_cat.update({category: {}})
        output_dict_w_cat[category].update({data_id: parsed_pred})

    # group by category
    answer_dict_w_cat = {}
    for data_id, parsed_pred in answer_dict.items():
        category = "_".join(data_id.split("_")[1:-1])
        if category not in answer_dict_w_cat:
            answer_dict_w_cat.update({category: {}})
        answer_dict_w_cat[category].update({data_id: parsed_pred})

    evaluation_result = {}

    for category in CAT_SHORT2LONG.values():
        print("Evaluating: {}".format(category))
        # get cat_outputs and cat_answers
        try:
            cat_outputs = output_dict_w_cat[category]
            cat_answers = answer_dict_w_cat[category]
        except KeyError:
            print("Skipping {} for not found".format(category))
            continue
        
        exampels_to_eval = []
        for data_id, parsed_pred in cat_outputs.items():
            question_type = cat_answers[data_id]['question_type']
            if question_type != 'multiple-choice':
                parsed_pred = parse_open_response(parsed_pred) # mainly for type consistency (make it number, etc.)
            else:
                parsed_pred = parsed_pred

            exampels_to_eval.append({
                "id": data_id,
                "question_type": question_type,
                "answer": cat_answers[data_id]['ground_truth'],
                "parsed_pred": parsed_pred
            })

        judge_dict, metric_dict = evaluate(exampels_to_eval)
        metric_dict.update({"num_example": len(exampels_to_eval)})

        evaluation_result[category] = metric_dict

    printable_results = {}
    # pdb.set_trace()
    # add domain Subject
    for domain, in_domain_cats in DOMAIN_CAT2SUB_CAT.items():
        in_domain_cat_results = {}
        for cat_name in in_domain_cats: # use the order in DOMAIN_CAT2SUB_CAT
            if cat_name in evaluation_result.keys():
                in_domain_cat_results[cat_name] = evaluation_result[cat_name]
            else:
                pass
        in_domain_ins_acc = calculate_ins_level_acc(in_domain_cat_results)
        in_domain_data_num = sum([cat_results['num_example'] for cat_results in in_domain_cat_results.values()])
        printable_results['Overall-' + domain] = {"num": int(in_domain_data_num),
                                                  "acc": round(in_domain_ins_acc, 3)
                                                  }
        # add sub category
        for cat_name, cat_results in in_domain_cat_results.items():
            printable_results[cat_name] = {"num": int(cat_results['num_example']),
                                           "acc": round(cat_results['acc'], 3)
                                           }
        
    # table.append(["-----------------------------", "-----", "----"])
    all_ins_acc = calculate_ins_level_acc(evaluation_result)
    printable_results['Overall'] = {"num": sum([cat_results['num_example'] for cat_results in evaluation_result.values()]),
                                    "acc": round(all_ins_acc, 3)
                                    }

    
    return printable_results
