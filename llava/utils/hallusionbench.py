import json
from tqdm import tqdm
from PIL import Image
import os
import torch
from config import HALLUSIONBENCH_IMAGES, HALLUSIONBENCH_JSON, HALLUSION_BENCH_TEMP_DIR
from .hallusionbench_utils import *
from prettytable import PrettyTable
from torchvision import transforms
from .vcd import add_diffusion_noise, vcd_logits_processing, vcd_generate_step, vcd_generate
import uuid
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
device = torch.device("cuda") if torch.cuda.is_available() else "cpu"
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
def AGLA_generate_answer(tokenizer, model, image_processor, context_len, model_itm, vis_processors, text_processors, data, model_output_entry, alpha=2.0, beta=0.5, temperature=1.0, top_p=1, top_k=None, conv_mode="llava_v1", model_base=None, use_agla=True):

    for sample in tqdm(data):
        if sample['filename'] is not None:
            loader = transforms.Compose([transforms.ToTensor()])
            raw_image = Image.open(sample['filename'].replace("./", HALLUSIONBENCH_IMAGES + "/")).convert('RGB')
            cur_prompt = sample['question']
            if model.config.mm_use_im_start_end:
                qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + sample['question']
            else:
                qs = DEFAULT_IMAGE_TOKEN + '\n'  + sample['question']

            conv = conv_templates[conv_mode].copy()
            # For POPE
            # conv.append_message(conv.roles[0],  qs + " Please answer this question with one word.")
            # For generative tasks and MME
            conv.append_message(conv.roles[0],  qs)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()

            input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
                
            raw_image_tensor = image_processor.preprocess(raw_image, return_tensors='pt')['pixel_values'][0]
            tensor_image = loader(raw_image.resize((384,384)))
            image = vis_processors["eval"](raw_image).unsqueeze(0).cuda()
            question = text_processors["eval"](sample['question'])
            tokenized_text = model_itm.tokenizer(question, padding=True, max_length=35, truncation=True, return_tensors="pt").to('cuda')
            augmented_image = augmentation(image, question, tensor_image, model_itm, tokenized_text, raw_image)
            image_tensor = image_processor.preprocess(augmented_image, return_tensors='pt')['pixel_values'][0]
            stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
            keywords = [stop_str]
            with torch.inference_mode():
                        output_ids = model.generate(
                            input_ids,
                            images=raw_image_tensor.unsqueeze(0).half().cuda(),
                            images_cd=(image_tensor.unsqueeze(0).half().cuda() if image_tensor is not None else None),
                            cd_alpha = alpha,
                            cd_beta = beta,
                            do_sample=True,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            max_new_tokens=1024,
                            use_cache=True)
            input_token_len = input_ids.shape[1]
            n_diff_input_output = (input_ids != output_ids[:, :input_token_len]).sum().item()
            if n_diff_input_output > 0:
                print(f'[Warning] {n_diff_input_output} output_ids are not the same as the input_ids')
                
            outputs = tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0]
            outputs = outputs.strip()
            if outputs.endswith(stop_str):
                outputs = outputs[:-len(stop_str)]
            output_text = outputs.strip()
            # print(output_text)
            sample[model_output_entry] = output_text 
        else:
            loader = transforms.Compose([transforms.ToTensor()])
            
            cur_prompt = sample['question']
            if model.config.mm_use_im_start_end:
                qs = '\n' + sample['question']
            else:
                qs = '\n'  + sample['question']

            # conv = conv.append_message(conv.roles[0],  qs + " Please answer this question with one word.")
            # For generative tasks and MME
            conv.append_message(conv.roles[0],  qs)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()

            input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).cuda()
                
            
            
            stop_str = conv.sep if conv.sep_style != SeparatorStyle.TWO else conv.sep2
            keywords = [stop_str]
            with torch.inference_mode():
                output_ids = model.generate(
                            input_ids,
                            images=None,
                            images_cd=None,
                            cd_alpha = alpha,
                            cd_beta = beta,
                            do_sample=True,
                            temperature=temperature,
                            top_p=top_p,
                            top_k=top_k,
                            max_new_tokens=1024,
                            use_cache=True)
            input_token_len = input_ids.shape[1]
            n_diff_input_output = (input_ids != output_ids[:, :input_token_len]).sum().item()
            if n_diff_input_output > 0:
                print(f'[Warning] {n_diff_input_output} output_ids are not the same as the input_ids')
                
            outputs = tokenizer.batch_decode(output_ids[:, input_token_len:], skip_special_tokens=True)[0]
            outputs = outputs.strip()
            if outputs.endswith(stop_str):
                outputs = outputs[:-len(stop_str)]
            output_text = outputs.strip()
            # print(output_text)
            sample[model_output_entry] = output_text  
             
            
        

    return data
def generate_answer(model, processor, decode, data, model_output_entry):
    mean = (0.48145466, 0.4578275, 0.40821073)
    std = (0.26862954, 0.26130258, 0.27577711)
    norm = transforms.Normalize(mean, std)
    
    for sample in tqdm(data):
        if sample['filename'] is not None:
            
            if decode == "sample":
                    inputs = processor(
                        text=f"USER: <image>\n{sample['question']}\nASSISTANT:",
                        images=Image.open(sample['filename'].replace("./", HALLUSIONBENCH_IMAGES + "/")).convert('RGB'),
                        return_tensors="pt",
                        padding=True,
                        truncation=True
                    ).to(model.device)
                    with torch.inference_mode():
                        outputs = model.generate(
                        **inputs,
                        do_sample=True,
                        temperature=1.0,
                        max_new_tokens=128,
                        num_beams=1)
                    output_text = processor.decode(outputs[0], skip_special_tokens=True)
                    sample[model_output_entry] = output_text
            elif decode == "beam":
                    inputs = processor(
                        text=f"USER: <image>\n{sample['question']}\nASSISTANT:",
                        images=Image.open(sample['filename'].replace("./", HALLUSIONBENCH_IMAGES + "/")).convert('RGB'),
                        return_tensors="pt",
                        padding=True,
                        truncation=True
                    ).to(model.device)
                    with torch.inference_mode():
                        outputs = model.generate(
                        **inputs,
                        do_sample=True,
                        temperature=1.0,
                        num_beams=7,
                        max_new_tokens=1024,
                        early_stopping=True)
                    output_text = processor.decode(outputs[0], skip_special_tokens=True)
                    sample[model_output_entry] = output_text
            elif decode == "opera":
                
                image = processor["eval"](Image.open(sample['filename'].replace("./", HALLUSIONBENCH_IMAGES + "/")).convert('RGB')).unsqueeze(0)
                image = image.cuda()
                qu = f"USER: <ImageHere> {sample['question']} ASSISTANT:"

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

                sample[model_output_entry] = out1[0]
                torch.cuda.empty_cache()
            elif decode == "vcd":
                inputs = processor(
                        text=f"USER: <image>\n{sample['question']}\nASSISTANT:",
                        images=Image.open(sample['filename'].replace("./", HALLUSIONBENCH_IMAGES + "/")).convert('RGB'),
                        return_tensors="pt",
                        padding=True,
                        truncation=True
                    ).to(model.device)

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
                # print(output_text)
                sample[model_output_entry] = output_text
                torch.cuda.empty_cache()
            elif decode == "SID":
                output_text = SID(image, qu, model, 128)
                print(output_text)
                sample[model_output_entry] = output_text
            elif decode == "ICD":
                output_text = ICD(image, qu, model, 128)
                print(output_text)
                sample[model_output_entry] = output_text
        else:
             
             if decode == "sample":
                    inputs = processor(
                        text=f"USER: {sample['question']}\nASSISTANT:",
                        images=None,
                        return_tensors="pt",
                        padding=True,
                        truncation=True
                    ).to(model.device)
                    with torch.inference_mode():
                        outputs = model.generate(
                        **inputs,
                        do_sample=True,
                        temperature=1.0,
                        top_p=0.6,
                        max_new_tokens=128,
                        num_beams=1)
                    output_text = processor.decode(outputs[0], skip_special_tokens=True)
                    sample[model_output_entry] = output_text
             elif decode == "beam":
                    inputs = processor(
                        text=f"USER: {sample['question']}\nASSISTANT:",
                        images=None,
                        return_tensors="pt",
                        padding=True,
                        truncation=True
                    ).to(model.device)
                    with torch.inference_mode():
                        outputs = model.generate(
                        **inputs,
                        do_sample=True,
                        temperature=1.0,
                        num_beams=7,
                        max_new_tokens=1024,
                        early_stopping=True)
                    output_text = processor.decode(outputs[0], skip_special_tokens=True)
                    sample[model_output_entry] = output_text
             elif decode == "opera":
                 
                qu = f"USER: {sample['question']} ASSISTANT:"

                with torch.inference_mode():

                    out1 = model.generate(
                                {"image": None, "prompt":qu},
                                use_nucleus_sampling=False,
                                num_beams=3,
                                max_new_tokens=128,
                                output_attentions=True,
                                opera_decoding=True,
                                scale_factor=50,
                                threshold=15.0,
                                num_attn_candidates=3,
                                
                            )
                sample[model_output_entry] = out1[0]
                torch.cuda.empty_cache()
             elif decode == "vcd":
                inputs = processor(
                        text=f"USER: {sample['question']}\nASSISTANT:",
                        images=None,
                        return_tensors="pt",
                        padding=True,
                        truncation=True
                    ).to(model.device)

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
                # print(output_text)
                sample[model_output_entry] = output_text
                torch.cuda.empty_cache()
             elif decode == "SID":
                output_text = SID(image, qu, model, 128)
                print(output_text)
                sample[model_output_entry] = output_text
             elif decode == "ICD":
                output_text = ICD(image, qu, model, 128)
                print(output_text)
                sample[model_output_entry] = output_text
        

    return data

def SID_ICD_generate_answer(model,vis_processors, decode, data, model_output_entry):
    
    
    for sample in tqdm(data):
        
        if sample['filename'] is not None:
            template = "USER: <ImageHere> <question> ASSISTANT:"
            qu = template.replace("<question>", sample['question'])
            image = vis_processors(Image.open(sample['filename'].replace("./", HALLUSIONBENCH_IMAGES + "/")).convert('RGB')).unsqueeze(0).cuda()
            if decode == "SID":
                output_text = SID(image, qu, model, 128)
                # print(output_text)
                sample[model_output_entry] = output_text
            elif decode == "ICD":
                output_text = ICD(image, qu, model, 128)
                # print(output_text)
                sample[model_output_entry] = output_text
        else:
             template = "USER: <ImageHere> <question> ASSISTANT:"
             qu = template.replace("<question>", sample['question'])
             image = vis_processors(Image.new("RGB", (336,336), color="gray")).unsqueeze(0).cuda()
             if decode == "SID":
                output_text = SID(image, qu, model, 128)
                # print(output_text)
                sample[model_output_entry] = output_text
             elif decode == "ICD":
                output_text = ICD(image, qu, model, 128)
                # print(output_text)
                sample[model_output_entry] = output_text
        

    return data
def hallusion_infer(model, processor, decode, output):
    input_file_name = HALLUSIONBENCH_JSON
    model_output_entry = "model_prediction"
    with open(input_file_name) as json_file:
        datas = json.load(json_file)
    datas = generate_answer(model, processor, decode, datas, model_output_entry)
    
    with open(output, 'w') as f:
        json.dump(datas, f, indent=2)
def SID_ICD_hallusion_infer(model,vis_processors, decode, output):
    input_file_name = HALLUSIONBENCH_JSON
    model_output_entry = "model_prediction"
    with open(input_file_name) as json_file:
        datas = json.load(json_file)
    datas = SID_ICD_generate_answer(model,vis_processors, decode, datas, model_output_entry)
    
    with open(output, 'w') as f:
        json.dump(datas, f, indent=2)
def AGLA_hallusion_infer(tokenizer, model, image_processor, context_len, model_itm, vis_processors, text_processors, output):
    input_file_name = HALLUSIONBENCH_JSON
    model_output_entry = "model_prediction"
    with open(input_file_name) as json_file:
        datas = json.load(json_file)
    datas = AGLA_generate_answer(tokenizer, model, image_processor, context_len, model_itm, vis_processors, text_processors, datas, model_output_entry)
    
    with open(output, 'w') as f:
        json.dump(datas, f, indent=2)


def hallusion_eval(decode, input_file_name, ip, deepseek_model):
    model_output_entry = "model_prediction"
    model_correctness_entry = "gpt4v_output_gpt_check"
    random_suffix = uuid.uuid4().hex[:8]
    save_json_path_vd = os.path.join(HALLUSION_BENCH_TEMP_DIR, f"HallusionBenchhallusion_output_vd_llava15_deepseek32beval_{decode}_{random_suffix}.json")
    save_json_path_vs = os.path.join(HALLUSION_BENCH_TEMP_DIR, f"HallusionBenchhallusion_output_vs_llava15_deepseek32beval_{decode}_{random_suffix}.json")
    load_json = True
    data_vd = []
    data_vs = []
    with open(input_file_name) as json_file:
        datas = json.load(json_file)
    

    for data in tqdm(datas):
        if data['category'] == 'VD':
            data_vd.append(data)
        if data['category'] == 'VS':
            data_vs.append(data)

    
    
    data_vd = evaluate_by_deepseek(ip, deepseek_model, data_vd, model_output_entry, model_correctness_entry, load_json=load_json, save_json_path=save_json_path_vd)
    data_vd = check_same_by_deepseek(ip, deepseek_model, data_vd, model_output_entry, load_json=load_json, save_json_path=save_json_path_vd)
    #time.sleep(60) #

    # data_vs = [r for r in data_vs if not isinstance(r, str)]
    data_vs = evaluate_by_deepseek(ip, deepseek_model, data_vs, model_output_entry, model_correctness_entry, load_json=load_json, save_json_path=save_json_path_vs)
    data_vs = check_same_by_deepseek(ip, deepseek_model, data_vs, model_output_entry, load_json=load_json, save_json_path=save_json_path_vs)
    
        
    print("##### Deepseek Evaluate #####")

    data_vd = assign_correctness(data_vd, correctness_entry=model_correctness_entry)
    data_vs = assign_correctness(data_vs, correctness_entry=model_correctness_entry)
    data = data_vd + data_vs
    all_data = get_eval_all(data, model_correctness_entry)

    all_vd = get_eval_all(data_vd, model_correctness_entry)

    all_vs = get_eval_all(data_vs, model_correctness_entry)

    table1 = [["per question", "Total"], 
              ["VD", round(100 * all_vd["correct"]/all_vd["total"], 4)], 
              ["VS", round(100 * all_vs["correct"]/all_vs["total"], 4)], 
              ["Overall", round(100 * all_data["correct"]/all_data["total"], 4)]]
    tab1 = PrettyTable(table1[0])
    tab1.add_rows(table1[1:])


    q_acc_gpt = round(100 * all_data["correct"]/all_data["total"], 4)

    all_data = get_eval_pair_all(data, model_correctness_entry)
    easy = get_eval_pair_easy(data)
    hard = get_eval_pair_hard(data)
    all_vd = get_eval_pair_all(data_vd, model_correctness_entry)
    easy_vd = get_eval_pair_easy(data_vd)
    hard_vd = get_eval_pair_hard(data_vd)
    all_vs = get_eval_pair_all(data_vs, model_correctness_entry)
    easy_vs = get_eval_pair_easy(data_vs)
    hard_vs = get_eval_pair_hard(data_vs)
    # question pair level
    table3 = [["per question pair", "Easy", "Hard", "Total"], 
              ["VD", round(100 * easy_vd["correct"]/easy_vd["total"], 4), round(100 * hard_vd["correct"]/hard_vd["total"], 4), round(100 * all_vd["correct"]/all_vd["total"], 4)], 
              ["VS", round(100 * easy_vs["correct"]/easy_vs["total"], 4), round(100 * hard_vs["correct"]/hard_vs["total"], 4), round(100 * all_vs["correct"]/all_vs["total"], 4)], 
              ["Overall", round(100 * easy["correct"]/easy["total"], 4), round(100 * hard["correct"]/hard["total"], 4), round(100 * all_data["correct"]/all_data["total"], 4)]]
    tab3 = PrettyTable(table3[0])
    tab3.add_rows(table3[1:])
    #print(tab3)


    fig_all = get_eval_fig(data)
    fig_vd = get_eval_fig(data_vd)
    fig_vs = get_eval_fig(data_vs)

    # image level 
    table2 = [["per figure", "Correct", "Wrong", "Score"], 
              ["VD", round(100 * fig_vd["correct"]/fig_vd["total"], 4), round(100 * fig_vd["inconsistent"]/fig_vd["total"], 4) + round(100 * fig_vd["wrong"]/fig_vd["total"], 4), round(fig_vd["score"], 4)], 
              ["VS", round(100 * fig_vs["correct"]/fig_vs["total"], 4), round(100 * fig_vs["inconsistent"]/fig_vs["total"], 4) + round(100 * fig_vs["wrong"]/fig_vs["total"], 4), round(fig_vs["score"], 4)], 
              ["Overall", round(100 * fig_all["correct"]/fig_all["total"], 4), round(100 * fig_all["inconsistent"]/fig_all["total"], 4) + round(100 * fig_all["wrong"]/fig_all["total"], 4), round(fig_all["score"], 4)]]
    tab2 = PrettyTable(table2[0])
    tab2.add_rows(table2[1:])

    pair_acc_gpt = round(100 * all_data["correct"]/all_data["total"], 4)
    figure_acc_gpt = round(100 * fig_all["correct"]/fig_all["total"], 4)
    easy_acc_gpt = round(100 * easy["correct"]/easy["total"], 4)
    hard_acc_gpt = round(100 * hard["correct"]/hard["total"], 4)



    print("##### Question Stats #####")
    print("Easy Questions: " + str(easy_vd["total_q"]) + "(Visual Dependent) + " + str(easy_vs["total_q"]) + "(Visual Supplement)")
    print("Hard Questions: " + str(hard_vd["total_q"]) + "(Visual Dependent) + " + str(hard_vs["total_q"]) + "(Visual Supplement)")
    print("Total Questions: " + str(all_data["total_q"]))


    print("##### Figure Stats #####")
    print("Visual Dependent Figures: " + str(fig_vd["total"]))
    print("Visual Supplement Figures: " + str(fig_vs["total"]))
    print("Total Figures: " + str(fig_all["total"]))

    print("##### Leaderboard Stats #####")

    table = [["", "Acc per question pair (qAcc)", "Acc per figure (fAcc)", "Acc per easy question (easy aAcc)", "Acc per hard question (hard aAcc)", "Acc per question (aAcc)"], 
              ["GPT Eval", pair_acc_gpt, figure_acc_gpt, easy_acc_gpt, hard_acc_gpt, q_acc_gpt]]
    leaderboard = PrettyTable(table[0])
    leaderboard.add_rows(table[1:])
    print(leaderboard)


    stats = yes_ratio_stats(data)

    table = [["", "Yes/No Bias (Pct Diff)", "Yes/No Bias (FP Ratio)", "Consistency Test (correct)", "Consistency Test (inconsistent)", "Consistency Test (wrong)", "LH", "VI", "Mixed"], 
              ["GPT Eval", stats["diff"], stats["fp"], round(100 * fig_all["correct"]/fig_all["total"], 4), round(100 * fig_all["inconsistent"]/fig_all["total"], 4), round(100 * fig_all["wrong"]/fig_all["total"], 4), round(100 * all_data["LH_cg"]/(all_data["LH_cg"] + all_data["VI_cg"] + all_data["Mix_cg"]), 4), round(100 * all_data["VI_cg"]/(all_data["LH_cg"] + all_data["VI_cg"] + all_data["Mix_cg"]), 4), round(100 * all_data["Mix_cg"]/(all_data["LH_cg"] + all_data["VI_cg"] + all_data["Mix_cg"]), 4)]]
    test = PrettyTable(table[0])
    test.add_rows(table[1:])
    print(test)
     
