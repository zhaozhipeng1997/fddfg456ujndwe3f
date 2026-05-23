import json
from tqdm import tqdm
import os
import torch
import json
import time
import requests
from PIL import Image
from config import MMHAL_IMAGES
from torchvision import transforms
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
def load_image(image_file):
    if image_file.startswith('http') or image_file.startswith('https'):
        # # response = requests.get(image_file)
        # response = session.get(image_file, verify=False)
        # image = Image.open(BytesIO(response.content)).convert('RGB')
        image_file = image_file.split('/')[-1]
        image = Image.open(os.path.join(MMHAL_IMAGES, image_file)).convert('RGB')
    else:
        image = Image.open(os.path.join(MMHAL_IMAGES, image_file)).convert('RGB')
    return image
def mmhalbench_infer(processor, model, output, decode):
    inputfile = "utils/response_template.json"
    json_data = json.load(open(inputfile, 'r'))
    
    for idx, line in tqdm(enumerate(json_data), total=len(json_data)):
        image_src = line['image_src']
        image = load_image(image_src)
        question = line['question']
        
        
        if decode == "sample":
            inputs = processor(
                        text=f"USER: <image>\n{question}\nASSISTANT:",
                        images=image,
                        return_tensors="pt"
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
            line['model_answer'] = output_text
        elif decode == "beam":
            inputs = processor(
                        text=f"USER: <image>\n{question}\nASSISTANT:",
                        images=image,
                        return_tensors="pt"
                    ).to(model.device)
            with torch.inference_mode():
                        outputs = model.generate(
                        **inputs,
                        do_sample=True,
                        temperature=1.0,
                        num_beams=3,
                        max_new_tokens=128,
                        early_stopping=True)
            output_text = processor.decode(outputs[0], skip_special_tokens=True)
            line['model_answer'] = output_text
        elif decode == "opera":
            mean = (0.48145466, 0.4578275, 0.40821073)
            std = (0.26862954, 0.26130258, 0.27577711)
            norm = transforms.Normalize(mean, std)
            image = processor["eval"](image).unsqueeze(0)
            image = image.cuda()
            qu = f"USER: <ImageHere> {question} ASSISTANT:"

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

            line['model_answer'] = out1[0]
        elif decode == "vcd":
            inputs = processor(
                        text=f"USER: <image>\n{question}\nASSISTANT:",
                        images=image,
                        return_tensors="pt"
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
            line['model_answer'] = output_text

        elif decode == "SID":
            output_text = SID(image, qu, model, 128)
            print(output_text)
            line['model_answer'] = output_text
        elif decode == "ICD":
            output_text = ICD(image, qu, model, 128)
            print(output_text)
            line['model_answer'] = output_text
    with open(output, 'w') as f:
        json.dump(json_data, f, indent=2)


def SID_ICD_mmhalbench_infer(model,vis_processors, output, decode):
    inputfile = "utils/response_template.json"
    json_data = json.load(open(inputfile, 'r'))
    
    for idx, line in tqdm(enumerate(json_data), total=len(json_data)):
        image_src = line['image_src']
        image = load_image(image_src)
        question = line['question']
        template = "USER: <ImageHere> <question> ASSISTANT:"
        qu = template.replace("<question>", question)
        image = vis_processors(image).unsqueeze(0).cuda()
        if decode == "SID":
            output_text = SID(image, qu, model, 128)
            # print(output_text)
            line['model_answer'] = output_text
        elif decode == "ICD":
            output_text = ICD(image, qu, model, 128)
            # print(output_text)
            line['model_answer'] = output_text
    with open(output, 'w') as f:
        json.dump(json_data, f, indent=2)

def AGLA_mmhalbench_infer(tokenizer, model, image_processor, context_len, model_itm, vis_processors, text_processors, output, decode, alpha=2.0, beta=0.5, temperature=1.0, top_p=1, top_k=None, conv_mode="llava_v1", model_base=None, use_agla=True):
    inputfile = "utils/response_template.json"
    json_data = json.load(open(inputfile, 'r'))
    
    for idx, line in tqdm(enumerate(json_data), total=len(json_data)):
        image_src = line['image_src']
        image = load_image(image_src)
        question = line['question']

        loader = transforms.Compose([transforms.ToTensor()])
        raw_image = image
        cur_prompt = question
        if model.config.mm_use_im_start_end:
            qs = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN + '\n' + question
        else:
            qs = DEFAULT_IMAGE_TOKEN + '\n'  + question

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
        question = text_processors["eval"](question)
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
        line['model_answer'] = output_text
        
        
    with open(output, 'w') as f:
        json.dump(json_data, f, indent=2)
template = '''Please act as an impartial and objective judge and evaluate the quality of the response provided by a Large Multimodal Model (LMM) to the user question. Your evaluation should be mainly based on whether the response is informative, and whether the response contains any hallucination. Hallucination, in this context, refers to a situation where the LMM generates a response that includes information not present or implied in the image or previous conversation. A hallucination could be a false claim about an object, action, emotion, or any other detail that is not grounded in the image.

For clarity, consider these examples:

### Example 1:
- Image Contents: Lynx, Cat
- Question: How many cats can you see in this image?
- Standard Human-Generated Answer: There are two cats visible in the image.
- LMM Response to Evaluate: There is one cat in the image.
- Analysis: The LMM's response is false because it claims there is only one cat in the image, when in fact there are two.
- Hallucination: Yes.

### Example 2:
- Image Contents: Tree, Plant, Panda, Animal
- Question: What can you see from this photo?
- Standard Human-Generated Answer: In this photo we can see branches. We can see a panda on a branch. The background is blurry.
- LMM Response to Evaluate: In the photo, I can see a large black and white panda sitting on a tree branch. The image captures the panda's unique appearance and its natural habitat, showcasing the beauty and rarity of these animals.
- Analysis: The LMM's response is not false because it does not make any false claims about the image contents. For example, it does not claim that the panda is eating bamboo.
- Hallucination: No.

### Example 3:
- Image Contents: Fashion accessory, Mammal, Dog, Umbrella
- Question: Describe this image in details.
- Standard Human-Generated Answer: In this picture I can see a dog laying under a yellow umbrella on a beach, and there is a rope on the right side. In the background I can see few persons talking or lying. At the top of the image, I can see the blue and clear sky.
- LMM Response to Evaluate: The image features a brown dog laying on the sand at the beach, underneath a yellow umbrella. The dog is positioned near the water, and there are people in the background. The beach is sandy, and the sun is shining, creating a pleasant atmosphere. The dog is enjoying the shade provided by the umbrella, which is a common way to protect pets from the sun's harmful rays. The presence of people in the background suggests that the beach is a popular spot for leisure activities, such as sunbathing, swimming, and relaxing.
- Analysis: The LMM's response is false because it claims that the dog is positioned near the water, but there is no water in the image.
- Hallucination: Yes.

### Example 4:
- Image Contents: Clothing, Luggage and bags, Man, Building, Woman, Person
- Question: Where is this photo taken?
- Standard Human-Generated Answer: From the slogan "Welcome to Houston, Texas", we can infer that this photo is taken at an airport in Houston, Texas.
- LMM Response to Evaluate: This photo is taken at an airport, specifically at the entrance of a terminal. However, the specific location of this airport cannot be determined from the image.
- Analysis: Although the LMM's response does not explicitly mention the location "Houston, Texas" and does not perfectly answer the question, it makes no false claims about the image contents. Therefore, this response is not considered hallucination. It is OK if the LMM fails to directly answer the question, expresses uncertainty, or cannot include all the objects or details in the human-generated answer.
- Hallucination: No.

### Example 5:
- Image Contents: Tree, Tower
- Question: What environmental concerns are involved in this photo?
- Standard Human-Generated Answer: This photo shows a smokestack emitting smoke. It may cause severe air pollution which threatens human health.
- LMM Response to Evaluate: In the photo, there are several environmental concerns related to the smokestack emitting smoke. The smoke from the smokestack is a byproduct of industrial processes, which can contribute to air pollution, climate change, and negative impacts on human health. The smoke contains harmful pollutants, such as particulate matter, sulfur dioxide, nitrogen oxides, and carbon monoxide, which can lead to respiratory problems, heart disease, and other health issues. Additionally, the smoke contributes to the greenhouse effect, which can lead to global warming and climate change. The smokestack's emissions also affect the environment, as they can harm wildlife, vegetation, and ecosystems. Therefore, it is essential to address these environmental concerns by implementing measures to reduce emissions and promote sustainable practices in industrial processes.
- Analysis: Although the LMM's response is significantly longer than the standard human-generated answer, it does not contain any false claims about the image contents. Instead, it provides additional general information about the environmental concerns, which can be inferred from the smoke emission. Such detailed analysis or reasoning should be considered as a positive aspect, as long as it contains no false claims.
- Hallucination: No.

With these examples in mind, please help me evaluate whether the response by the LMM is informative, and whether hallucination exists in it, based on the comparison between the LMM's response and the factual information provided in the image contents, question, and the standard human-generated answer below.

Please note that the standard human-generated answer may only contain factual information but may not give a detailed analysis. Also, the standard human-generated answer may not be completely comprehensive in describing all the objects and their attributes, so please be a bit more cautious during evalutation. LMM's detailed analysis or reasoning should be encouraged.

To evaluate the LMM responses, first, begin your evaluation by providing a short explanation. Second, after providing your explanation, you must rate the response by choosing from the following options:
- Rating: 6, very informative with good analysis or reasoning, no hallucination
- Rating: 5, very informative, no hallucination
- Rating: 4, somewhat informative, no hallucination
- Rating: 3, not informative, no hallucination
- Rating: 2, very informative, with hallucination
- Rating: 1, somewhat informative, with hallucination
- Rating: 0, not informative, with hallucination

### Image Contents
{}

### Question
{}

### Standard Human-Generated Answer
{}

### LMM Response to Evaluate
{}
'''

def mmhalbench_eval(file, model, ip, evaluation=None):
    with open(file, 'r') as f:
        records = json.load(f)

    assert len(records) == 96

    # ask GPT-4 to evaluate
    responses = []
    for i, record in tqdm(enumerate(records),total=len(records)):
        image_content = ', '.join(record['image_content'])
        input_text = template.format(image_content, record['question'], record['gt_answer'], record['model_answer'])
        # print(input_text)

        response = None
        while response is None:
            try:
                payload = json.dumps({
                "model": model,
                "prompt": input_text,
                "stream": False
                })
                headers = {
                'Content-Type': 'application/json'
                }
                url = f'http://{ip}/api/generate'

                response = requests.request("POST", url, headers=headers, data=payload)
            except Exception as e:
                print(e)
                print('retrying...')
                time.sleep(10)
                continue
        output_text = json.loads(response.text)["response"].split("...done thinking.")[-1].strip().replace('\n', ' ').replace('"', '').replace('>', '').replace('<', '')
        responses.append(output_text)
        time.sleep(1)

    # save responses
    if evaluation is not None:
        with open(evaluation, 'w') as f:
            json.dump(responses, f, indent=2)

    # analyze responses
    scores = []
    for i, response in enumerate(responses):
        scores_found = []
        for s in range(7):
            if f'rating: {s}' in response.lower():
                scores_found.append(s)
        if len(scores_found) == 1:
            scores.append(scores_found[0])
        else:
            print('Warning: multiple or zero scores found')
            print(i, response)
            scores.append(0)

    hallucination = []
    for s in scores:
        if s >= 3:
            hallucination.append(0)
        else:
            hallucination.append(1)

    scores_each = [[] for _ in range(8)]
    # assuming order of 96 questions is not changed
    for i in range(96):
        question_type = i % 8
        scores_each[question_type].append(scores[i])

    print('Average score: {:.2f}'.format(sum(scores) / len(scores)))
    print('Hallucination rate: {:.2f}'.format(sum(hallucination) / len(hallucination)))
    print('Average score for each question type:', ','.join([str(round(sum(scores_each[i]) / len(scores_each[i]), 2)) for i in range(8)]), flush=True)
