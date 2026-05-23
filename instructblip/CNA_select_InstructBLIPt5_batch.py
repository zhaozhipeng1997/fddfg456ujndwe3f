import torch
import numpy as np
from transformers import CLIPModel, CLIPProcessor
from transformers import InstructBlipProcessor, InstructBlipForConditionalGeneration
import os
from PIL import Image
from tqdm import tqdm
import json
from scipy.stats import ttest_ind
from collections import Counter
import concurrent.futures
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torchvision.transforms as T
from config import INSTRUCTBLIP_FLAN_T5_XL, TOOL_DATASET_ROOT

LAYER_RANGE = list(range(24))
TOP_K = 18
PROMPT_TEMPLATE = "<ImageHere>What is the main object in this image? Answer with a single word."
NUM_TOP_TOKENS = 18
SIGNIFICANCE_LEVEL = 0.01
BATCH_SIZE = 0
NUM_WORKERS = 2
device = "cuda" if torch.cuda.is_available() else "cpu"

DATASET_PATHS = {
    "hammer": os.path.join(TOOL_DATASET_ROOT, "tools", "hammer"),
    "wrench": os.path.join(TOOL_DATASET_ROOT, "tools", "wrench"),
    "electric_drill": os.path.join(TOOL_DATASET_ROOT, "tools", "electric_drill"),
    "screwdriver": os.path.join(TOOL_DATASET_ROOT, "tools", "screwdriver"),
    "pliers": os.path.join(TOOL_DATASET_ROOT, "tools", "pliers"),
    "handsaw": os.path.join(TOOL_DATASET_ROOT, "tools", "handsaw"),
    "axe": os.path.join(TOOL_DATASET_ROOT, "shape_similarity", "axe"),
    "plunger": os.path.join(TOOL_DATASET_ROOT, "shape_similarity", "plunger"),
    "tennis_racket": os.path.join(TOOL_DATASET_ROOT, "shape_similarity", "tennis_racket"),
    "dumbbell": os.path.join(TOOL_DATASET_ROOT, "shape_similarity", "dumbbell"),
    "t_square": os.path.join(TOOL_DATASET_ROOT, "shape_similarity", "t_square"),
    "steel_ruler": os.path.join(TOOL_DATASET_ROOT, "material_similarity", "steel_ruler"),
    "metal_cup": os.path.join(TOOL_DATASET_ROOT, "material_similarity", "metal_cup"),
    "toolbox": os.path.join(TOOL_DATASET_ROOT, "scene_sharing", "toolbox"),
    "iron_nail": os.path.join(TOOL_DATASET_ROOT, "scene_sharing", "iron_nail"),
}

NON_TARGET_DIRS = {
    "wrench": os.path.join(TOOL_DATASET_ROOT, "tools", "wrench"),
    "electric_drill": os.path.join(TOOL_DATASET_ROOT, "tools", "electric_drill"),
    "screwdriver": os.path.join(TOOL_DATASET_ROOT, "tools", "screwdriver"),
    "pliers": os.path.join(TOOL_DATASET_ROOT, "tools", "pliers"),
    "handsaw": os.path.join(TOOL_DATASET_ROOT, "tools", "handsaw"),
    "steel_ruler": os.path.join(TOOL_DATASET_ROOT, "material_similarity", "steel_ruler"),
    "metal_cup": os.path.join(TOOL_DATASET_ROOT, "material_similarity", "metal_cup"),
    "toolbox": os.path.join(TOOL_DATASET_ROOT, "scene_sharing", "toolbox"),
    "iron_nail": os.path.join(TOOL_DATASET_ROOT, "scene_sharing", "iron_nail"),
    "axe": os.path.join(TOOL_DATASET_ROOT, "shape_similarity", "axe"),
    "plunger": os.path.join(TOOL_DATASET_ROOT, "shape_similarity", "plunger"),
    "tennis_racket": os.path.join(TOOL_DATASET_ROOT, "shape_similarity", "tennis_racket"),
    "dumbbell": os.path.join(TOOL_DATASET_ROOT, "shape_similarity", "dumbbell"),
    "t_square": os.path.join(TOOL_DATASET_ROOT, "shape_similarity", "t_square"),
}

def load_images_from_dir(dir_path, max_images=1000):
    
    images = []
    valid_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
    
    print(f"Scanning {dir_path} for images...")
    
    image_count = 0
    for root, _, files in os.walk(dir_path):
        if image_count >= max_images:
            break
            
        for filename in files:
            if image_count >= max_images:
                break
                
            if any(filename.lower().endswith(ext) for ext in valid_extensions):
                if image_count <= 5:
                    print(f"  Found: {filename}")
                img_path = os.path.join(root, filename)
                try:
                    image = Image.open(img_path).convert("RGB")
                    images.append(image)
                    image_count += 1
                    if image_count <= 5:
                        print(f"  Loaded: {img_path}")
                except Exception as e:
                    print(f"Error loading {img_path}: {str(e)[:50]}...")
    
    print(f"Loaded {len(images)} images from {dir_path}")
    return images

def batch_clip_filter(images, target_object, threshold=None, batch_size=32):
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    
    target_texts = [f"a photo of {target_object}", f"a {target_object} tool", f"{target_object} object"]
    text_inputs = clip_processor(text=target_texts, return_tensors="pt", padding=True).to(device)
    target_features = clip_model.get_text_features(**text_inputs).mean(dim=0)
    
    valid_images = []
    all_similarities = []
    
    for i in tqdm(range(0, len(images), batch_size), desc="CLIP filtering"):
        batch_images = images[i:i+batch_size]
        inputs = clip_processor(images=batch_images, return_tensors="pt", padding=True).to(device)
        image_features = clip_model.get_image_features(**inputs)
        
        similarities = torch.cosine_similarity(target_features.unsqueeze(0), image_features)
        all_similarities.extend(similarities.tolist())
        
        if threshold is None:
            similarities_tensor = torch.tensor(all_similarities)
            mean_sim = similarities_tensor.mean().item()
            std_sim = similarities_tensor.std().item()
            auto_threshold = mean_sim + 0.5 * std_sim
            threshold = max(0.20, min(0.30, auto_threshold))
            print(f"  Auto threshold for {target_object}: {threshold:.3f} (mean={mean_sim:.3f}, std={std_sim:.3f})")
        
        for j, sim in enumerate(similarities):
            if sim > threshold:
                valid_images.append(batch_images[j])
            else:
                if len(valid_images) < 5:
                    print(f"  Filtered out: similarity={sim:.3f} < threshold={threshold:.3f}")
    
    del clip_model
    return valid_images

def load_datasets(target_object, max_per_class=150):
    
    if target_object not in DATASET_PATHS:
        raise ValueError(f"Target object '{target_object}' not in available datasets. Available objects: {list(DATASET_PATHS.keys())}")
    
    with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        target_future = executor.submit(load_images_from_dir, DATASET_PATHS[target_object], max_per_class)
        
        non_target_futures = []
        for category, path in NON_TARGET_DIRS.items():
            if category != target_object:
                non_target_futures.append(executor.submit(
                    load_images_from_dir, path, max_per_class//len(NON_TARGET_DIRS)
                ))
        
        target_images = target_future.result()
        non_target_images = []
        for future in non_target_futures:
            non_target_images.extend(future.result())
    
    target_images = batch_clip_filter(target_images, target_object)
    
    torch.cuda.empty_cache()
    
    non_target_images = batch_clip_filter(non_target_images, target_object)
    
    torch.cuda.empty_cache()
    
    min_count = min(len(target_images), len(non_target_images))
    return target_images[:min_count], non_target_images[:min_count]

class ActivationExtractor:
    
    def __init__(self, model,processor):
        self.model = model
        self.processor = processor
        self.cache = {}
    
    def _get_image_hash(self, image):
        
        return hash(image.tobytes())
    
    def batch_extract(self, images, batch_size=BATCH_SIZE):
        
        all_activations = {layer: [] for layer in LAYER_RANGE}

        for img in tqdm(images, desc="Extracting activations"):
            img_hash = self._get_image_hash(img)

            if img_hash in self.cache:
                for layer in LAYER_RANGE:
                    all_activations[layer].append(self.cache[img_hash][layer])
            else:
                single_activations = self._process_single(img)

                self.cache[img_hash] = single_activations

                for layer in LAYER_RANGE:
                    all_activations[layer].append(single_activations[layer])

        for layer in LAYER_RANGE:
            if len(all_activations[layer]) > 0:
                all_activations[layer] = torch.stack(all_activations[layer])
            else:
                all_activations[layer] = torch.tensor([])
        return all_activations
    
    def _process_single(self, image):
        

        qu = "What is the main object in this image? Answer with a single word."
        inputs = self.processor(images=image, text=qu, return_tensors="pt").to(device)
        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                output_hidden_states=True,
                output_attentions=False,
                return_dict_in_generate=True,
                max_new_tokens=1
            )

            # print(f"Outputs type: {type(outputs)}")
            # print(f"Outputs attributes: {dir(outputs)}")
            # if hasattr(outputs, 'encoder_hidden_states'):
            #     print(f"encoder_hidden_states exists: {outputs.encoder_hidden_states is not None}")
            # if hasattr(outputs, 'decoder_hidden_states'):
            #     print(f"decoder_hidden_states exists: {outputs.decoder_hidden_states is not None}")
            # if hasattr(outputs, 'hidden_states'):
            #     print(f"hidden_states exists: {outputs.hidden_states is not None}")

        activations = {}

        if hasattr(outputs, 'encoder_hidden_states'):
            encoder_hidden_states = outputs.encoder_hidden_states
            # print(f"Encoder hidden states type: {type(encoder_hidden_states)}, length: {len(encoder_hidden_states)}")

            for layer in LAYER_RANGE:
                if layer + 1 < len(encoder_hidden_states):
                    hidden_state = encoder_hidden_states[layer + 1]
                    if hidden_state.dim() == 3:
                        layer_acts = hidden_state.mean(dim=1).cpu()
                        activations[layer] = layer_acts
                        # if layer == 0:
                        #     print(f"Layer {layer} encoder hidden state shape: {hidden_state.shape}")
                    else:
                        activations[layer] = torch.tensor([])
                else:
                    activations[layer] = torch.tensor([])
        elif hasattr(outputs, 'decoder_hidden_states'):
            decoder_hidden_states = outputs.decoder_hidden_states
            for layer in LAYER_RANGE:
                if layer < len(decoder_hidden_states) and decoder_hidden_states[layer] is not None:
                    hidden_state = decoder_hidden_states[layer]
                    if hidden_state.dim() == 3:
                        layer_acts = hidden_state.mean(dim=1).cpu()
                        activations[layer] = layer_acts
                    else:
                        activations[layer] = torch.tensor([])
                else:
                    activations[layer] = torch.tensor([])
        else:
            for layer in LAYER_RANGE:
                activations[layer] = torch.tensor([])

        for layer in LAYER_RANGE:
            if layer in activations and activations[layer].numel() > 0:
                if activations[layer].dim() == 3 and activations[layer].shape[1] == 1:
                    activations[layer] = activations[layer].squeeze(1)

        return activations

def analyze_neuron_semantics(extractor, images, neuron_info, num_tokens=NUM_TOP_TOKENS):
    
    if len(images) == 0:
        return []

    all_activations = extractor.batch_extract(images)
    all_logits = []

    for image in tqdm(images, desc="Extracting logits"):
        inputs = extractor.processor(images=image, text=PROMPT_TEMPLATE, return_tensors="pt").to(device)

        with torch.inference_mode():
            outputs = extractor.model.generate(
                **inputs,
                output_hidden_states=False,
                output_attentions=False,
                output_scores=True,
                return_dict_in_generate=True,
                max_new_tokens=1
            )
            if outputs.scores is not None and len(outputs.scores) > 0:
                single_logits = outputs.scores[-1].cpu()
                all_logits.append(single_logits)
            else:
                vocab_size = extractor.model.config.vocab_size
                empty_logits = torch.zeros(vocab_size)
                all_logits.append(empty_logits)

    all_logits = torch.cat(all_logits)

    results = []
    for (layer, neuron_idx) in neuron_info:
        layer = int(layer)
        neuron_idx = int(neuron_idx)

        if layer not in all_activations or all_activations[layer].numel() == 0:
            continue

        activation_shape = all_activations[layer].shape
        if len(activation_shape) == 3:  # (batch_size, 1, hidden_size)
            if neuron_idx >= activation_shape[2]:
                continue
            neuron_acts = all_activations[layer][:, 0, neuron_idx]
        else:
            if neuron_idx >= activation_shape[1]:
                continue
            neuron_acts = all_activations[layer][:, neuron_idx]

        if len(neuron_acts) > 0:
            top_indices = torch.topk(neuron_acts, k=min(5, len(neuron_acts))).indices.tolist()
        else:
            top_indices = []

        token_counter = Counter()
        stop_tokens = {'▁', '▁.', '▁,', '▁the', '▁a', '▁an', '▁and', '▁or', '▁is', '▁are', '▁in', '▁on', '▁at', '▁to', '▁of', '▁for', '▁with', '▁by', '▁as', '▁from', '▁that', '▁this', '▁these', '▁those', '▁it', '▁its', '▁their', '▁there', '▁here', '▁where', '▁when', '▁what', '▁which', '▁who', '▁whom', '▁whose', '▁how', '▁why', '▁can', '▁could', '▁may', '▁might', '▁will', '▁would', '▁shall', '▁should', '▁must', '▁have', '▁has', '▁had', '▁do', '▁does', '▁did', '▁be', '▁been', '▁being', '▁am', '▁is', '▁are', '▁was', '▁were', '▁not', '▁no', '▁yes', '▁but', '▁if', '▁then', '▁else', '▁so', '▁because', '▁since', '▁although', '▁though', '▁while', '▁when', '▁where', '▁why', '▁how', '▁all', '▁any', '▁both', '▁each', '▁few', '▁more', '▁most', '▁other', '▁some', '▁such', '▁only', '▁own', '▁same', '▁than', '▁too', '▁very', '▁s', '▁t', '▁can', '▁will', '▁just', '▁don', '▁should', '▁now', '▁d', '▁ll', '▁m', '▁o', '▁re', '▁ve', '▁y', '▁ain', '▁aren', '▁couldn', '▁didn', '▁doesn', '▁hadn', '▁hasn', '▁haven', '▁isn', '▁ma', '▁mightn', '▁mustn', '▁needn', '▁shan', '▁shouldn', '▁wasn', '▁weren', '▁won', '▁wouldn', '▁</s>', '</s>'}

        for idx in top_indices:
            if idx < len(all_logits):
                top_token_ids = all_logits[idx].topk(15).indices.tolist()
                tokens = extractor.processor.tokenizer.convert_ids_to_tokens(top_token_ids)
                filtered_tokens = [token for token in tokens if token not in stop_tokens and len(token.strip()) > 1]
                token_counter.update(filtered_tokens)

        top_tokens = [token for token, _ in token_counter.most_common(num_tokens)]

        results.append({
            "layer": layer,
            "neuron_index": neuron_idx,
            "top_tokens": top_tokens,
            "mean_activation": float(neuron_acts.mean().item()) if len(neuron_acts) > 0 else 0.0
        })

    return results

def main(model,processor,target_object="hammer"):
    
    print(f"Analyzing target object: {target_object}")
    
    target_images, non_target_images = load_datasets(target_object, max_per_class=100)
    print(f"Dataset loading complete: {len(target_images)} {target_object}, {len(non_target_images)} non-{target_object}")
    
    if len(target_images) == 0 or len(non_target_images) == 0:
        print("Error: dataset is empty, cannot proceed with analysis. Please check image paths and file formats.")
        return

    extractor = ActivationExtractor(model,processor)
    
    target_activations = extractor.batch_extract(target_images)
    
    torch.cuda.empty_cache()
    
    non_target_activations = extractor.batch_extract(non_target_images)
    
    torch.cuda.empty_cache()
    
    importance_scores = {}
    print("Computing per-layer neuron importance...")
    for layer in tqdm(LAYER_RANGE, desc="Processing layers"):
        target = target_activations[layer]
        non_target = non_target_activations[layer]

        if target.numel() == 0 or non_target.numel() == 0:
            importance_scores[layer] = torch.tensor([])
            print(f"Layer {layer}: Empty activations")
            continue

        print(f"Layer {layer} activation shape: {target.shape}")

        mean_diff = target.mean(dim=0) - non_target.mean(dim=0)
        std_target = target.std(dim=0)
        specificity = mean_diff / (non_target.std(dim=0) + 1e-8)

        _, p_values = ttest_ind(target.numpy(), non_target.numpy(), axis=0)
        sig_mask = torch.tensor(p_values < SIGNIFICANCE_LEVEL, dtype=torch.float)

        importance_scores[layer] = mean_diff * specificity * sig_mask

    top_neurons = []
    for layer in LAYER_RANGE:
        scores = importance_scores[layer]
        if scores.numel() == 0:
            print(f"Layer {layer}: No scores (empty)")
            continue

        scores = scores.numpy()
        print(f"Layer {layer} scores shape: {scores.shape}, min: {scores.min():.4f}, max: {scores.max():.4f}")

        if scores.size > 0:
            flattened_scores = scores.flatten()

            valid_indices = np.arange(len(flattened_scores))
            if len(valid_indices) > 0:
                top_indices = valid_indices[np.argsort(flattened_scores)[::-1][:min(TOP_K, len(valid_indices))]]

                for idx in top_indices:
                    if idx < len(flattened_scores) and flattened_scores[idx] > 0:
                        top_neurons.append((layer, int(idx)))
                        print(f"  Selected neuron {idx} with score {flattened_scores[idx]:.4f}")
        else:
            print(f"Layer {layer}: No valid scores")
    
    print(f"Selected {len(top_neurons)} significant neurons")
    
    neuron_results = analyze_neuron_semantics(extractor, target_images, top_neurons)
    
    output_filename = f"InstructBlipt5_neuron_collections/optimized_{target_object}_neurons.json"
    with open(output_filename, "w") as f:
        json.dump(neuron_results, f, indent=2, default=lambda x: x.item() if hasattr(x, 'item') else x)
    
    print(f"\nAnalysis complete. Results saved to {output_filename}")
def parse_args():
    parser = argparse.ArgumentParser(description="POPE-Adv evaluation on LVLMs.")
    parser.add_argument("--model", type=str, default="llava-1.5", help="model")
    parser.add_argument("--gpu-id", type=int, default=0, help="specify the gpu to load the model.")
    parser.add_argument("--data-path", type=str, default="", help="data path")
    parser.add_argument("--batch-size", type=int, default=1, help="batch size")
    parser.add_argument("--num_workers", type=int, default=1, help="num workers")
    parser.add_argument("--answers-file", type=str, default="")
    parser.add_argument("--target", "-t", type=str, default="hammer", 
                       help=f"Target object to analyze. Available options: {list(DATASET_PATHS.keys())}")
    parser.add_argument("--options")
    args = parser.parse_args()
    return args
if __name__ == "__main__":
    
    args = parse_args()
    print("Loading model...")
    # model_path = "instructblip-vicuna-7b"
    model_path = INSTRUCTBLIP_FLAN_T5_XL
    processor = InstructBlipProcessor.from_pretrained(model_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # model = InstructBlipForConditionalGeneration.from_pretrained(model_path,torch_dtype=torch.float16).to("cuda:0")
    model = InstructBlipForConditionalGeneration.from_pretrained(model_path).to("cuda:0")
    print(model)
    
    main(model,processor,args.target)
