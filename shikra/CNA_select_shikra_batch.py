import torch
import numpy as np
from transformers import CLIPModel, CLIPProcessor, BitsAndBytesConfig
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

from config import SHIKRA_7B, SHIKRA_REPO_ROOT, TOOL_DATASET_ROOT

# Add shikra repository to path
REPO_ROOT = SHIKRA_REPO_ROOT
sys.path.insert(0, str(REPO_ROOT))

# Import shikra modules
import mllm.dataset.process_function
from mmengine import Config
from mllm.dataset.process_function import PlainBoxFormatter
from mllm.dataset.builder import prepare_interactive
from mllm.models.builder.build_shikra import load_pretrained_shikra
from mllm.dataset.utils.transform import expand2square, box_xyxy_expand2square

# ====================== optimized configuration ======================
MODEL_PATH = SHIKRA_7B
LAYER_RANGE = list(range(32))  # analyze all 32 layers
TOP_K = 18
PROMPT_TEMPLATE = "What is in this image? Answer with a single word."
NUM_TOP_TOKENS = 18
SIGNIFICANCE_LEVEL = 0.01
BATCH_SIZE = 2  # reduce batch size to handle more layers
NUM_WORKERS = 2  # reduce the number of worker threads to save memory

# Shikra model configuration
MODEL_ARGS = Config(dict(
    type="shikra", version="v1",
    model_name_or_path=MODEL_PATH,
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
    model_max_length=2048,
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

TRAIN_ARGS = Config(dict(fp16=True, bf16=False, device="cuda", fsdp=None))

# dataset path configuration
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

# non-target object datasets (for comparison)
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

# ====================== utility functions ======================
def load_images_from_dir(dir_path, max_images=1000):
    images = []
    valid_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
    
    print(f"Scanning {dir_path} for images...")
    
    # recursively traverse with os.walk
    image_count = 0
    for root, _, files in os.walk(dir_path):
        if image_count >= max_images:
            break
            
        for filename in files:
            if image_count >= max_images:
                break
                
            if any(filename.lower().endswith(ext) for ext in valid_extensions):
                if image_count <= 5:  # show the first 5 found image files
                    print(f"  Found: {filename}")
                img_path = os.path.join(root, filename)
                try:
                    image = Image.open(img_path).convert("RGB")
                    images.append(image)
                    image_count += 1
                    if image_count <= 5:  # show the first 5 successfully loaded images
                        print(f"  Loaded: {img_path}")
                except Exception as e:
                    print(f"Error loading {img_path}: {str(e)[:50]}...")
    
    print(f"Loaded {len(images)} images from {dir_path}")
    return images

def batch_clip_filter(images, target_object, threshold=None, batch_size=32):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    
    # generate text features for the target object
    target_texts = [f"a photo of {target_object}", f"a {target_object} tool", f"{target_object} object"]
    text_inputs = clip_processor(text=target_texts, return_tensors="pt", padding=True).to(device)
    target_features = clip_model.get_text_features(**text_inputs).mean(dim=0)
    
    valid_images = []
    all_similarities = []
    
    # batch processing
    for i in tqdm(range(0, len(images), batch_size), desc="CLIP filtering"):
        batch_images = images[i:i+batch_size]
        inputs = clip_processor(images=batch_images, return_tensors="pt", padding=True).to(device)
        image_features = clip_model.get_image_features(**inputs)
        
        # compute similarities in batch
        similarities = torch.cosine_similarity(target_features.unsqueeze(0), image_features)
        all_similarities.extend(similarities.tolist())
        
        # if no threshold is specified, use an automatic threshold
        if threshold is None:
            # compute similarity statistics
            similarities_tensor = torch.tensor(all_similarities)
            mean_sim = similarities_tensor.mean().item()
            std_sim = similarities_tensor.std().item()
            auto_threshold = mean_sim + 0.5 * std_sim  # mean + 0.5 standard deviations
            threshold = max(0.20, min(0.30, auto_threshold))  # constrain it to the 0.20-0.30 range
            print(f"  Auto threshold for {target_object}: {threshold:.3f} (mean={mean_sim:.3f}, std={std_sim:.3f})")
        
        # batch filtering
        for j, sim in enumerate(similarities):
            if sim > threshold:
                valid_images.append(batch_images[j])
            else:
                if len(valid_images) < 5:  # show the first 5 filtered-out images and their similarities
                    print(f"  Filtered out: similarity={sim:.3f} < threshold={threshold:.3f}")
    
    del clip_model
    return valid_images

def load_datasets(target_object, max_per_class=150):
    # check whether the target object exists
    if target_object not in DATASET_PATHS:
        raise ValueError(f"Target object '{target_object}' not in available datasets. Available objects: {list(DATASET_PATHS.keys())}")
    
    # load images in parallel
    with concurrent.futures.ThreadPoolExecutor(max_workers=NUM_WORKERS) as executor:
        # target object images
        target_future = executor.submit(load_images_from_dir, DATASET_PATHS[target_object], max_per_class)
        
        # non-target object images (excluding the target object itself)
        non_target_futures = []
        for category, path in NON_TARGET_DIRS.items():
            if category != target_object:  # exclude the target object itself
                non_target_futures.append(executor.submit(
                    load_images_from_dir, path, max_per_class//len(NON_TARGET_DIRS)
                ))
        
        target_images = target_future.result()
        non_target_images = []
        for future in non_target_futures:
            non_target_images.extend(future.result())
    
    # batch CLIP filtering (ensure target-object images actually contain the target object, and non-target images do not)
    target_images = batch_clip_filter(target_images, target_object)
    
    # clear memory
    torch.cuda.empty_cache()
    
    non_target_images = batch_clip_filter(non_target_images, target_object)
    
    # clear memory again
    torch.cuda.empty_cache()
    
    # balance the dataset
    min_count = min(len(target_images), len(non_target_images))
    return target_images[:min_count], non_target_images[:min_count]

# ====================== model inference optimization ======================
class ActivationExtractor:
    def __init__(self, model, preprocessor):
        self.model = model
        self.preprocessor = preprocessor
        self.cache = {}  # image hash -> activations
    
    def _get_image_hash(self, image):
        return hash(image.tobytes())
    
    def batch_extract(self, images, batch_size=BATCH_SIZE):
        all_activations = {layer: [] for layer in LAYER_RANGE}
        uncached_images = []
        cache_keys = []
        
        # check cache
        for img in images:
            img_hash = self._get_image_hash(img)
            if img_hash in self.cache:
                for layer in LAYER_RANGE:
                    all_activations[layer].append(self.cache[img_hash][layer])
            else:
                uncached_images.append(img)
                cache_keys.append(img_hash)
        
        # batch process uncached images
        for i in range(0, len(uncached_images), batch_size):
            batch_images = uncached_images[i:i+batch_size]
            batch_activations = self._process_batch(batch_images)
            
            # cache the results
            for j, img_hash in enumerate(cache_keys[i:i+batch_size]):
                self.cache[img_hash] = {
                    layer: batch_activations[layer][j] for layer in LAYER_RANGE
                }
                for layer in LAYER_RANGE:
                    all_activations[layer].append(batch_activations[layer][j])
        
        # convert to tensor
        for layer in LAYER_RANGE:
            if len(all_activations[layer]) > 0:
                all_activations[layer] = torch.stack(all_activations[layer])
            else:
                # if there are no activations, create an empty tensor
                all_activations[layer] = torch.tensor([])
        return all_activations
    
    def _process_batch(self, images):
        activations = {}

        for img in images:
            # Prepare single image input
            pil_img = img.convert("RGB")
            ds = prepare_interactive(MODEL_ARGS, self.preprocessor)
            ds.set_image(expand2square(pil_img))
            ds.append_message(role=ds.roles[0], message=PROMPT_TEMPLATE, boxes=[], boxes_seq=[])
            model_inputs = ds.to_model_input()
            model_inputs["images"] = model_inputs["images"].half().cuda()

            with torch.inference_mode():
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    # use generate to obtain hidden states during generation
                    outputs = self.model.generate(
                        **model_inputs,
                        max_new_tokens=10,
                        output_hidden_states=True,
                        return_dict_in_generate=True,
                        do_sample=False
                    )

                    # extract hidden states at token positions related to the target object during generation
                    for layer in LAYER_RANGE:
                        if layer not in activations:
                            activations[layer] = []

                        if outputs.hidden_states is not None and len(outputs.hidden_states) > 0:
                            # take the hidden states from the last generation step (most likely to contain target-object information)
                            last_step_hidden_states = outputs.hidden_states[-1]
                            if layer < len(last_step_hidden_states):
                                # take the activation of the last token
                                last_token_acts = last_step_hidden_states[layer][:, -1, :].cpu()
                                activations[layer].append(last_token_acts)

        # Stack activations for each layer
        for layer in LAYER_RANGE:
            if layer in activations and len(activations[layer]) > 0:
                activations[layer] = torch.cat(activations[layer], dim=0)

        return activations

# ====================== semantic analysis optimization ======================
def get_target_object_tokens(tokenizer, target_object):
    """get tokens related to the target object"""
    # encode the target object into tokens
    target_tokens = tokenizer.encode(target_object, add_special_tokens=False)
    target_token_strings = tokenizer.convert_ids_to_tokens(target_tokens)

    # get synonyms, related words, and semantic expansions for the target object
    related_words = []
    semantic_extensions = []
    chinese_related = []

    if target_object == "hammer":
        related_words = ["hammer", "mallet", "sledgehammer", "gavel"]
        chinese_related = ["hammer", "mallet", "sledge", "gavel"]
        semantic_extensions = ["hit", "strike", "nail", "construction", "tool", "metal", "wood", "pound", "drive", "forge"]
    elif target_object == "wrench":
        related_words = ["wrench", "spanner", "adjustable wrench", "socket wrench"]
        chinese_related = ["wrench", "spanner", "adjustable", "socket"]
        semantic_extensions = ["tighten", "loosen", "nut", "bolt", "tool", "mechanical", "repair", "turn", "rotate", "twist"]
    elif target_object == "electric_drill":
        related_words = ["electric drill", "power drill", "cordless drill", "hammer drill"]
        chinese_related = ["drill", "electric", "cordless", "power"]
        semantic_extensions = ["drill", "hole", "screw", "construction", "power tool", "battery", "rotate", "bore", "pierce"]
    elif target_object == "screwdriver":
        related_words = ["screwdriver", "phillips screwdriver", "flathead screwdriver", "driver"]
        chinese_related = ["screwdriver", "phillips", "flathead", "driver"]
        semantic_extensions = ["screw", "fasten", "unscrew", "tool", "repair", "electronics", "assembly", "turn", "twist"]
    elif target_object == "pliers":
        related_words = ["pliers", "pincers", "nippers", "forceps"]
        chinese_related = ["pliers", "pincers", "nippers", "grip"]
        semantic_extensions = ["grip", "hold", "cut", "tool", "wire", "metal", "clamp", "pinch", "snip"]
    elif target_object == "axe":
        related_words = ["axe", "hatchet", "tomahawk", "splitting axe"]
        chinese_related = ["axe", "hatchet", "tomahawk", "blade"]
        semantic_extensions = ["chop", "cut", "wood", "firewood", "tool", "sharp", "blade", "split", "hew"]

    # add related-word tokens
    for word in related_words:
        try:
            word_tokens = tokenizer.encode(word, add_special_tokens=False)
            word_token_strings = tokenizer.convert_ids_to_tokens(word_tokens)
            target_token_strings.extend(word_token_strings)
        except:
            pass

    # add semantic-expansion tokens
    for word in semantic_extensions:
        try:
            word_tokens = tokenizer.encode(word, add_special_tokens=False)
            word_token_strings = tokenizer.convert_ids_to_tokens(word_tokens)
            target_token_strings.extend(word_token_strings)
        except:
            pass

    # add Chinese-related-word tokens
    for word in chinese_related:
        try:
            word_tokens = tokenizer.encode(word, add_special_tokens=False)
            word_token_strings = tokenizer.convert_ids_to_tokens(word_tokens)
            target_token_strings.extend(word_token_strings)
        except:
            pass

    # filter and deduplicate
    filtered_tokens = []
    for token in set(target_token_strings):
        # filter out special characters, but allow single-character tokens (Chinese)
        if not token.startswith('<') and not token.endswith('>') and token.strip():
            filtered_tokens.append(token)

    return filtered_tokens
def analyze_neuron_semantics(extractor, images, neuron_info, target_object, num_tokens=NUM_TOP_TOKENS):
    # check whether the image list is empty
    if len(images) == 0:
        return []

    # prefetch all activations
    all_activations = extractor.batch_extract(images)

    # get tokens related to the target object
    target_tokens = get_target_object_tokens(extractor.preprocessor["text"], target_object)
    print(f"Target object '{target_object}' related tokens: {target_tokens}")

    # prefetch all logits for analysis
    all_logits = []
    all_generated_texts = []

    for i in range(0, len(images), BATCH_SIZE):
        batch_images = images[i:i+BATCH_SIZE]

        # Prepare inputs using shikra data preparation
        batch_logits = []
        batch_texts = []

        for img in batch_images:
            pil_img = img.convert("RGB")
            ds = prepare_interactive(MODEL_ARGS, extractor.preprocessor)
            ds.set_image(expand2square(pil_img))
            ds.append_message(role=ds.roles[0], message=PROMPT_TEMPLATE, boxes=[], boxes_seq=[])
            model_inputs = ds.to_model_input()
            model_inputs["images"] = model_inputs["images"].half().cuda()

            with torch.inference_mode():
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    # get the logits for the last token
                    outputs = extractor.model(
                        **model_inputs,
                        output_hidden_states=False
                    )
                    # get the logits for the last token
                    last_token_logits = outputs.logits[:, -1, :].cpu()
                    batch_logits.append(last_token_logits)

                    # also generate the full response for semantic validation
                    generated = extractor.model.generate(
                        **model_inputs,
                        max_new_tokens=20,
                        do_sample=False,
                        pad_token_id=extractor.preprocessor["text"].eos_token_id
                    )
                    # extract only the model-generated text portion (remove the input question)
                    input_length = model_inputs["input_ids"].shape[1]
                    generated_ids = generated[:, input_length:]
                    generated_text = extractor.preprocessor["text"].batch_decode(generated_ids, skip_special_tokens=True)[0]

                    # clean the generated text and remove possible duplicates or irrelevant content
                    generated_text = generated_text.strip()
                    # if the generated text ends with punctuation, keep it; otherwise add a period
                    if generated_text and not generated_text[-1] in ['.', '!', '?', '。', '！', '？']:
                        generated_text = generated_text + '.'

                    batch_texts.append(generated_text)

        if batch_logits:
            all_logits.append(torch.cat(batch_logits, dim=0))
        if batch_texts:
            all_generated_texts.extend(batch_texts)

    if all_logits:
        all_logits = torch.cat(all_logits)
    else:
        all_logits = torch.tensor([])

    results = []
    for (layer, neuron_idx) in neuron_info:
        # ensure Python native integer types
        layer = int(layer)
        neuron_idx = int(neuron_idx)

        # Check if we have activations for this layer
        if layer not in all_activations or all_activations[layer].numel() == 0:
            continue

        neuron_acts = all_activations[layer][:, neuron_idx]

        # find the image index with the highest activation value
        if neuron_acts.numel() == 0:
            continue
        top_indices = torch.topk(neuron_acts, k=min(15, len(neuron_acts))).indices.tolist()

        # analyze the generated text corresponding to these high-activation images
        token_counter = Counter()
        target_token_counter = Counter()
        semantic_scores = {}

        for idx in top_indices:
            if idx < len(all_generated_texts):
                generated_text = all_generated_texts[idx]

                # tokenize the generated text and count tokens
                generated_tokens = extractor.preprocessor["text"].tokenize(generated_text)
                token_counter.update(generated_tokens)

                # specifically count tokens related to the target object
                for token in generated_tokens:
                    if token in target_tokens:
                        target_token_counter[token] += 1

                # analyze the semantic relevance of the generated text
                generated_text_lower = generated_text.lower()
                # check whether the generated text contains target-object-related words
                for target_word in [target_object] + target_tokens:
                    if target_word.lower() in generated_text_lower:
                        target_token_counter[target_word] += 3  # extra points

                # loose matching: check whether the generated text contains partial target-object words
                for target_word in [target_object]:
                    # if it is Chinese, check whether it contains a single character
                    if any(char in generated_text_lower for char in target_word):
                        target_token_counter[target_word] += 1  # partial-match bonus

        # compute the semantic relevance score - mainly based on target-object tokens in the generated text
        for token in target_tokens:
            if token in target_token_counter:
                semantic_scores[token] = target_token_counter[token] * 5  # high weight for target-object tokens

        # if there are too few target-object tokens, add some high-frequency tokens as a supplement
        if len(semantic_scores) < num_tokens // 2:
            # add some high-frequency non-target tokens
            for token, count in token_counter.most_common(num_tokens):
                if token not in semantic_scores and len(semantic_scores) < num_tokens:
                    semantic_scores[token] = count

        # build the top-tokens list, sorted by semantic relevance score
        sorted_tokens = sorted(semantic_scores.items(), key=lambda x: x[1], reverse=True)

        # prefer tokens with high semantic relevance
        top_tokens = []
        for token, score in sorted_tokens:
            if len(top_tokens) < num_tokens:
                top_tokens.append(token)

        # compute the target-object token ratio and semantic quality score
        target_token_count = len([t for t in top_tokens if t in target_tokens])
        target_token_ratio = target_token_count / len(top_tokens) if top_tokens else 0

        # improved semantic quality score: combine multiple factors
        # 1. target-object token ratio (weight 0.5)
        # 2. target-object token count (weight 0.3)
        # 3. activation strength (weight 0.2)

        # normalize the activation strength (0-1 range)
        activation_norm = min(neuron_acts.mean().item() / 5.0, 1.0)  # relax the activation-strength range to 0-5

        # compute the semantic quality score
        semantic_quality = (
            0.5 * target_token_ratio +
            0.3 * min(target_token_count / 3.0, 1.0) +  # up to 3 target tokens, with increased weight
            0.2 * activation_norm
        )

        results.append({
            "layer": layer,
            "neuron_index": neuron_idx,
            "top_tokens": top_tokens,
            "target_token_ratio": target_token_ratio,
            "semantic_quality": semantic_quality,
            "mean_activation": float(neuron_acts.mean().item()),  # convert to Python float
            "activation_std": float(neuron_acts.std().item()),
            "activation_range": float(neuron_acts.max().item() - neuron_acts.min().item())
        })

    return results

# ====================== optimized main function ======================
def main(target_object="hammer"):
    # device setup
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"Analyzing target object: {target_object}")
    
    # 1. load data in parallel
    target_images, non_target_images = load_datasets(target_object, max_per_class=100)
    print(f"Dataset loading complete: {len(target_images)} {target_object}, {len(non_target_images)} non-{target_object}")
    
    # check whether the dataset is empty
    if len(target_images) == 0 or len(non_target_images) == 0:
        print("Error: dataset is empty, cannot proceed with analysis. Please check image paths and file formats.")
        return

    # 2. initialize the activation extractor (with cache)
    extractor = ActivationExtractor(model, preprocessor)
    
    # 3. batch extract activations (process in chunks to reduce memory usage)
    target_activations = extractor.batch_extract(target_images)
    
    # clear memory
    torch.cuda.empty_cache()
    
    non_target_activations = extractor.batch_extract(non_target_images)
    
    # clear memory again
    torch.cuda.empty_cache()
    
    # 4. compute importance (optimized version)
    importance_scores = {}
    print("Computing per-layer neuron importance...")
    for layer in tqdm(LAYER_RANGE, desc="Processing layers"):
        target = target_activations[layer]
        non_target = non_target_activations[layer]
        
        # check whether the tensor is empty
        if target.numel() == 0 or non_target.numel() == 0:
            importance_scores[layer] = torch.tensor([])
            continue
            
        # compute statistical metrics
        mean_diff = target.mean(dim=0) - non_target.mean(dim=0)
        std_target = target.std(dim=0)
        specificity = mean_diff / (non_target.std(dim=0) + 1e-8)
        
        # compute p-values (vectorized)
        _, p_values = ttest_ind(target.numpy(), non_target.numpy(), axis=0)
        sig_mask = torch.tensor(p_values < SIGNIFICANCE_LEVEL, dtype=torch.float)
        
        # composite score
        importance_scores[layer] = mean_diff * specificity * sig_mask
    
    # 5. select top neurons
    top_neurons = []
    for layer in LAYER_RANGE:
        scores = importance_scores[layer]
        if scores.numel() == 0:
            continue
        scores = scores.numpy()
        top_indices = np.argsort(scores)[::-1][:TOP_K]
        for idx in top_indices:
            if scores[idx] > 0:
                # convert to Python native integers
                top_neurons.append((layer, int(idx)))
    
    print(f"Selected {len(top_neurons)} significant neurons")
    
    # 6. efficient semantic analysis
    neuron_results = analyze_neuron_semantics(extractor, target_images, top_neurons, target_object)

    # 7. quality filtering and sorting
    print("\nPerforming neuron semantic quality filtering...")

    # print statistics for the raw results first to understand the data distribution
    if neuron_results:
        qualities = [r.get("semantic_quality", 0) for r in neuron_results]
        ratios = [r.get("target_token_ratio", 0) for r in neuron_results]
        print(f"Raw data statistics:")
        print(f"  Semantic quality range: {min(qualities):.3f} - {max(qualities):.3f}, average: {sum(qualities)/len(qualities):.3f}")
        print(f"  Target object ratio range: {min(ratios):.3f} - {max(ratios):.3f}, average: {sum(ratios)/len(ratios):.3f}")

    # progressive filtering strategy
    filtered_results = []

    # first round: strict filtering (high-quality neurons)
    strict_filtered = []
    for result in neuron_results:
        if result.get("semantic_quality", 0) > 0.15 and result.get("target_token_ratio", 0) > 0.10:
            strict_filtered.append(result)

    # second round: moderate filtering (if strict filtering yields too few results)
    if len(strict_filtered) < 10:
        print("Strict filtering yielded few results, using moderate filtering...")
        for result in neuron_results:
            if result.get("semantic_quality", 0) > 0.08 and result.get("target_token_ratio", 0) > 0.05:
                if result not in strict_filtered:
                    strict_filtered.append(result)

    # third round: loose filtering (if there are still too few results)
    if len(strict_filtered) < 8:
        print("Moderate filtering still yielded few results, using loose filtering...")
        # sort by semantic quality and take the top 20
        sorted_results = sorted(neuron_results, key=lambda x: x.get("semantic_quality", 0), reverse=True)
        strict_filtered = sorted_results[:min(20, len(sorted_results))]

    # fourth round: ensure at least some results
    if len(strict_filtered) == 0 and len(neuron_results) > 0:
        print("No filter conditions met, keeping top 10 neurons by semantic quality...")
        sorted_results = sorted(neuron_results, key=lambda x: x.get("semantic_quality", 0), reverse=True)
        strict_filtered = sorted_results[:min(10, len(sorted_results))]

    filtered_results = strict_filtered

    print(f"Retained after filtering {len(filtered_results)} neurons (original: {len(neuron_results)})")

    # debug info: show filtered-out neuron information
    if len(filtered_results) < len(neuron_results) and len(neuron_results) > 0:
        print("\nExamples of filtered-out neurons (top 5):")
        filtered_out = [r for r in neuron_results if r not in filtered_results]
        for i, result in enumerate(filtered_out[:5]):
            print(f"  neurons {result['layer']}-{result['neuron_index']}: "
                  f"quality={result.get('semantic_quality', 0):.3f}, "
                  f"ratio={result.get('target_token_ratio', 0):.3f}, "
                  f"top_tokens={result.get('top_tokens', [])[:3]}")

    # sort by semantic quality
    filtered_results.sort(key=lambda x: x.get("semantic_quality", 0), reverse=True)

    # 8. save the results
    output_filename = f"shikra_neuron_semantics/optimized_{target_object}_neurons.json"
    with open(output_filename, "w") as f:
        # ensure all data is JSON-serializable
        json.dump(filtered_results, f, indent=2, default=lambda x: x.item() if hasattr(x, 'item') else x)

    # print high-quality neuron statistics
    if filtered_results:
        avg_quality = sum(r.get("semantic_quality", 0) for r in filtered_results) / len(filtered_results)
        avg_target_ratio = sum(r.get("target_token_ratio", 0) for r in filtered_results) / len(filtered_results)
        print(f"\nHigh-quality neuron statistics:")
        print(f"  Average semantic quality: {avg_quality:.3f}")
        print(f"  Average target object token ratio: {avg_target_ratio:.3f}")
        print(f"  Highest semantic quality: {filtered_results[0].get('semantic_quality', 0):.3f}")

    print(f"\nAnalysis complete. Results saved to {output_filename}")

if __name__ == "__main__":
    # parse command-line arguments
    parser = argparse.ArgumentParser(description="Detect neurons in Shikra model related to specific objects")
    parser.add_argument("--target", "-t", type=str, default="hammer",
                       help=f"Target object to analyze. Available options: {list(DATASET_PATHS.keys())}")
    args = parser.parse_args()

    # load the model (only once)
    print("Loading model...")
    model, preprocessor = load_pretrained_shikra(MODEL_ARGS, TRAIN_ARGS)

    # manually set target_processor
    from mllm.dataset.process_function import prepare_target_processor
    model, preprocessor = prepare_target_processor(model, preprocessor, MODEL_ARGS, TRAIN_ARGS)

    if not getattr(model, "is_quantized", False):
        model.to(dtype=torch.float16, device="cuda")

    main(args.target)
