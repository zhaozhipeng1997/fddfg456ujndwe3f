import torch
import numpy as np
from transformers import LlavaForConditionalGeneration, AutoProcessor, CLIPModel, CLIPProcessor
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

from config import LLAVA_15_7B_HF, TOOL_DATASET_ROOT

# ====================== optimized configuration ======================
MODEL_PATH = LLAVA_15_7B_HF
LAYER_RANGE = list(range(32))  # analyze all 32 layers
# The default top-neuron count is specified via the --top-k-list command-line argument
PROMPT_TEMPLATE = "USER: <image>\nWhat is in this image? Answer with a single word.\nASSISTANT:"
NUM_TOP_TOKENS = 18
SIGNIFICANCE_LEVEL = 0.01
BATCH_SIZE = 2  # reduce batch size to handle more layers
NUM_WORKERS = 2  # reduce the number of worker threads to save memory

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
    def __init__(self, model, processor):
        self.model = model
        self.processor = processor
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
        inputs = self.processor(
            text=[PROMPT_TEMPLATE] * len(images),
            images=images,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.model.device)
        
        with torch.inference_mode():
            outputs = self.model(
                **inputs, 
                output_hidden_states=True,
                output_attentions=False
            )
            
            activations = {}
            for layer in LAYER_RANGE:
                # average over all tokens (batch_size, seq_len, hidden_size) -> (batch_size, hidden_size)
                layer_acts = outputs.hidden_states[layer].mean(dim=1).cpu()
                activations[layer] = layer_acts
        
        return activations

# ====================== semantic analysis optimization ======================
def analyze_neuron_semantics(extractor, images, neuron_info, num_tokens=NUM_TOP_TOKENS):
    # check whether the image list is empty
    if len(images) == 0:
        return []
    
    # prefetch all activations
    all_activations = extractor.batch_extract(images)
    all_logits = []
    
    # prefetch all logits (batch processing)
    for i in range(0, len(images), BATCH_SIZE):
        batch_images = images[i:i+BATCH_SIZE]
        inputs = extractor.processor(
            text=[PROMPT_TEMPLATE] * len(batch_images),
            images=batch_images,
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(extractor.model.device)
        
        with torch.inference_mode():
            outputs = extractor.model(**inputs)
            batch_logits = outputs.logits[:, -1].cpu()
            all_logits.append(batch_logits)
    
    all_logits = torch.cat(all_logits)
    
    results = []
    for (layer, neuron_idx) in neuron_info:
        # ensure Python native integer types
        layer = int(layer)
        neuron_idx = int(neuron_idx)
        
        neuron_acts = all_activations[layer][:, neuron_idx]
        
        # find the image index with the highest activation value
        top_indices = torch.topk(neuron_acts, k=5).indices.tolist()
        
        # count high-frequency tokens
        token_counter = Counter()
        for idx in top_indices:
            top_token_ids = all_logits[idx].topk(10).indices.tolist()
            tokens = extractor.processor.tokenizer.convert_ids_to_tokens(top_token_ids)
            token_counter.update(tokens)
        
        # get the top tokens
        top_tokens = [token for token, _ in token_counter.most_common(num_tokens)]
        
        results.append({
            "layer": layer,
            "neuron_index": neuron_idx,
            "top_tokens": top_tokens,
            "mean_activation": float(neuron_acts.mean().item())  # convert to Python float
        })
    
    return results

# ====================== optimized main function ======================
def main(target_object="hammer", top_k_list=None):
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
    extractor = ActivationExtractor(model, processor)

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

    # if no top_k_list is provided, use the default value
    if top_k_list is None:
        top_k_list = [18]

    # loop over each top_k value
    for top_k in top_k_list:
        print(f"\n=== Analyzing top_k = {top_k} ===")

        # 5. select top neurons
        top_neurons = []
        for layer in LAYER_RANGE:
            scores = importance_scores[layer]
            if scores.numel() == 0:
                continue
            scores = scores.numpy()
            top_indices = np.argsort(scores)[::-1][:top_k]
            for idx in top_indices:
                if scores[idx] > 0:
                    # convert to Python native integers
                    top_neurons.append((layer, int(idx)))

        print(f"Selected {len(top_neurons)} significant neurons")

        # 6. efficient semantic analysis
        neuron_results = analyze_neuron_semantics(extractor, target_images, top_neurons)

        # 7. save the results
        output_filename = f"optimized_{target_object}_neurons_top{top_k}.json"
        with open(output_filename, "w") as f:
            # ensure all data is JSON-serializable
            json.dump(neuron_results, f, indent=2, default=lambda x: x.item() if hasattr(x, 'item') else x)

        print(f"Analysis complete. Results saved to {output_filename}")

if __name__ == "__main__":
    # parse command-line arguments
    parser = argparse.ArgumentParser(description="Detect neurons in LLaVA model related to specific objects")
    parser.add_argument("--target", "-t", type=str, default="hammer",
                       help=f"Target object to analyze. Available options: {list(DATASET_PATHS.keys())}")
    parser.add_argument("--top-k-list", type=str, default="18,36,72,144",
                       help="List of top neuron counts to test, comma-separated, e.g. '18,36,72,144'")
    args = parser.parse_args()

    # parse top-k-list
    top_k_list = [int(x.strip()) for x in args.top_k_list.split(',')]
    
    # load the model (only once)
    print("Loading model...")
    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    model = LlavaForConditionalGeneration.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16,
        device_map="auto",
    ).eval()
    
    main(args.target, top_k_list)
