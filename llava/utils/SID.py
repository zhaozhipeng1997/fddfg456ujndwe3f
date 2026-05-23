import torch
from PIL import Image
import torchvision.transforms as T

device = torch.device("cuda") if torch.cuda.is_available() else "cpu"
def SID(image, qu, model, max_new_tokens):
     # Temporarily disable FastV to avoid key_position issues
     model.llama_model.config.use_fast_v = False
     model.llama_model.config.fast_v_inplace = False
     model.llama_model.config.fast_v_sys_length = None
     model.llama_model.config.fast_v_image_token_length = None
     model.llama_model.config.fast_v_attention_rank = 100
     model.llama_model.config.fast_v_attention_rank_add = 100
     model.llama_model.config.fast_v_agg_layer = 2
     model.llama_model.model.reset_fastv()

     text_cd = None

     image = image.to(device)
     image_cd = image

     # Normalize image like in baseline_opera.py
     mean = (0.48145466, 0.4578275, 0.40821073)
     std = (0.26862954, 0.26130258, 0.27577711)
     norm = T.Normalize(mean, std)

     # Set key_position directly in the LLaMA model config for FastV
     # Use safer default values to avoid index out of bounds
    #      model.llama_model.config.key_position = {
    #          "image_start": 1,   # Safer starting position
    #          "image_end": 576,   # image_start + NUM_IMAGE_TOKENS - 1
    #          "response_start": 577,  # image_end + 1
    #      }

     

     
     with torch.inference_mode():
            with torch.no_grad():
                out = model.generate(
                        prompt=qu,
                        image=norm(image.half()),
                        images_cd=norm(image_cd.half()),  # Apply normalization to image_cd too
                        prompt_cd=None,
                        use_nucleus_sampling=True,
                        num_beams=3,
                        max_new_tokens=max_new_tokens,
                        output_attentions=False,
                        sample_greedy = True,
                        use_cache=False
                    )

     return out[0]
     
