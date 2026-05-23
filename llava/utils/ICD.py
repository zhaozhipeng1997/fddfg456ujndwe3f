import torch
device = torch.device("cuda") if torch.cuda.is_available() else "cpu"
def ICD(image, qu, model, max_new_tokens):
     
     image_cd = None
     text_cd = 'You are a confused object detector.'
     prompt_cd = qu[0].split("<ImageHere>")[0] + "<ImageHere>" + ' ' + text_cd + qu[0].split("<ImageHere>")[-1]
     with torch.inference_mode():
            with torch.no_grad():
                out = model.generate(
                    # {"image": norm(image), "prompt":qu},
                    prompt = qu,
                    image = image.half(),
                    images_cd=(image_cd.half() if image_cd is not None else None),
                    prompt_cd =prompt_cd,
                    use_nucleus_sampling=True, 
                    num_beams=3,
                    max_new_tokens=max_new_tokens,
                    output_attentions=False,
                    use_cache=False,
                    sample_greedy = True
                )
     return out[0]
