import torch
import torch.nn.functional as F


def add_diffusion_noise(image_tensor, device, noise_step=500):
    
    num_steps = 1000
    
    betas = torch.linspace(-6, 6, num_steps, device=device)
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
    
    return q_x(image_tensor, noise_step)


def vcd_logits_processing(original_logits, distorted_logits, cd_alpha=0.5, cd_beta=0.1, device="cuda"):
    
    top_k = 50
    
    topk_values, _ = torch.topk(original_logits, top_k, dim=-1)
    cutoff = topk_values[:, :, -1].unsqueeze(-1)
    
    diffs = (1 + cd_alpha) * original_logits - cd_alpha * distorted_logits
    
    cd_logits = diffs.masked_fill(original_logits < cutoff, -float("inf"))
    
    return cd_logits


def vcd_generate_step(model, input_ids, images, images_cd=None, 
                      cd_alpha=0.5, cd_beta=0.1, **model_kwargs):
    
    model_inputs = model.prepare_inputs_for_generation(input_ids, pixel_values=images, **model_kwargs)
    
    outputs = model(**model_inputs)
    next_token_logits = outputs.logits[:, :, -1, :]  # Get last token logits
    
    if images_cd is not None:
        import copy
        model_kwargs_cd = copy.deepcopy(model_kwargs)
        model_kwargs_cd['use_cache'] = False
        model_kwargs_cd['past_key_values'] = None
        model_inputs_cd = model.prepare_inputs_for_generation(input_ids, pixel_values=images_cd, **model_kwargs_cd)
        
        outputs_cd = model(**model_inputs_cd)
        next_token_logits_cd = outputs_cd.logits[:, :, -1, :]
        
        next_token_logits = vcd_logits_processing(
            next_token_logits, next_token_logits_cd, cd_alpha, cd_beta, model.device
        )
    
    model_kwargs = model._update_model_kwargs_for_generation(
        outputs, model_kwargs, is_encoder_decoder=model.config.is_encoder_decoder
    )
    
    return next_token_logits, model_kwargs


def vcd_generate(model, input_ids, images, images_cd=None, cd_alpha=0.5, cd_beta=0.1, **generation_kwargs):
    
    device = model.device
    
    model_kwargs = {
        'attention_mask': generation_kwargs.get('attention_mask'),
        'position_ids': generation_kwargs.get('position_ids'),
        'past_key_values': generation_kwargs.get('past_key_values'),
        'inputs_embeds': generation_kwargs.get('inputs_embeds'),
        'use_cache': generation_kwargs.get('use_cache', True),
        'output_attentions': generation_kwargs.get('output_attentions', False),
        'output_hidden_states': generation_kwargs.get('output_hidden_states', False),
        'return_dict': generation_kwargs.get('return_dict', True),
        'cache_position': torch.arange(input_ids.shape[1], device=device),
    }
    
    for key in ['attention_mask', 'position_ids', 'past_key_values', 'inputs_embeds', 
               'use_cache', 'output_attentions', 'output_hidden_states', 'return_dict', 'cache_position']:
        generation_kwargs.pop(key, None)
    
    generation_config = model.generation_config
    generation_config.update(**generation_kwargs)
    
    if 'max_new_tokens' in generation_kwargs:
        max_new_tokens = generation_kwargs['max_new_tokens']
        generation_config.max_length = input_ids.shape[1] + max_new_tokens
        generation_kwargs.pop('max_new_tokens', None)
    
    unfinished_sequences = torch.ones(input_ids.shape[0], dtype=torch.long, device=device)
    output_ids = input_ids.clone()
    
    while True:
        next_token_logits, model_kwargs = vcd_generate_step(
            model, output_ids, images, images_cd, cd_alpha, cd_beta, **model_kwargs
        )
        
        next_token_logits = next_token_logits / generation_config.temperature
        
        if generation_config.top_k > 0:
            # Top-k filtering
            top_k = min(generation_config.top_k, next_token_logits.size(-1))
            indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
            next_token_logits = next_token_logits.masked_fill(indices_to_remove, -float('inf'))
        
        if generation_config.top_p < 1.0:
            # Top-p (nucleus) filtering
            sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            
            # Remove tokens with cumulative probability above the threshold
            sorted_indices_to_remove = cumulative_probs > generation_config.top_p
            # Shift the indices to the right to keep also the first token above the threshold
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            
            indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
            next_token_logits = next_token_logits.masked_fill(indices_to_remove, -float('inf'))
        
        probs = F.softmax(next_token_logits, dim=-1)
        
        # Handle batch dimension for multinomial
        if probs.dim() == 3:  # [batch_size, 1, vocab_size]
            probs = probs.squeeze(1)  # [batch_size, vocab_size]
        
        # Sample next tokens
        next_tokens = torch.multinomial(probs, num_samples=1)
        
        # Ensure proper shapes for concatenation
        if next_tokens.dim() == 1:
            next_tokens = next_tokens.unsqueeze(0)
        
        # Update output sequence
        output_ids = torch.cat([output_ids, next_tokens], dim=-1)
        
        unfinished_sequences = unfinished_sequences * (next_tokens.squeeze(-1) != generation_config.eos_token_id).long()
        if unfinished_sequences.max() == 0 or output_ids.shape[-1] >= generation_config.max_length:
            break
    
    return output_ids