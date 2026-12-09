"""Build tiny random-weight SD-like pipelines for the smoke test (no download needed).

    python tests/make_tiny_models.py [out_dir]
"""
import json, os, sys, torch
from pathlib import Path
from diffusers import (UNet2DConditionModel, AutoencoderKL, AutoencoderTiny, StableDiffusionPipeline,
                       EulerDiscreteScheduler, LCMScheduler, PNDMScheduler)
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

torch.manual_seed(0)
out_root = Path(sys.argv[1] if len(sys.argv) > 1 else "tiny_models")
out_root.mkdir(exist_ok=True, parents=True)

# ---- fake CLIP tokenizer (tiny BPE vocab) ----
tokdir = out_root / "_tok"
tokdir.mkdir(exist_ok=True)
chars = list("abcdefghijklmnopqrstuvwxyz0123456789,.!?'-")
vocab = {}
for c in chars:
    vocab[c] = len(vocab)
for c in chars:
    vocab[c + "</w>"] = len(vocab)
merges = [("t", "h"), ("th", "e</w>"), ("a", "n"), ("c", "a"), ("ca", "t</w>"), ("d", "o"), ("do", "g</w>"),
          ("p", "h"), ("o", "t"), ("ph", "ot"), ("phot", "o</w>"), ("o", "f</w>")]
for a, b in merges:
    vocab[a + b] = len(vocab)
vocab["<|startoftext|>"] = len(vocab)
vocab["<|endoftext|>"] = len(vocab)
(tokdir / "vocab.json").write_text(json.dumps(vocab))
(tokdir / "merges.txt").write_text("#version: 0.2\n" + "\n".join(f"{a} {b}" for a, b in merges) + "\n")
tok = CLIPTokenizer(vocab=vocab, merges=[tuple(m) for m in merges], model_max_length=77)
print("tokenizer class:", type(tok), "is_fast:", getattr(tok, "is_fast", None))
print(tok("a photo of the cat", padding="max_length", max_length=77, truncation=True).input_ids[:12])
V = len(tok)
print("vocab size", V, "pad", tok.pad_token, tok.pad_token_id, "bos", tok.bos_token_id, "eos", tok.eos_token_id)

def text_encoder(hidden):
    cfg = CLIPTextConfig(vocab_size=V, hidden_size=hidden, intermediate_size=hidden * 2, num_attention_heads=4,
                         num_hidden_layers=2, max_position_embeddings=77, projection_dim=hidden,
                         bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    return CLIPTextModel(cfg).eval()

def unet(cross_dim, time_cond_proj_dim=None, linear_proj=False):
    return UNet2DConditionModel(use_linear_projection=linear_proj,
        sample_size=8, in_channels=4, out_channels=4, block_out_channels=(32, 64, 64), layers_per_block=1,
        down_block_types=("CrossAttnDownBlock2D", "CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D", "CrossAttnUpBlock2D"),
        cross_attention_dim=cross_dim, attention_head_dim=4, norm_num_groups=8,
        time_cond_proj_dim=time_cond_proj_dim).eval()

def vae_kl():
    return AutoencoderKL(in_channels=3, out_channels=3, latent_channels=4, block_out_channels=(16, 32, 32, 32),
                         down_block_types=("DownEncoderBlock2D",) * 4, up_block_types=("UpDecoderBlock2D",) * 4,
                         layers_per_block=1, norm_num_groups=8, scaling_factor=0.18215).eval()

sched_cfg = dict(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", num_train_timesteps=1000)

def save(name, pipe):
    p = out_root / name
    pipe.save_pretrained(str(p))
    print("saved", p, sorted(os.listdir(p)))

# 1) SD1.5-like (PNDM scheduler in repo, epsilon)
save("tiny-sd15", StableDiffusionPipeline(vae=vae_kl(), text_encoder=text_encoder(32), tokenizer=tok, unet=unet(32),
     scheduler=PNDMScheduler(**sched_cfg, skip_prk_steps=True, steps_offset=1), safety_checker=None,
     feature_extractor=None, requires_safety_checker=False))
# 2) full-LCM-like (w-embedding via time_cond_proj_dim)
save("tiny-lcm", StableDiffusionPipeline(vae=vae_kl(), text_encoder=text_encoder(32), tokenizer=tok,
     unet=unet(32, time_cond_proj_dim=32), scheduler=LCMScheduler(**sched_cfg), safety_checker=None,
     feature_extractor=None, requires_safety_checker=False))
# 3) turbo-like (Euler trailing)
save("tiny-turbo", StableDiffusionPipeline(vae=vae_kl(), text_encoder=text_encoder(48), tokenizer=tok, unet=unet(48, linear_proj=True),
     scheduler=EulerDiscreteScheduler(**sched_cfg, timestep_spacing="trailing"), safety_checker=None,
     feature_extractor=None, requires_safety_checker=False))
# 4) TAESD-like
taesd = AutoencoderTiny(encoder_block_out_channels=(16, 16, 16, 16), decoder_block_out_channels=(16, 16, 16, 16),
                        num_encoder_blocks=(1, 1, 1, 1), num_decoder_blocks=(1, 1, 1, 1)).eval()
taesd.save_pretrained(str(out_root / "tiny-taesd"))
print("taesd cfg scaling_factor:", taesd.config.scaling_factor, "latent ch:", taesd.config.latent_channels)
print("tokenizer files:", sorted(os.listdir(out_root / "tiny-sd15" / "tokenizer")))
