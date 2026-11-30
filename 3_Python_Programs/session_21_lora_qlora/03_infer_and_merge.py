"""
Session 21 - Part 5 - Use the LoRA adapter, then merge it into the base model.

Memory: a 7B model in 16-bit needs about 15 GB, which is very tight on a 16 GB Colab T4.
device_map="auto" moves layers that do not fit to the CPU (slower, but it works). If you trained
the smaller "Qwen/Qwen2.5-1.5B-Instruct" in 02_qlora_train.py, set BASE to it here too.

Run (GPU): python 03_infer_and_merge.py
"""
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen2.5-7B-Instruct"        # must be the same base model you trained the adapter on
tok = AutoTokenizer.from_pretrained(BASE)
base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float16, device_map="auto")   # 16-bit copy
model = PeftModel.from_pretrained(base, "outputs/ticket-lora")                                    # attach adapter

msg = [{"role": "user", "content": "hi my order 4432 hasnt come its been 2 weeks!!! need it for wedding saturday"}]
ids = tok.apply_chat_template(msg, add_generation_prompt=True, return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=150, do_sample=False)
print(tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True))

merged = model.merge_and_unload()                   # fold adapters into the weights: no extra latency
merged.save_pretrained("outputs/ticket-model-merged")
tok.save_pretrained("outputs/ticket-model-merged")
print("Merged model saved. Share just the adapter with: model.push_to_hub('your-name/ticket-lora')")
