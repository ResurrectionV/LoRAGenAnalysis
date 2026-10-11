"""Generate n adapters per task with a trained DnD checkpoint. Condition = 128 prompts drawn at random from the parquet
given for the task in --specs (the prompts of its SFT training rows in the task-level table).
usage: python -m dnd_port.sample_dnd --ckpt CKPT.pt --pools_json POOLS.json --specs SPECS.json --out GEN_DIR --n 5
       SPECS.json: {task: parquet with a "prompt" column}"""
import argparse, os, sys, json, random, shutil, glob, torch, pandas as pd, safetensors.torch as sft
from transformers import AutoTokenizer, AutoModel
from dnd_port.dnd_full import build_features, EXTRACTOR, NUM_TEXTS, MAX_TEXT_LEN, Model
from dnd_port.lora_tokenizer import get_tokenizer
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--pools_json", required=True); ap.add_argument("--specs", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=5); ap.add_argument("--tasks", default="", help="json pool list to generate for (default: all of --pools_json)")
ap.add_argument("--base", default="Qwen/Qwen3-1.7B-Base"); ap.add_argument("--tokenizer_variant", default=""); a = ap.parse_args()
dev = torch.device("cuda"); tk = get_tokenizer(a.base, a.tokenizer_variant); tt = AutoTokenizer.from_pretrained(EXTRACTOR)
pools = json.load(open(a.pools_json)); specs = json.load(open(a.specs)); GEN = json.load(open(a.tasks)) if a.tasks else pools
# de-normalisation: per-module (mean, std) averaged over every 20th member of the training pools
sc = None; n = 0
for p in pools:
    for f in sorted(glob.glob(p["path"] + "/step*/adapter_model.safetensors"))[::20]:
        s = tk.tokenize({k: v for k, v in sft.load_file(f, device="cpu").items() if ".lora_" in k})[1]; sc = s if sc is None else sc + s; n += 1
sc = sc / n
blob = torch.load(a.ckpt, map_location="cpu", weights_only=False)
feats = build_features(tk.total_tokens, tk.token_h, 256, MAX_TEXT_LEN)
model = Model(config={"features": feats, "condition_dim": tuple(feats[0]), "kernel_size": 9}, criterion_weight=torch.ones(1, tk.total_tokens, 1, 1), extractor_type="BERT",
              extra_condition_module=AutoModel.from_pretrained(EXTRACTOR), freeze_extra_condition=True).to(dev).eval()
model.load_state_dict(blob["model"], strict=False)
for p in GEN:
    t = p["dataset"]; pr = pd.read_parquet(specs[t])["prompt"].tolist(); cfg = glob.glob(p["path"] + "/step*/adapter_config.json")[0]
    for s in range(a.n):
        rng = random.Random(1000 * s + hash(t) % 997)     # run with PYTHONHASHSEED=0 for a fixed draw
        txt = [pr[rng.randrange(len(pr))] for _ in range(NUM_TEXTS)]
        enc = tt(txt, padding="max_length", truncation=True, max_length=MAX_TEXT_LEN, return_tensors="pt")
        cond = {"input_ids": enc["input_ids"][None].to(dev), "attention_mask": enc["attention_mask"][None].to(dev)}
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): out = model(source=None, mask=None, condition=cond, target=None, generate=True)
        sd = tk.detokenize(out[0].float().cpu(), sc); d = f"{a.out}/{t}/g{s}"; os.makedirs(d, exist_ok=True)
        sft.save_file({k: v.contiguous() for k, v in sd.items()}, f"{d}/adapter_model.safetensors"); shutil.copy(cfg, f"{d}/adapter_config.json")
    print(f"  {t}: {a.n} written", flush=True)
