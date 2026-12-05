#!/usr/bin/env python3
"""Convert a GSQ (compressed-tensors) quantization config into an exllamav3 EXL3 recipe.

GSQ decides *how many bits* each module deserves; EXL3 can consume that decision through
a per-tensor recipe. This maps the compressed-tensors `config_groups` targets onto the
tensor keys of the HF checkpoint, so the learned/selected bit allocation survives the
format change. Group size and integer packing do not carry over: EXL3 has its own codebook.
"""
import argparse, fnmatch, json, os, re
import yaml


def load_weight_map(model_dir):
    idx = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(idx):
        with open(idx) as f:
            return json.load(f)["weight_map"]
    return None


def is_quantizable(key):
    if not key.endswith(".weight"):
        return False
    base = key[:-len(".weight")]
    if base == "lm_head":
        return False
    return base.endswith((".q_proj", ".k_proj", ".v_proj", ".o_proj",
                          ".gate_proj", ".up_proj", ".down_proj"))


def target_matches(target, key):
    if not isinstance(target, str):
        return False
    if target.lower() == "linear":
        return True
    if target.startswith("re:"):
        return re.search(target[3:], key) is not None
    return key == target or fnmatch.fnmatchcase(key, target)


def target_score(target):
    # A broad "Linear" group is a fallback; an exact name beats a pattern, and a
    # pattern beats the catch-all. Later groups win ties (config_groups order).
    if not isinstance(target, str) or target.lower() == "linear":
        return 0
    if any(c in target for c in "*?[") or target.startswith("re:"):
        return 1
    return 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model dir (for tensor names)")
    ap.add_argument("--gsq-config", required=True, help="GSQ output config.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--head-bits", type=float, default=6)
    ap.add_argument("--default-bits", type=float, default=4)
    args = ap.parse_args()

    with open(args.gsq_config) as f:
        cfg = json.load(f)
    qcfg = cfg.get("quantization_config", cfg)
    groups = qcfg.get("config_groups") or {}
    ignore = qcfg.get("ignore") or []
    print(f"{len(groups)} config group(s), ignore={len(ignore)}")

    weight_map = load_weight_map(args.model)
    if weight_map is None:
        raise SystemExit("need model.safetensors.index.json for the tensor list")
    keys = sorted(k for k in weight_map if is_quantizable(k))

    tensors = {}
    hist = {}
    for key in keys:
        base = key[:-len(".weight")]
        if any(target_matches(t, base) for t in ignore):
            tensors[base] = 16
            hist[16] = hist.get(16, 0) + 1
            continue
        bits = None
        best = -1
        for g in groups.values():
            for t in g.get("targets", []):
                if target_matches(t, base) and target_score(t) >= best:
                    best = target_score(t)
                    bits = g.get("weights", {}).get("num_bits", g.get("num_bits"))
        bits = float(bits if bits is not None else args.default_bits)
        if bits not in (16, 8, 6, 5, 4, 3.5, 3, 2.5, 2, 1.5, 1):
            raise SystemExit(f"EXL3 has no {bits}-bit setting ({base})")
        tensors[base] = int(bits) if bits.is_integer() else bits
        hist[bits] = hist.get(bits, 0) + 1

    out = {
        "name": os.path.basename(args.out).removesuffix(".yaml"),
        "head_bits": args.head_bits,
        "tensors": tensors,
    }
    with open(args.out, "w") as f:
        yaml.safe_dump(out, f, sort_keys=False, width=120)
    print(f"{len(tensors)} tensors -> {args.out}")
    for b, n in sorted(hist.items()):
        print(f"  {b:>4} bit x{n}")


if __name__ == "__main__":
    main()
