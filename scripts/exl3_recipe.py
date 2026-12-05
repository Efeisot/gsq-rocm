#!/usr/bin/env python3
"""Turn a class/rules bit policy (optionally an RCO layer assignment) into an exllamav3
EXL3 recipe YAML.

The recipe keys are the same tensor keys the exllamav3 MiniCPM5 arch builds, so the output
can be passed straight to convert.py -rcp.

Policy YAML:

    name: minicpm5-15b-exl3-4bpw
    head_bits: 6
    default_bits: 4.0
    rules:
      - match: '*.self_attn.q_proj'
        bits: 5.0
      - match: '*.mlp.experts.*.down_proj'
        bits: 4.0
      - match: 'model.layers.0.mlp.*'
        bits: 5.0

Later rules override earlier ones. Use --rco-json with rco_search_quant.py --save-json:
its `assignment` is keyed by full module name, so it maps onto recipe keys directly. If
the file only has coarser layer names, the layer value is applied and can be adjusted
per projection type by --down-offset/--gate-offset (in bits).
"""
import argparse, fnmatch, json, os, re, sys


def load_weight_map(model_dir):
    idx = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(idx):
        with open(idx) as f:
            return json.load(f)["weight_map"]
    # Single-file checkpoint
    from safetensors import safe_open
    for fn in sorted(os.listdir(model_dir)):
        if fn.endswith(".safetensors"):
            with safe_open(os.path.join(model_dir, fn), framework="pt") as f:
                return {k: fn for k in f.keys()}
    raise SystemExit(f"no safetensors found in {model_dir}")


QUANT_SUFFIXES = (".q_proj", ".k_proj", ".v_proj", ".o_proj",
                  ".gate_proj", ".up_proj", ".down_proj")


def is_quantizable(key):
    if not key.endswith(".weight"):
        return False
    stem = key[:-len(".weight")]
    if stem == "lm_head":
        return False
    return stem.endswith(QUANT_SUFFIXES)


def classify(key):
    if ".mlp.experts." in key:
        return "routed_expert"
    if ".mlp.shared_experts." in key:
        return "shared_expert"
    if re.match(r"model\.layers\.\d+\.mlp\.", key):
        return "dense_mlp"
    if ".self_attn." in key:
        return "attention"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rco-json", default=None)
    ap.add_argument("--down-offset", type=float, default=0.0)
    ap.add_argument("--gate-offset", type=float, default=0.0)
    ap.add_argument("--audit-json", default=None)
    args = ap.parse_args()

    import yaml
    with open(args.policy) as f:
        policy = yaml.safe_load(f)
    head_bits = float(policy.get("head_bits", 6))
    default_bits = float(policy.get("default_bits", 4.0))
    rules = policy.get("rules") or []

    rco_bits, layer_bits = {}, {}
    if args.rco_json:
        with open(args.rco_json) as f:
            rco = json.load(f)
        for name, bw in rco.get("assignment", {}).items():
            rco_bits[name] = float(bw)
            m = re.search(r"layers\.(\d+)", name)
            if m:
                layer_bits[int(m.group(1))] = float(bw)

    weight_map = load_weight_map(args.model)
    keys = sorted(k for k in weight_map if is_quantizable(k))
    if not keys:
        raise SystemExit("no quantizable tensors found")

    tensors, audit = {}, []
    total_numel = total_bits = 0
    for key in keys:
        bits = default_bits
        base = key[:-len(".weight")]
        for rule in rules:
            if fnmatch.fnmatchcase(base, rule["match"]):
                bits = float(rule["bits"])
        if base in rco_bits:
            bits = rco_bits[base]
        else:
            m = re.search(r"layers\.(\d+)\.", key)
            if m and int(m.group(1)) in layer_bits:
                bits = layer_bits[int(m.group(1))]
                if key.endswith(".down_proj.weight"):
                    bits += args.down_offset
                elif key.endswith(".gate_proj.weight"):
                    bits += args.gate_offset
        if bits not in (16, 8, 6, 5, 4, 3.5, 3, 2.5, 2, 1.5, 1):
            raise SystemExit(f"unsupported bitrate {bits} for {key}")
        from safetensors import safe_open
        tensors[key[:-len(".weight")]] = bits
        audit.append({"key": key, "bits": bits, "class": classify(key)})

    # Weight count needs the actual shapes; read headers only.
    for fn in sorted({v for k, v in weight_map.items() if k[:-len(".weight")] in tensors}):
        from safetensors import safe_open
        with safe_open(os.path.join(args.model, fn), framework="pt") as f:
            for k in f.keys():
                if k in weight_map and k[:-len(".weight")] in tensors:
                    n = 1
                    for d in f.get_slice(k).get_shape():
                        n *= d
                    total_numel += n
                    total_bits += n * tensors[k[:-len(".weight")]]
    achieved = total_bits / total_numel if total_numel else 0.0

    out = {
        "name": policy.get("name", os.path.basename(args.policy)),
        "target_bpw": float(policy.get("target_bpw", achieved)),
        "achieved_bpw": round(achieved, 4),
        "head_bits": head_bits,
        "tensors": {k: (int(v) if float(v).is_integer() else v) for k, v in tensors.items()},
    }
    with open(args.out, "w") as f:
        yaml.safe_dump(out, f, sort_keys=False, width=120)

    hist = {}
    for a in audit:
        hist[(a["class"], a["bits"])] = hist.get((a["class"], a["bits"]), 0) + 1
    print(f"{len(tensors)} tensors, {total_numel/1e9:.3f} G weights, {achieved:.4f} bpw -> {args.out}")
    for (cls, bits), n in sorted(hist.items()):
        print(f"  {cls:<15} {bits:>4} bit  x{n}")
    if args.audit_json:
        with open(args.audit_json, "w") as f:
            json.dump(audit, f, indent=1)


if __name__ == "__main__":
    main()
