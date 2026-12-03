"""Crossed 30-run protocol and aggregation helpers preserved from supplied adaptor."""
import os, json
from typing import Optional, Dict, Any, List
import pandas as pd
from utils import normalize_prompt_id

def parse_int_list(value: str) -> List[int]:
    if value is None or str(value).strip() == "":
        return []
    return [int(x.strip()) for x in str(value).split(",") if x.strip()]

def resolve_template_path(root: str, template: str, heldout_prompt: str, seed: int, base_ckpt_prefix: str) -> str:
    rel = template.format(
        base_ckpt_prefix=base_ckpt_prefix,
        heldout_prompt=heldout_prompt,
        seed=seed,
    )
    return os.path.join(root, rel)

def read_training_config(base_ckpt_dir: str) -> Dict[str, Any]:
    p = os.path.join(base_ckpt_dir, "training_config.json")
    if not os.path.exists(p):
        return {}
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)

def check_base_checkpoint_matches_seed(base_ckpt_dir: str, heldout_prompt: str, seed: int, strict: bool):
    cfg = read_training_config(base_ckpt_dir)
    if not cfg:
        return
    problems = []
    if cfg.get("seed") is not None and int(cfg["seed"]) != int(seed):
        problems.append(f"expected seed {seed}, checkpoint seed={cfg['seed']}")
    if cfg.get("heldout_prompt") is not None and normalize_prompt_id(cfg["heldout_prompt"]) != normalize_prompt_id(heldout_prompt):
        problems.append(f"expected heldout {heldout_prompt}, checkpoint heldout={cfg['heldout_prompt']}")
    if problems:
        msg = f"Checkpoint mismatch at {base_ckpt_dir}: " + "; ".join(problems)
        if strict: raise ValueError(msg)
        print("WARNING:", msg, flush=True)

def _parse_seed_dir_name(name: str) -> Optional[int]:
    if not name.startswith("seed_"): return None
    try: return int(name.split("seed_",1)[1])
    except Exception: return None

def _seed_filter_from_args(seeds_arg: str) -> Optional[set]:
    if seeds_arg is None or str(seeds_arg).strip().lower() == "all": return None
    return set(parse_int_list(seeds_arg))

def discover_split_runs(split_prompt_dir: str, seeds_arg: str) -> List[Dict[str, Any]]:
    runs = []
    fixed_test = os.path.join(split_prompt_dir, "test.tsv")
    filt = _seed_filter_from_args(seeds_arg)
    seed_entries = []
    if os.path.exists(fixed_test):
        for d in os.listdir(split_prompt_dir):
            full = os.path.join(split_prompt_dir, d)
            if not os.path.isdir(full): continue
            seed = _parse_seed_dir_name(d)
            if seed is None: continue
            if filt is not None and seed not in filt: continue
            seed_entries.append((seed,d,full))
    if seed_entries:
        for seed,name,full in sorted(seed_entries):
            runs.append({"split_dir": full, "run_name": name, "run_seed": int(seed), "test_path": fixed_test, "split_format": "fixed_test_seed_dirs"})
        return runs

    # Legacy compatibility, though 30-run crossing requires seed_* directories.
    for d in sorted(os.listdir(split_prompt_dir)):
        full = os.path.join(split_prompt_dir,d)
        if d.startswith("repeat_") and os.path.isdir(full):
            runs.append({"split_dir": full, "run_name": d, "run_seed": None, "test_path": os.path.join(full,"test.tsv"), "split_format": "legacy_repeat_dirs"})
    return runs

def build_crossed_30_run_schedule(split_runs, base_seeds, primary_adaptation_seed, repeat_adaptation_seed):
    if len(base_seeds) != 5:
        raise ValueError(f"30-run design requires exactly five base seeds, got {base_seeds}")
    if int(primary_adaptation_seed) == int(repeat_adaptation_seed):
        raise ValueError("repeat_adaptation_seed must differ from seed")

    by_seed = {}
    for r in split_runs:
        s = r.get("run_seed")
        if s is None:
            raise ValueError("30-run design requires fixed-test seed_* split folders")
        s = int(s)
        if s in by_seed: raise ValueError(f"Duplicate split seed {s}")
        by_seed[s] = r
    split_seeds = list(by_seed.keys())
    if len(split_seeds) != 5:
        raise ValueError(f"30-run design requires exactly five split seeds, got {split_seeds}")
    if set(map(int, base_seeds)) != set(split_seeds):
        raise ValueError(f"Base and split seeds must match: base={base_seeds}, split={split_seeds}")

    out, run_id = [], 1
    for b in base_seeds:
        for s in split_seeds:
            r = by_seed[int(s)]
            out.append({**r, "run_id": run_id, "base_seed": int(b), "split_seed": int(s), "adaptation_seed": int(primary_adaptation_seed), "is_repeat": False, "schedule_phase": "crossed_5x5", "run_name": f"run_{run_id:02d}_B{b}_S{s}_A{primary_adaptation_seed}"})
            run_id += 1
    for s in base_seeds:
        r = by_seed[int(s)]
        out.append({**r, "run_id": run_id, "base_seed": int(s), "split_seed": int(s), "adaptation_seed": int(repeat_adaptation_seed), "is_repeat": True, "schedule_phase": "diagonal_repeat", "run_name": f"run_{run_id:02d}_B{s}_S{s}_A{repeat_adaptation_seed}"})
        run_id += 1
    if len(out) != 30: raise RuntimeError(f"Expected 30 runs, got {len(out)}")
    return out

def flatten_trait_metrics(prefix, trait_metrics, trait_cols):
    row = {}
    for trait in trait_cols:
        tm = trait_metrics.get(trait,{})
        row[f"{prefix}_{trait}_n"] = tm.get("n",0)
        row[f"{prefix}_{trait}_qwk"] = tm.get("qwk",float("nan"))
        row[f"{prefix}_{trait}_rmse"] = tm.get("rmse",float("nan"))
    return row

def build_test_qwk_wide_row(stage, metrics, trait_cols, heldout_prompt, seed, fewshot_k, repeat_name, model_label, base_seed, split_seed, adaptation_seed, run_id, is_repeat, schedule_phase):
    row = {"stage":stage,"model_label":model_label,"heldout_prompt":heldout_prompt,"seed":seed,"base_seed":base_seed,"split_seed":split_seed,"adaptation_seed":adaptation_seed,"run_id":run_id,"is_repeat":is_repeat,"schedule_phase":schedule_phase,"repeat_name":repeat_name,"fewshot_k":fewshot_k,"test_mean_qwk":metrics.get("mean_qwk",float("nan"))}
    for t in trait_cols:
        tm = metrics.get("trait_metrics",{}).get(t,{})
        row[f"test_{t}_n"] = tm.get("n",0); row[f"test_{t}_qwk"] = tm.get("qwk",float("nan"))
    return row

def build_test_trait_qwk_rows(stage, metrics, trait_cols, heldout_prompt, seed, fewshot_k, repeat_name, model_label, base_seed, split_seed, adaptation_seed, run_id, is_repeat, schedule_phase):
    rows=[]
    for t in trait_cols:
        tm=metrics.get("trait_metrics",{}).get(t,{})
        rows.append({"stage":stage,"model_label":model_label,"heldout_prompt":heldout_prompt,"seed":seed,"base_seed":base_seed,"split_seed":split_seed,"adaptation_seed":adaptation_seed,"run_id":run_id,"is_repeat":is_repeat,"schedule_phase":schedule_phase,"repeat_name":repeat_name,"fewshot_k":fewshot_k,"trait":t,"n":tm.get("n",0),"qwk":tm.get("qwk",float("nan"))})
    return rows

def mean_trait_qwk(df, group_cols):
    if df.empty: return pd.DataFrame()
    rows=[]
    for key,g in df.groupby(list(group_cols)+["trait"],dropna=False):
        if not isinstance(key,tuple): key=(key,)
        vals=pd.to_numeric(g["qwk"],errors="coerce").dropna()
        row={col:key[i] for i,col in enumerate(list(group_cols)+["trait"])}
        row.update({"mean_qwk":float(vals.mean()) if len(vals) else float("nan"),"std_qwk":float(vals.std(ddof=0)) if len(vals) else float("nan"),"num_repeats":int(len(vals))})
        rows.append(row)
    return pd.DataFrame(rows)

def mean_qwk(df, group_cols):
    if df.empty: return pd.DataFrame()
    rows=[]
    for key,g in df.groupby(list(group_cols),dropna=False):
        if not isinstance(key,tuple): key=(key,)
        vals=pd.to_numeric(g["test_mean_qwk"],errors="coerce").dropna()
        row={col:key[i] for i,col in enumerate(group_cols)}
        row.update({"mean_test_mean_qwk":float(vals.mean()) if len(vals) else float("nan"),"std_test_mean_qwk":float(vals.std(ddof=0)) if len(vals) else float("nan"),"num_repeats":int(len(vals))})
        rows.append(row)
    return pd.DataFrame(rows)
