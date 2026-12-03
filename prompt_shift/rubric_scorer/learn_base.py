import os


def parse_int(value: str) -> list[int]:
    if value is None or str(value).strip() == "":
        return []
    
    # seed_list = []
    # for x in str(value).split(","):
    #     if x.strip():
    #         seed_list.append(int(x.strip()))
    # return seed_list

    #do the same thing as above but in one line
    return [int(x.strip()) for x in str(value).split(",") if x.strip()]

def resolve_seed_output_dir(output_dir: str, heldout_prompt: str, seed: int, seed_subdir_template: str) -> str:
    if "{seed}" in output_dir or "{heldout_prompt}" in output_dir:
        return output_dir.format(heldout_prompt=heldout_prompt, seed=seed)
    seed_subdir = seed_subdir_template.format(seed=seed)
    return os.path.join(output_dir, seed_subdir)

def resolve_seed_output_dir(output_dir: str, heldout_prompt: str, seed: int, seed_subdir_template: str) -> str:
    if "{seed}" in output_dir or "{heldout_prompt}" in output_dir:
        return output_dir.format(heldout_prompt=heldout_prompt, seed=seed)
    return os.path.join(output_dir, seed_subdir_template.format(heldout_prompt=heldout_prompt, seed=seed))