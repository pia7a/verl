def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    text = solution_str or ""
    score = min(len(text.strip()) / 256.0, 1.0)
    return {"score": float(score), "length_reward": float(score)}
