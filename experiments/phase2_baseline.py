"""Untrained model's success on the arithmetic test set (greedy and sampled)."""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
import yaml

from zti.engine.generate import load_engine
from zti.env.tasks import evaluate, parse_answer, split_problems


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/phase2_baseline.yaml")
    cfg_path = parser.parse_args().config
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    torch.set_num_threads(cfg["torch_threads"])
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)

    engine = load_engine(cfg["model"], cfg["precision"], cfg["attn_impl"], cfg["device"])
    train, test = split_problems(cfg["n_test"], cfg["split_seed"])
    summary = {"config": cfg_path, "n_train": len(train), "n_test": len(test), "weight_hash": engine.claimed_hash}
    for name, temp in [("greedy", 0.0), ("sampled", cfg["sample_temperature"])]:
        rate, records = evaluate(engine, test, temp, cfg["max_new_tokens"], seed=cfg["seed"])
        texts = [engine.tokenizer.decode(r.output_ids, skip_special_tokens=True) for r in records]
        kinds = Counter(
            "correct" if parse_answer(t) == p.answer else ("wrong_number" if parse_answer(t) is not None else "bad_format")
            for p, t in zip(test, texts)
        )
        summary[name] = {"temperature": temp, "success_rate": rate, "outcomes": dict(kinds)}
        with (out / f"baseline_{name}.jsonl").open("w", encoding="utf-8") as f:
            for p, r, t in zip(test, records, texts):
                f.write(json.dumps({"a": p.a, "b": p.b, "text": t, **r.to_dict()}) + "\n")
    (out / "baseline_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
