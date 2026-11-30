"""Chấm một tập nhỏ tác vụ MTEB (mteb==2.27.14) bằng encoder của ta."""
import json
from pathlib import Path

import numpy as np

MTEB_TASKS = ["STSBenchmark", "Banking77Classification", "TwentyNewsgroupsClustering", "SciFact",
              "AskUbuntuDupQuestions", "SprintDuplicateQuestions"]


def make_wrapper(encoder, name, revision=None):
    from mteb.models.abs_encoder import AbsEncoder
    from mteb.models.model_meta import ModelMeta

    class _Wrapper(AbsEncoder):
        def __init__(self):
            meta = ModelMeta.create_empty()
            self.mteb_model_meta = meta.model_copy(update={"name": f"wcse/{name}", "revision": revision or "na"})

        def encode(self, inputs, *, task_metadata=None, hf_split=None, hf_subset=None, prompt_type=None, **kw):
            texts = [t for batch in inputs for t in batch["text"]]
            return encoder.encode(texts)

    return _Wrapper()


def run(encoder, name, out_dir, tasks=MTEB_TASKS, revision=None, task_objects=None):
    import mteb
    out_dir = Path(out_dir)
    raw = out_dir / "mteb_raw"
    raw.mkdir(parents=True, exist_ok=True)
    model = make_wrapper(encoder, name, revision)
    objs = task_objects if task_objects is not None else mteb.get_tasks(tasks=list(tasks), languages=["eng"])
    res = mteb.evaluate(model, objs, cache=None, show_progress_bar=False, raise_error=True)
    scores = {}
    for tr in res.task_results:
        scores[tr.task_name] = round(float(tr.get_score(splits=["test"])) * 100, 2)
        (raw / f"{tr.task_name}.json").write_text(json.dumps(tr.to_dict(), ensure_ascii=False, indent=1, default=str))
    if scores:
        scores["avg"] = round(float(np.mean(list(scores.values()))), 2)
    return scores
