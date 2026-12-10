"""Verify fresh stimuli and rendered token-group alignment without GPU downloads."""
from types import SimpleNamespace
import re

import torch

from head_jlens_tracing.datasets.boxes import generate
from head_jlens_tracing.experiments.pipeline import rows
from head_jlens_tracing.experiments.value_positions import encode, stimulus, trials


class WordTokenizer:
    def apply_chat_template(self, messages, **options):
        assert options["enable_thinking"] is False
        return "<user> "+messages[0]["content"]+" <assistant> ready"

    def __call__(self, text, **options):
        spans = [m.span() for m in re.finditer(r"\S+", text)]
        ids = list(range(len(spans)))
        if options.get("return_offsets_mapping"):
            return SimpleNamespace(input_ids=ids, offset_mapping=spans)
        return SimpleNamespace(input_ids=torch.tensor([ids]))


def test_fresh_pairs_and_causal_group_alignment(tmp_path):
    generate(dict(seed=14327,families_per_split=dict(train=1,validation=10,test=20)),tmp_path/"data")
    cases=list(trials(rows(tmp_path/"data/test.jsonl")))
    assert len(cases)==240
    session=SimpleNamespace(tok=WordTokenizer(),style="qwen3",model=SimpleNamespace(device="cpu"))
    for meta,a,b,alternate in cases:
        person=meta["person"]
        segments=stimulus(a,person)
        assert [r for _,r in segments]==[r for _,r in stimulus(b,person)]
        assert (a["person_to_box"][person]!=b["person_to_box"][person])==(meta["condition"]!="contents")
        assert alternate!=a["person_to_box"][person]
        ids,groups=encode(session,segments)
        assert sorted(i for g in groups.values() for i in g)==list(range(ids.shape[1]))
        assert max(groups["ownership"]+groups["contents"])<min(groups["subject"])
        assert groups["answer_boundary"]==[ids.shape[1]-1]
