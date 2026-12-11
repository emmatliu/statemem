# Can Agent Memory Systems Track Evolving State?

[📄 Paper (arXiv)](https://arxiv.org/abs/2608.19652) · [🤗 Dataset](https://huggingface.co/datasets/emmatliu/StateMemBench)

Xinyi Fan\*, Miri Liu\*, Ruozhen Yang, Siru Ouyang, Jiawei Han (University of Illinois Urbana-Champaign)

\* equal contribution

As LLM-based agents are deployed for longer and higher-stakes tasks, their memory systems continue to have crucial gaps. While existing memory benchmarks focus largely on recall-shaped tasks, we argue an effective memory system must track the evolving state of the world; as facts, constraints, and decisions are revised over a long interaction, answers must reflect the current state and not a superseded one. We define this capability as state tracking and instantiate it in StateMemBench, a benchmark of 234 multi-session scenarios spanning two conversation-length regimes. Its closed-pool grading scores whether an answer reflects the current state, the superseded state, or fails otherwise, separating state-tracking failures from other errors by construction. Our analysis shows that this task is challenging for existing memory systems, retrieval-augmented baselines, and long-context baselines. We then present StateMem, a state-first memory method that explicitly tracks supersession and relational dependencies, and show it improves current-state accuracy over the strongest same-backbone memory or retrieval baseline by 1.8× (0.205 → 0.363) on DeepSeek-V4-Flash and over the strongest memory system by 1.6× (0.149 → 0.233) on Qwen-3.5-9B, while remaining competitive with the long-context baselines. Finally, we show the same state approach can be applied as a lightweight single-call wrapper over existing memory systems, lifting current-state accuracy by +32 to +67 points on StateMemBench across six memory and retrieval backends. A length- and cost-matched control attributes +15 to +32 of those points to state structure rather than added context.

## Quickstart

```bash
git clone https://github.com/emmatliu/statemem && cd statemem
pip install -r requirements.txt
export DEEPSEEK_API_KEY=...
```

```python
import os
from statemem import StateMem, StateMemWrapper, BM25Backend
from statemem.llm import ChatLLM

llm = ChatLLM("deepseek-v4-flash", base_url="https://api.deepseek.com",
              api_key=os.environ["DEEPSEEK_API_KEY"])

conversation = [
    ("user", "My take-home pay is $6,000 a month, and I always put 30% of it into savings."),
    ("assistant", "Got it: $1,800 a month goes to savings."),
    ("user", "Good news, I got a raise. Take-home is $7,500 a month now."),
    ("assistant", "Congratulations! I've noted the new take-home pay."),
]
question = "How much am I putting into savings each month?"

# StateMem: one encoder call per turn builds a state store; one call answers from it.
mem = StateMem(llm)
for speaker, text in conversation:
    mem.ingest(text, speaker=speaker)
print(mem.respond(question))      # $2,250
print(mem.store.render())         # the tracked state the answer was computed from

# StateMemWrapper: a single answer-time call over any memory or retrieval backend.
wrapper = StateMemWrapper(llm, backend=BM25Backend())
for speaker, text in conversation:
    wrapper.ingest(text, speaker=speaker)
print(wrapper.respond(question))
```

`llm` can be any `prompt -> str` callable. A backend for the wrapper is any object with `ingest(text)` and `search(query, k) -> list[str]`.

## StateMemBench

The benchmark is on Hugging Face at [emmatliu/StateMemBench](https://huggingface.co/datasets/emmatliu/StateMemBench): 234 scenarios and 322 graded probes in two length conditions (Set A, short; Set B, long). The evaluation scripts download it on first use; see the dataset card for the data format. The symbolic generator that computes every gold and drift answer is in [`generator/`](generator/).

```bash
# StateMem, its ablations, long-context, no-memory, BM25 and dense retrieval
python eval/run_benchmark.py --set A --system statemem --provider deepseek --out runs/statemem_A
python eval/run_benchmark.py --set B --system long_context --provider deepseek --out runs/lc_B

# backend alone vs. + matched control vs. + StateMemWrapper
python eval/run_wrapper.py --backend bm25 --provider deepseek --out runs/wrapper_bm25

# check that every released gold/drift answer regenerates from its seed
python generator/verify.py

# generate a new scenario specification (short, or three fused threads)
python generator/synthesize.py --family F1 --domain shopping --seed 1 --out scenario.json
python generator/fuse.py --families F1,F4,F7 --domain shopping --seed 7 --out fused.json
```

Answers are graded closed-pool by a judge model (`deepseek-v4-pro` by default) as `gold` (current state), `drift` (superseded state) or `other`. Use `--provider vllm` for a locally served model such as Qwen-3.5-9B, or `--provider openai --base-url ...` for any OpenAI-compatible endpoint. Runs are resumable: finished probes are skipped.

## Repository layout

```
statemem/     StateMem (state store, turn and policy encoders, rechecker), StateMemWrapper, prompts
generator/    symbolic scenario generator for StateMemBench
eval/         benchmark and wrapper evaluation scripts
```

## License

The code is released under the MIT License. The StateMemBench dataset is released under CC BY 4.0.

## Citation

```bibtex
@inproceedings{fan2027statemem,
  title     = {Can Agent Memory Systems Track Evolving State?},
  author    = {Fan, Xinyi and Liu, Miri and Yang, Ruozhen and Ouyang, Siru and Han, Jiawei},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027},
  eprint    = {2608.19652},
  archivePrefix = {arXiv}
}
```
