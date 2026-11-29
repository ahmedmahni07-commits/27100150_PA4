# ATML PA4 — code repository

Code for the three PA4 tasks (compression, attention/KV memory, speculative decoding + distillation).
Clone this repo **next to** the course data repo (or set `PA4_DATA=/path/to/atml-pa4-datasets/data`).
Results go to `results/` (or `PA4_RESULTS`; point it at Google Drive on Colab so runs survive disconnects).

## Setup (Colab T4)
```bash
git clone https://github.com/AbDu11aHHH/atml-pa4-datasets
git clone <this repo> atml-pa4 && cd atml-pa4
pip install -r requirements.txt -r ../atml-pa4-datasets/requirements-public.txt
python ../atml-pa4-datasets/scripts/setup_data.py --public        # slow (C4 streaming)
python ../atml-pa4-datasets/scripts/setup_data.py --prefix-banks  # needs GPU
```

## Run order (approx. T4 time)
| Task | Commands | ~Time |
|---|---|---|
| 1 | `python scripts/task1.py baseline` → `stats` → `prune` → `quant` → `analyze` | ~2 h |
| 2A | `python scripts/task2a_attention.py` | ~10 min |
| 2B | `python scripts/task2b_mqar.py streams` → `train` → `sweep` → `analyze` | ~1–1.5 h |
| 2C | `python scripts/task2c_kv.py validate` → `run` → `bench` → `analyze` | ~1 h |
| 3 | `python scripts/task3.py toy` → `validate` → `train` → `merge` → `banks` → `prefix` → `bench` → `costmodel` → `accuracy` → `analyze` | ~4–5 h (bench is the long one; `--n-prompts`/`--reps` reduce it, so record any reduction as a deviation) |

All stages resume and skip work that's already done.

## Implementation notes / simplifications (state these in your report)
- T1: Wanda norms and AWQ stats come from one FP16 calibration pass (non-sequential). AWQ uses a per-linear-group output objective with an α-grid of 11 values and no clipping search. o_proj gets an explicit serialized FP16 input scale (GQA blocks folding into v_proj), and its bytes are counted. P3 uses OWL or isolated-error sensitivity with a min–max allocation rule chosen on the dev set. Q3 uses greedy error/byte allocation over (block × {qkv,o,gateup,down}) units. Quantizer: asymmetric, g=128, FP16 scale + uint8 zero-point.
- T2B: sparse attention uses dense boolean masks. Linear attention materialises cumsum prefix states. The B3 default is local W=64 plus global access to the first 32 positions. **You must write your own prediction and justification.**
- T2C: retention is one global ranking shared by all layers/heads. Question scores are a softmax over context keys only. Quantized KV is dequantized into the FP16 cache (no memory saving on GPU); packed bytes are verified by real bit-packing.
- T3: optimizer updates happen at whole-response granularity (≥256 tokens). The time decomposition includes sync overhead.

## Smoke test (CPU, tiny random models)
`python tests/smoke/harness.py make-data` then `python tests/smoke/harness.py run scripts/<script> <stage>`.

## Attribution
No external code was copied. The methods are re-implemented from the cited papers (Wanda, AWQ, OWL, FlashAttention, Longformer, Katharopoulos et al., Zoology, SnapKV, KIVI, Leviathan et al., DistillSpec, GKD). HellaSwag preprocessing follows the lm-evaluation-harness convention. LLM coding assistance (Claude) was used for the code.
