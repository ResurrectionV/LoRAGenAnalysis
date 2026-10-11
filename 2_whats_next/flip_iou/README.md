# Flip IoU and prediction agreement

Do two adapters change the base model on the same test items? Analyses on the seen-task benchmark; CPU only, from the raw
outputs written by `1_what_works/task_level/eval/eval_adapters.py --textdir` (`run_eval.sh` writes
`TEXT_DIR/<task>/{base, member__*, dnd__*, t2l__*, loragen__*}.jsonl`).

| file | purpose |
|---|---|
| `flip_common.py` | Flip IoU, error IoU, agreement matrices; bootstrap, quantiles, rank correlation |
| `flip_iou_pools.py` | Flip IoU of generated adapters with the pool members (mean, max), between samples of one generator, between generators |
| `weight_gram.py` | pairwise dW inner products of adapters without materialising dW |
| `pool_pairs.py` | dW cosine vs answer agreement / Flip IoU / error IoU over all adapter pairs; equal-accuracy pairs; Flip IoU vs test-set size |
| `flip_base_dependence.py` | the same adapter pairs scored against different reference models (zero-shot base, always wrong, always right, few-shot base) |

Definitions
- Flip set of an adapter: test items whose correctness differs from the base model (fixed or broken). Flip IoU = |A and B| / |A or B| of two flip sets.
- Error IoU: IoU of the wrong-item sets (Zeng et al., 2025). Answer agreement: share of items with the same extracted answer.
- Tasks: ART, PIQA, ECQA, e-SNLI, full test sets, lenient answer extraction of `tasks.py`; 25 pool members and 5 adapters per generator and task.

Order: `flip_iou_pools.py`; `weight_gram.py LIST.json GRAM.npz` then `pool_pairs.py GRAM.npz LIST.json`; `flip_base_dependence.py`.
Flip IoU and prediction agreement between matched, mismatched and uninformative conditions on SNI are computed in
`../condition_matching/analyze_matching.py`.
