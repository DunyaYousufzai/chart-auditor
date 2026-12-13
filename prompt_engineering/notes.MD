# steps
1. with (baseline and labels_exact) prompts
```bash 
python prompt_engineering/run_prompts.py --model ./chart-auditor-model --label ours \
       --backend hf --prompts baseline labels_exact --split test --batch 5
```
To get the score
```bash 
python prompt_engineering/score_prompts.py --split test
```

For ticks_fraction prompts
```bash
python prompt_engineering/run_prompts.py --model ./chart-auditor-model --label ours --backend hf --prompts ticks_fraction --split test --batch 5
```

```bash 
python prompt_engineering/score_prompts.py --split test
```