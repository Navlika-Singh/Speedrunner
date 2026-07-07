import json
toks = [json.loads(l)['completion_tokens'] for l in open('/home/azureuser/speedrun-package/speedrun-grader/results/qwe3_4b_pot_run.jsonl') if json.loads(l).get('verdict') is True]
print(sorted(toks))