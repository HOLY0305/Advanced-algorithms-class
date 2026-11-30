import csv, json, math, statistics
from collections import defaultdict, Counter
from pathlib import Path
OUT=Path(r'F:\CLASS\高级算法\results\validation\SEARCH-MECHANISM-EXTENSION')
DATA=OUT/'data'/'m2-full-leaf-evaluation-semantic'

def rank_avg(xs):
    order=sorted(range(len(xs)), key=lambda i: xs[i])
    ranks=[0.0]*len(xs); i=0
    while i<len(order):
        j=i+1
        while j<len(order) and xs[order[j]]==xs[order[i]]: j+=1
        rank=(i+1+j)/2
        for k in range(i,j): ranks[order[k]]=rank
        i=j
    return ranks

def spearman(x,y):
    if len(x)<2:return None
    rx,ry=rank_avg(x),rank_avg(y)
    mx,my=statistics.mean(rx),statistics.mean(ry)
    num=sum((a-mx)*(b-my) for a,b in zip(rx,ry))
    den=math.sqrt(sum((a-mx)**2 for a in rx)*sum((b-my)**2 for b in ry))
    return None if den==0 else num/den
rows=[json.loads(line) for line in (DATA/'candidate-evaluations.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
by_source=defaultdict(list); by_kind=Counter(); h_high=[]; finish_by_pool=defaultdict(list); endpoint_by_pool=defaultdict(list)
for r in rows:
    by_kind[r['candidate_kind']]+=1
    score=None; source=r.get('evaluation_source')
    if r.get('evaluation') is not None: score=float(r['evaluation']['score'])
    elif r.get('recorded_selected_score') is not None: score=float(r['recorded_selected_score'])
    if score is not None:
        item={'pool_id':r['pool_id'],'node_id':r['node_id'],'scenario_id':r['scenario_id'],'seed':r['seed'],'h':r.get('h'),'score':score,'kind':r['candidate_kind'],'source':source}
        by_source[source].append(item)
        endpoint_by_pool[r['pool_id']].append(item)
        if r['finish']: finish_by_pool[r['pool_id']].append(item)
        if isinstance(item['h'],(int,float)) and item['h']>=0.8: h_high.append(item)
res={
 'target_node_count':len(rows), 'target_kind_counts':dict(by_kind),
 'official_score_available_count':sum(len(x) for x in by_source.values()),
 'high_h_scored_unique_nodes':len(h_high), 'high_h_by_source':{},
 'high_h_all_descriptive':{}, 'finish_candidate_score_counts':{}, 'finish_only_pool_oracle_complete':0,
 'finish_only_pool_oracle_mean_complete':None, 'endpoint_score_pool_complete':0,
}
for source,allitems in by_source.items():
    items=[x for x in allitems if isinstance(x['h'],(int,float)) and x['h']>=0.8]
    if not items: continue
    scores=[x['score'] for x in items]; hs=[float(x['h']) for x in items]
    res['high_h_by_source'][source]={'n':len(items),'score_eq_1_n':sum(s==1.0 for s in scores),'score_eq_1_fraction':sum(s==1.0 for s in scores)/len(scores),'score_lt_0_5_n':sum(s<0.5 for s in scores),'score_lt_0_5_fraction':sum(s<0.5 for s in scores)/len(scores),'mean_similarity':statistics.mean(scores),'spearman_h_similarity_average_ranks':spearman(hs,scores)}
if h_high:
    scores=[x['score'] for x in h_high]; hs=[float(x['h']) for x in h_high]
    res['high_h_all_descriptive']={'n':len(h_high),'score_eq_1_n':sum(s==1.0 for s in scores),'score_eq_1_fraction':sum(s==1.0 for s in scores)/len(scores),'score_lt_0_5_n':sum(s<0.5 for s in scores),'score_lt_0_5_fraction':sum(s<0.5 for s in scores)/len(scores),'mean_similarity':statistics.mean(scores),'spearman_h_similarity_average_ranks':spearman(hs,scores),'non_independent':True}
all_pool=json.loads((DATA/'pool-summary.json').read_text(encoding='utf-8'))
finish_oracles=[]
for p in all_pool:
    if p['all_target_scores_complete']:
        vals=[x['score'] for x in finish_by_pool[p['pool_id']]]
        if vals: finish_oracles.append(max(vals))
    if p['all_target_scores_complete']:res['endpoint_score_pool_complete']+=1
res['finish_only_pool_oracle_complete']=len(finish_oracles)
res['finish_only_pool_oracle_mean_complete']=statistics.mean(finish_oracles) if finish_oracles else None
res['finish_candidate_score_counts']={'finish_scored_nodes':sum(map(len,finish_by_pool.values())),'finish_trees_with_at_least_one_scored':len(finish_by_pool),'finish_only_oracle_trees':len(finish_oracles)}
# Selected-policy tie counts and path-divergence subset.
with (DATA/'policy-regret.csv').open(encoding='utf-8-sig',newline='') as f: policy=list(csv.DictReader(f))
selected_ties=[r for r in policy if int(r['highest_h_tie_size'])>1]
trace_path=OUT/'data'/'m1-seven-tree-trace.csv'
with trace_path.open(encoding='utf-8-sig',newline='') as f: trace=list(csv.DictReader(f))
divergence_pools={r['pool_id'] for r in trace}
tie_div=[r for r in selected_ties if r['pool_id'] in divergence_pools]
res['final_policy_evaluations']={'n':len(policy),'highest_h_ties':len(selected_ties),'tie_policy_counts':dict(Counter(r['policy'] for r in selected_ties)),'highest_h_ties_in_seven_path_divergence_trees':len(tie_div),'divergence_tie_policy_counts':dict(Counter(r['policy'] for r in tie_div))}
(DATA/'value-and-terminal-scope-summary.json').write_text(json.dumps(res,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(res,ensure_ascii=False,indent=2))