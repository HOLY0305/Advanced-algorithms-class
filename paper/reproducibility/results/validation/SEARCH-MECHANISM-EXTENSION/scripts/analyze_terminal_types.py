import csv,json,statistics
from pathlib import Path
OUT=Path(r'F:\CLASS\高级算法\results\validation\SEARCH-MECHANISM-EXTENSION')
DATA=OUT/'data'/'m2-full-leaf-evaluation-semantic'
evalrows=[json.loads(x) for x in (DATA/'candidate-evaluations.jsonl').read_text(encoding='utf-8').splitlines() if x]
pools=json.loads((DATA/'pool-summary.json').read_text(encoding='utf-8'))
result=[]; terminal_diffs={'greedy':[],'beam':[]}; finish_oracle=[]
for p in pools:
    pid=p['pool_id']; rs=[r for r in evalrows if r['pool_id']==pid]
    score={}
    nodes={}
    for r in rs:
        nodes[r['node_id']]=r
        if r.get('evaluation') is not None: score[r['node_id']]=float(r['evaluation']['score'])
        elif r.get('recorded_selected_score') is not None: score[r['node_id']]=float(r['recorded_selected_score'])
    finishes=[r for r in rs if r['finish'] and r['node_id'] in score]
    all_finish_nodes=[r for r in rs if r['finish']]
    finish_complete=len(finishes)==len(all_finish_nodes)
    f_oracle=max((score[r['node_id']] for r in finishes),default=None) if finish_complete and finishes else None
    if f_oracle is not None:finish_oracle.append(f_oracle)
    for policy in ('greedy','beam'):
        m=p['policy_candidates'][policy]
        final=[nodes[n] for n in m['final_set_node_ids'] if n in nodes]
        accessible=[r for r in final if r['finish'] and r['node_id'] in score]
        selected=str(m['selected_node_id']); selected_is_finish=bool(nodes.get(selected,{}).get('finish',False))
        best_accessible=max((score[r['node_id']] for r in accessible),default=None)
        actual=float(m['actual_similarity']) if m.get('actual_similarity') is not None else None
        result.append({'pool_id':pid,'scenario_id':p['scenario_id'],'seed':p['seed'],'policy':policy,'target_endpoint_set_complete':p['all_target_scores_complete'],'natural_finish_nodes':len(all_finish_nodes),'natural_finish_scores_available':len(finishes),'natural_finish_set_complete':finish_complete,'pool_best_natural_finish_similarity':f_oracle,'policy_final_set_natural_finish_count':sum(r['finish'] for r in final),'policy_final_set_scored_natural_finish_count':len(accessible),'policy_best_accessible_natural_finish_similarity':best_accessible,'selected_node_id':selected,'selected_is_natural_finish':selected_is_finish,'selected_official_similarity':actual,'best_pool_finish_minus_selected_similarity':None if f_oracle is None or actual is None else f_oracle-actual,'best_accessible_finish_minus_selected_similarity':None if best_accessible is None or actual is None else best_accessible-actual})
        if f_oracle is not None and actual is not None:terminal_diffs[policy].append(f_oracle-actual)
path=DATA/'natural-finish-outcomes.csv'
with path.open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(result[0])); w.writeheader(); w.writerows(result)
summary={'unique_candidate_targets':len(evalrows),'natural_finish_candidate_nodes':sum(bool(r['finish']) for r in evalrows),'depth_cutoff_nodes':sum(r['candidate_kind']=='depth_cutoff_state' for r in evalrows),'candidate_nodes_with_any_official_score':sum(r.get('evaluation') is not None or r.get('recorded_selected_score') is not None for r in evalrows),'endpoint_complete_trees':sum(bool(p['all_target_scores_complete']) for p in pools),'endpoint_complete_trees_without_natural_finish':sum(bool(p['all_target_scores_complete']) and not any(r['pool_id']==p['pool_id'] and r['finish'] for r in evalrows) for p in pools),'natural_finish_oracle_complete_trees':len(finish_oracle),'natural_finish_oracle_mean_similarity':statistics.mean(finish_oracle) if finish_oracle else None,'selected_natural_finish_count':{pol:sum(x['policy']==pol and x['selected_is_natural_finish'] for x in result) for pol in ('greedy','beam')},'pool_finish_best_minus_selected_mean_on_finish_complete_trees':{pol:statistics.mean(vals) if vals else None for pol,vals in terminal_diffs.items()}}
(DATA/'natural-finish-summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(summary,ensure_ascii=False,indent=2))