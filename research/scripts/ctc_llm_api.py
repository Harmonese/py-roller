"""Fixed CTC -> chat-completions matching experiment; no production changes.

Uses only the standard library, so system Python can supply HTTPS independently
of the model virtualenv. Credentials are read at request time and never saved.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / 'py-roller-artifacts/ctc-llm-pilot'
DATA = ROOT / 'py-roller-artifacts/mul-validation/M01'

PROMPT = '''你正在把歌曲的 CTC 声学识别线索对应到用户提供的歌词。这是一次完整歌曲的 ordered 对齐任务，lyrics 按实际演唱顺序排列，每次重复都有独立 line_id。

evidence 是整曲带时间和编号的识别单位。每项含 id、s（起点秒）、e（终点秒）、u（主要字符或完整音素），a 为该单位代表帧上的其他标签及概率。a 是逐帧备选，不是已经解码的整句候选。CTC blank 是对齐标签，不表示静音。segments 提供重叠窗口的主要转录便于阅读，同一证据在重叠窗口中只代表一次声音。pronunciations 给出用户歌词的发音表示。

请结合发音相似性、字词残片、句中关键词、前后文与歌曲推进顺序，为各歌词实例找到最有依据的声学对应。识别可能出现近音替换、缺字、连写、断词和拖音重复。句中或句尾的清晰残片也可帮助辨认整句；区分“整句身份可以辨认”和“只有部分声音被观察到”。重复歌词通过时间位置及相邻行区分实例。器乐、前后奏和无法解释的声音可以保留为空档。

为全部歌词行按原输入顺序输出一个 JSON 对象，格式为 {"alignments":[...]}。每项字段为：
- line_id：对应输入编号。
- evidence_start_id、evidence_end_id：支持该歌词实例的最早和最晚观察单位编号。它们表示实际观察到的支持范围，起点缺失时可从句中证据开始。
- status：matched（有明确对应）、ambiguous（有合理候选但存在实例或内容歧义）、unlocated（暂时没有可用对应）。
- reason：简短说明主要的字词、近音或上下文依据。

matched 使用两个有效证据编号；ambiguous 有候选时同样提供编号；unlocated 的两个编号为 null。各行通过明确的证据编号建立对应，具体时间由程序映射。请直接输出这一 JSON 结果。'''


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def prepare(out, model):
    out.mkdir(parents=True, exist_ok=False)
    lyrics = read(PILOT/'lyrics.json')
    plain = (DATA/'ordered.txt').read_text().splitlines()
    assert [r['text'] for r in lyrics] == plain
    phones = read(PILOT/'pronunciations.json')['units']
    for kind in ('phoneme', 'char'):
        tokens = read(PILOT/f'{kind}-tokens.json')
        evidence = []
        for t in tokens:
            evidence.append(dict(id=t['id'], s=t['start'], e=t['end'], u=t['token'],
                a=[[a['token'], a['p']] for a in t['alternatives']]))
        windows = read(PILOT/f'{kind}-windows.json')
        payload = dict(mode='ordered', representation=kind, lyrics=lyrics,
            pronunciations=phones, evidence=evidence,
            segments=[dict(id=w['id'],s=w['start'],e=min(w['end'],520.145625),
                sequence=w['sequence']) for w in windows])
        # Only CTC/untimed text enters model input. Reference/Whisper are read in evaluate().
        request = dict(model=model, messages=[dict(role='system',content=PROMPT),
            dict(role='user',content=json.dumps(payload,ensure_ascii=False,separators=(',',':')))],
            response_format=dict(type='json_object'),max_completion_tokens=12000)
        save(out/kind/'input.json', payload);save(out/kind/'request.json',request)
    (out/'prompt.txt').write_text(PROMPT,encoding='utf-8')
    save(out/'experiment.json',dict(song='The Veldt',model=model,mode='ordered',audio_mode='mix',
        evidence_source=str(PILOT),input_policy='greedy-ctc-plus-peak-frame-top4-v1',
        reference_in_model_input=False,whisper_in_model_input=False,
        arms=['phoneme','char'],timing='observed-evidence-span-only; no forced refinement',
        request_sha256={k:digest(read(out/k/'request.json')) for k in ('phoneme','char')}))


def extract(response):
    content=response['choices'][0]['message'].get('content')
    if isinstance(content,list):content=''.join(x.get('text','') for x in content if x.get('type')=='text')
    if not isinstance(content,str) or not content.strip():raise ValueError('Response has no final text content')
    content=content.strip()
    if content.startswith('```'):
        content=re.sub(r'^```(?:json)?\s*','',content);content=re.sub(r'\s*```$','',content)
    return json.loads(content)


def validate(prediction, payload):
    rows=prediction['alignments'];lyrics=payload['lyrics'];tokens=payload['evidence']
    if [r['line_id'] for r in rows] != [r['line_id'] for r in lyrics]:
        raise ValueError('Output line identities/order differ from the complete input')
    lookup={t['id']:i for i,t in enumerate(tokens)};result=[];last=-1
    for row,line in zip(rows,lyrics):
        if row['status'] not in ('matched','ambiguous','unlocated'):raise ValueError('Unknown status')
        a,b=row['evidence_start_id'],row['evidence_end_id']
        item=dict(row,text=line['text'],start=None,end=None,structural_issues=[])
        if a is None and b is None:
            if row['status']=='matched':raise ValueError('Matched line lacks evidence')
        elif a not in lookup or b not in lookup or lookup[a]>lookup[b]:
            raise ValueError('Output refers to unknown or reversed evidence')
        else:
            i,j=lookup[a],lookup[b]
            item.update(start=tokens[i]['s'],end=tokens[j]['e'])
            if row['status']=='unlocated':raise ValueError('Unlocated line has an evidence span')
            if i<last:item['structural_issues'].append('onset_order_regression')
            last=i
        result.append(item)
    return result


def call(out, kind, base_url, key_file):
    folder=out/kind
    if (folder/'response.json').exists():raise ValueError('Response already exists; use a new experiment directory')
    key=key_file.read_text(encoding='utf-8-sig').strip()
    if not key or '\n' in key:raise ValueError('Key file must contain a single API key')
    base=base_url.rstrip('/');url=base if base.endswith('/chat/completions') else base+'/chat/completions'
    request=read(folder/'request.json');assert digest(request)==read(out/'experiment.json')['request_sha256'][kind]
    req=urllib.request.Request(url,data=json.dumps(request,ensure_ascii=False).encode(),
        headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'},method='POST')
    start=time.perf_counter()
    try:
        with urllib.request.urlopen(req,timeout=600) as response:
            raw=response.read();status=response.status
    except urllib.error.HTTPError as exc:
        body=exc.read().decode('utf-8',errors='replace').replace(key,'[REDACTED]')
        save(folder/'error.json',dict(http_status=exc.code,body=body,seconds=time.perf_counter()-start))
        raise RuntimeError(f'API HTTP {exc.code}; see error.json') from None
    elapsed=time.perf_counter()-start
    response=json.loads(raw.decode('utf-8').replace(key,'[REDACTED]'))
    save(folder/'response.json',response)
    save(folder/'call.json',dict(base_url=base,http_status=status,seconds=elapsed,
        requested_model=request['model'],returned_model=response.get('model'),response_id=response.get('id'),
        usage=response.get('usage'),finish_reason=response.get('choices',[{}])[0].get('finish_reason')))
    prediction=extract(response)
    # Preserve the raw model decision before reading any evaluation references.
    save(folder/'prediction.json',prediction)
    rows=validate(prediction,read(folder/'input.json'))
    save(folder/'mapped.json',dict(rows=rows,prediction_sha256=digest(prediction)))
    print(kind,'API completed',round(elapsed,2),'seconds',flush=True)


def stats(rows, refs):
    details=[]
    for i,ref in enumerate(refs):
        row=rows.get(i);start=row.get('start') if row else None
        details.append(dict(index=i,reference=ref,output=row,
            error=start-ref['start'] if start is not None else None,
            reference_in_span=bool(start is not None and start<=ref['start']<=row['end'])))
    located=[p for p in details if p['error'] is not None]
    return dict(total=len(refs),unlocated=len(refs)-len(located),located=len(located),
        over_half_second=sum(abs(p['error'])>.5 for p in located),
        over_two_seconds=sum(abs(p['error'])>2 for p in located),
        within_half_second=sum(abs(p['error'])<=.5 for p in located),
        span_contains_reference=sum(p['reference_in_span'] for p in located),details=details)


def evaluate(out):
    # Model requests/predictions are sealed before the reference is loaded here.
    refs=read(DATA/'reference.json');results={}
    for kind in ('phoneme','char'):
        folder=out/kind
        if not (folder/'mapped.json').exists():continue
        pred=read(folder/'prediction.json');mapped=read(folder/'mapped.json')
        assert digest(pred)==mapped['prediction_sha256']
        rows={i:r for i,r in enumerate(mapped['rows'])}
        ev=stats(rows,refs);ev['matched_only']=stats({i:r for i,r in rows.items() if r['status']=='matched'},refs)
        ev['ambiguous']=sum(r['status']=='ambiguous' for r in rows.values())
        ev['structural_issues']=[r for r in rows.values() if r['structural_issues']]
        ev['call']=read(folder/'call.json');results[kind]=ev;save(folder/'evaluation.json',ev)
        for filename,selected in [('observed-candidates.lrc',list(rows.values())),
                                  ('matched-only.lrc',[r for r in rows.values() if r['status']=='matched'])]:
            lines=[]
            for r in selected:
                if r['start'] is None:continue
                millis=round(r['start']*1000);minutes,remain=divmod(millis,60000)
                lines.append(f"[{minutes:02}:{remain/1000:06.3f}] {r['text']}")
            (folder/filename).write_text('\n'.join(lines)+'\n',encoding='utf-8')
    baseline=read(DATA/'mul/result.json')
    for name,key in [('whisper_coarse','coarse_occurrences'),('whisper_ctc_final','occurrences')]:
        results[name]=stats({r['input_line_index']:r for r in baseline[key]},refs)
    save(out/'evaluation.json',results)
    md=['# CTC + 实际 LLM API：The Veldt','',
        '固定原声、ordered；模型输入仅为 CTC 线索、无时间戳歌词与发音表。参考时间仅用于评估。',
        'CTC 输入表示沿用既有 greedy + 峰值帧 top-4，并非序列级 N-best；字符/音素为独立请求。',
        'LLM 起点是其选中证据的最早观察 token，不承诺整句真实起点；本轮没有 CTC 边界细化。',
        'Whisper 对照来自已保存的 mul 原声同一歌曲结果；它的识别器与 LLM 两路 CTC 不同，本轮是流程对照。','',
        '|路线|未定位|有证据范围|>0.5秒|其中>2秒|≤0.5秒|范围包含参考起点|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,r in results.items():
        md.append('|'+ '|'.join(str(v) for v in [name,r['unlocated'],r['located'],r['over_half_second'],r['over_two_seconds'],r['within_half_second'],r['span_contains_reference']])+'|')
    for kind in ('phoneme','char'):
        if kind not in results:continue
        r=results[kind];c=r['call'];md+=['',f'## {kind}','',
            f"请求模型 {c['requested_model']}；响应模型 {c['returned_model']}；API 等待 {c['seconds']:.2f} 秒；结束原因 {c['finish_reason']}。",'',
            '用量：`'+json.dumps(c['usage'],ensure_ascii=False)+'`。',
            f"明确 matched {r['matched_only']['located']} 行；ambiguous {r['ambiguous']} 行；顺序问题 {len(r['structural_issues'])} 行。",'',
            '|行|歌词|状态|证据起点|参考起点|偏差|','|---|---|---|---:|---:|---:|']
        for p in r['details']:
            row=p['output'];err=p['error']
            md.append(f"|L{p['index']+1:02}|{p['reference']['text']}|{row['status']}|{row['start']}|{p['reference']['start']:.2f}|{err:+.2f}|" if err is not None else
                f"|L{p['index']+1:02}|{p['reference']['text']}|{row['status']}|—|{p['reference']['start']:.2f}|—|")
    md+=['','## 解释范围','',
        '有对应证据不等于正确恢复；ambiguous 的数值候选单列，并非全部算作确认。跨度命中不是 0.5 秒精度，宽范围也容易覆盖参考起点。',
        'API 耗时实测，但本轮复用缓存，未重跑声学模型。估算冷流程时应另加 CTC、准备和定时开销；不能把缓存回放称为端到端加速。',
        '请求、响应、输入、原始预测、映射和评估分别保存。返回的模型标识是服务方报告的值，不构成独立的底层权重证明。']
    (out/'REPORT.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    print(json.dumps({k:{x:v for x,v in r.items() if x not in ('details','matched_only','structural_issues','call')} for k,r in results.items()},ensure_ascii=False))


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','call','evaluate'])
    p.add_argument('--out',type=Path,required=True);p.add_argument('--model',default='gpt-6.1-sol')
    p.add_argument('--kind',choices=['phoneme','char']);p.add_argument('--base-url');p.add_argument('--key-file',type=Path)
    args=p.parse_args()
    if args.action=='prepare':prepare(args.out,args.model)
    elif args.action=='call':
        if not all((args.kind,args.base_url,args.key_file)):p.error('call requires kind/base-url/key-file')
        call(args.out,args.kind,args.base_url,args.key_file)
    else:evaluate(args.out)


if __name__=='__main__':main()
