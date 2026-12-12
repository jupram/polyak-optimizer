import argparse,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(); p.add_argument('runs',nargs='+'); a=p.parse_args()
    runs=[json.loads((Path(r)/'metrics.json').read_text()) for r in a.runs]
    keys=('data_manifest_sha256','seed','context','batch','accum','width','heads','layers','precision','tf32','eval_batches','torch_version')
    for k in keys:
        if any(r['config'][k]!=runs[0]['config'][k] for r in runs): print('WARNING: mismatched',k)
    histories=[{x['step']:x for x in r['history']} for r in runs]
    common=sorted(set.intersection(*(set(h) for h in histories)))
    print('step,'+','.join(str(r)+':val_ce' for r in a.runs))
    for s in common: print(str(s)+','+','.join(f'{h[s]["val_ce"]:.6f}' for h in histories))
    if common:
        print('\nLast matched step:',common[-1])
        for r,h in zip(a.runs,histories):
            x=h[common[-1]]; print(r, 'ppl',round(x['val_ppl'],4),'acc',round(x['val_accuracy'],4),'seconds',round(x['train_seconds'],2))
if __name__=='__main__': main()
