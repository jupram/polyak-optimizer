"""Prepare one shared, versioned TinyStories cache for all optimizer runs."""
import argparse, hashlib, json, os
from pathlib import Path
import numpy as np


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def main():
    from datasets import load_dataset
    from huggingface_hub import HfApi
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    from tokenizers.pre_tokenizers import ByteLevel
    p=argparse.ArgumentParser()
    p.add_argument('--out',default='data/tinystories')
    p.add_argument('--revision',default='main')
    p.add_argument('--vocab',type=int,default=4096)
    p.add_argument('--tokenizer-stories',type=int,default=50000)
    p.add_argument('--max-train-stories',type=int,default=0,help='0 uses full split')
    p.add_argument('--max-val-stories',type=int,default=0)
    a=p.parse_args()
    if not 300 <= a.vocab <= 65536 or a.tokenizer_stories<1 or min(a.max_train_stories,a.max_val_stories)<0:
        p.error('invalid vocabulary or story limit')
    out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():
        raise SystemExit('Cache already exists. Choose a new --out to rebuild.')
    repo='roneneldan/TinyStories'
    revision=HfApi().dataset_info(repo,revision=a.revision).sha
    def split(name):
        return load_dataset(repo,split=name,revision=revision,streaming=True)
    def texts(name,limit):
        for i,row in enumerate(split(name)):
            if limit and i>=limit: break
            yield row['text']
    tok=Tokenizer(models.BPE(unk_token='<unk>'))
    tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder=decoders.ByteLevel()
    trainer=trainers.BpeTrainer(vocab_size=a.vocab,special_tokens=['<unk>','<eos>'],initial_alphabet=ByteLevel.alphabet())
    limit=min(a.tokenizer_stories,a.max_train_stories) if a.max_train_stories else a.tokenizer_stories
    tok.train_from_iterator(texts('train',limit),trainer=trainer)
    tok.save(str(out/'tokenizer.json'))
    eos=tok.token_to_id('<eos>')
    meta=dict(dataset=repo,revision=revision,vocab=tok.get_vocab_size(),eos=eos,dtype='<u2',tokenizer_sha256=digest(out/'tokenizer.json'),splits={})
    for name,limit in [('train',a.max_train_stories),('validation',a.max_val_stories)]:
        dest=out/f'{name}.bin'; temp=out/f'{name}.tmp'; n=0; stories=0; batch=[]
        with temp.open('wb') as f:
            def flush():
                nonlocal n,stories
                ids=tok.encode_batch(batch,add_special_tokens=False)
                for e in ids:
                    arr=np.asarray(e.ids+[eos],dtype='<u2'); f.write(arr.tobytes()); n+=len(arr)
                stories+=len(batch); batch.clear()
            for text in texts(name,limit):
                batch.append(text)
                if len(batch)>=512: flush()
                if stories and stories%102400==0 and not batch: print(name,stories,n,flush=True)
            if batch: flush()
        os.replace(temp,dest)
        meta['splits'][name]=dict(tokens=n,stories=stories,sha256=digest(dest))
    tmp=out/'manifest.tmp'; tmp.write_text(json.dumps(meta,indent=2)); os.replace(tmp,out/'manifest.json')
    print(json.dumps(meta,indent=2))

if __name__=='__main__': main()
