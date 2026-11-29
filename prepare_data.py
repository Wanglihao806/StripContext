"""Recreate fixed DeepCrack images or corrected AITEX tiles from source files.

No repartitioning, model execution, or selection from evaluation results.
"""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parent
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def prepare(dataset,source,output,limit=None):
    manifest=json.loads((ROOT/'splits'/f'{dataset}_manifest.json').read_text('utf8'))
    audit=json.loads((ROOT/'splits'/f'{dataset}_source_audit.json').read_text('utf8'))
    records={r['image']:r for r in audit['rows']}
    output.mkdir(parents=True,exist_ok=False)
    rows=[r for rr in manifest['splits'].values() for r in rr]
    if limit:
        chosen={0,len(rows)-1,*range(min(limit,len(rows)))}
        offset=0
        for splitrows in manifest['splits'].values():
            for flag in [False,True]:
                ix=next((i for i,r in enumerate(splitrows) if r['positive']==flag),None)
                if ix is not None:chosen.add(offset+ix)
            offset+=len(splitrows)
        rows=[rows[i] for i in sorted(chosen)]
    checked=set();n=0
    for row in rows:
        raw=records[row['source_image']]
        # Strip the saved project prefix data/external/<dataset-version>/.
        local=lambda s:source.joinpath(*Path(s).parts[3:])
        image=local(raw['image'])
        paths=[image,*[local(x) for x in raw['masks']]]
        hashes=[raw['image_file_sha256'],*raw['mask_sha256']]
        for p,h in zip(paths,hashes):
            if p not in checked:
                if sha(p)!=h:raise ValueError(f'Source hash mismatch: {p}')
                checked.add(p)
        with Image.open(image) as im:rgb=im.convert('RGB')
        masks=[]
        for p in paths[1:]:
            with Image.open(p) as im:masks.append(np.asarray(im.convert('L'))>127)
        gt=np.logical_or.reduce(masks) if masks else np.zeros((rgb.height,rgb.width),bool)
        label=Image.fromarray(gt.astype('uint8')*255)
        box=tuple(row['crop_xyxy'])
        a=rgb.crop(box).resize((256,512),Image.Resampling.BILINEAR)
        b=label.crop(box).resize((256,512),Image.Resampling.NEAREST)
        for value,key in [(a,'image'),(b,'mask')]:
            target=output/Path(row[key]).name;value.save(target)
            if sha(target)!=row[key+'_file_sha256']:
                raise ValueError(f'Prepared PNG differs; use the pinned Pillow version: {target}')
        n+=1
    report=dict(dataset=dataset,prepared_pairs=n,verified_source_files=len(checked),limited_check=limit is not None,model_forwards=0)
    (output/'preparation.json').write_text(json.dumps(report,indent=2),'utf8')
    print(json.dumps(report))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=['DeepCrack','AITEX'],required=True)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--check-first',type=int,default=None,help='Validate a small subset only; not sufficient for training')
    a=p.parse_args();prepare(a.dataset,a.source,a.output,a.check_first)
