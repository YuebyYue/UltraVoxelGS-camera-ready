"""Evaluate saved renderings against saved targets or canonical raw frames."""
import argparse,json,re,sys,os
from pathlib import Path
import numpy as np
from PIL import Image
os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
import torch
from src.evaluation.metrics import compute_psnr,compute_ssim,compute_lpips


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--predictions',type=Path,required=True)
    parser.add_argument('--raw-case',type=Path)
    parser.add_argument('--protocol',choices=['saved-target','canonical-a','canonical-a-voxel'],default='saved-target')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--batch-size',type=int,default=32)
    args=parser.parse_args()
    mapping={}
    if args.protocol.startswith('canonical-a'):
        if args.raw_case is None:parser.error('canonical-a requires --raw-case')
        for line in (args.raw_case/'sparse/0/images_p.txt').read_text().splitlines():
            fields=line.split()
            if len(fields)>=10 and not line.startswith('#') and fields[9].lower().endswith(('.png','.jpg','.jpeg')):
                mapping[int(fields[0])-1]=fields[9]
    pairs=[]
    for prediction in sorted(args.predictions.glob('**/color/*.png')):
        view=int(prediction.stem)
        if args.protocol.startswith('canonical-a'):
            modulo = 5 if args.protocol=='canonical-a-voxel' else 10
            if view % modulo != 3:raise ValueError('Prediction outside selected target subset: '+str(prediction))
            target=args.raw_case/'images'/mapping[view]
        else:target=prediction.parent.parent/'target'/prediction.name
        if not target.is_file():raise FileNotFoundError(target)
        pairs.append((view,prediction,target))
    if not pairs:raise ValueError('No color renderings found')
    rows=[]
    def load(path,target=False):
        with Image.open(path) as image:
            image=image.convert('L')
            if (target and args.protocol.startswith('canonical-a')) or args.protocol=='canonical-a-voxel':
                image=image.resize((88,160),Image.Resampling.BILINEAR)
            return np.asarray(image,dtype=np.float32)/255.
    for offset in range(0,len(pairs),args.batch_size):
        batch=pairs[offset:offset+args.batch_size]
        pred=torch.from_numpy(np.stack([load(p) for _,p,_ in batch]))[:,None].to(args.device)
        gt=torch.from_numpy(np.stack([load(g,True) for _,_,g in batch]))[:,None].to(args.device)
        if pred.shape!=gt.shape:raise ValueError(f'Prediction/target shape mismatch: {pred.shape}, {gt.shape}')
        values=[f(gt.repeat(1,3,1,1),pred.repeat(1,3,1,1)).tolist() if f==compute_lpips else f(gt,pred).tolist() for f in [compute_psnr,compute_ssim,compute_lpips]]
        for i,(view,prediction,target) in enumerate(batch):
            rows.append(dict(view=view,prediction=str(prediction),target=str(target),**{k:v[i] for k,v in zip(['psnr','ssim','lpips'],values)}))
    report={'protocol':args.protocol,'count':len(rows),'mean':{k:float(np.mean([r[k] for r in rows])) for k in ['psnr','ssim','lpips']},'rows':rows}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='rows'}))


if __name__=='__main__':main()
