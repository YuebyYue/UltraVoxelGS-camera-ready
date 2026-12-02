"""Prepare one ultrasound case in a new output directory."""
import argparse,json,os,shutil,subprocess,sys
from pathlib import Path


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--dataset',choices=['A','B'],required=True)
    parser.add_argument('--geometry',type=Path)
    parser.add_argument('--source-indices',type=Path,help='JSON list of raw source-view indices')
    parser.add_argument('--max-sources',type=int,default=-1)
    parser.add_argument('--copy-images',action='store_true')
    parser.add_argument('--gpu',default='0')
    args=parser.parse_args()
    source=args.source.resolve();dest=args.output.resolve()
    if dest.exists():parser.error('Output must be a new directory')
    if dest == source or source in dest.parents:parser.error('Output must be outside the source case')
    if dest.name != source.name:parser.error('Keep the case name unchanged for normalization lookup')
    if not (source/'sparse/0/images_p.txt').is_file():parser.error('Missing sparse/0/images_p.txt')
    geometry=args.geometry or (source/'voxel_bbox_sdw_gpu.json')
    bbox=json.loads(geometry.read_text()) if geometry.is_file() else {}
    indices=json.loads(args.source_indices.read_text()) if args.source_indices else bbox.get('used_view_indices')
    if args.source_indices or indices is not None:
        if not isinstance(indices,list) or not indices:
            parser.error('Source indices must be a non-empty JSON list')
        if any(type(index) is not int or index < 0 for index in indices):
            parser.error('Source indices must contain non-negative integers')
    if args.dataset=='B' and indices is None:parser.error('Dataset B requires explicit source indices or a source bbox containing used_view_indices')
    if indices is not None and args.max_sources>0:indices=indices[:args.max_sources]
    os.environ['CUDA_VISIBLE_DEVICES']=args.gpu
    os.environ.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
    import torch
    from generate_data.fast_volume import FastVolumeInterpolator
    dest.mkdir(parents=True)
    shutil.copytree(source/'sparse',dest/'sparse')
    if args.copy_images:shutil.copytree(source/'images',dest/'images')
    else:(dest/'images').symlink_to(source/'images',target_is_directory=True)
    if (source/'metas').is_dir():shutil.copytree(source/'metas',dest/'metas')
    for p in source.parent.glob('normalization*.json'):
        target=dest.parent/p.name
        if target.exists() and target.read_bytes()!=p.read_bytes():
            raise ValueError('Output parent contains conflicting normalization: '+str(target))
        shutil.copy2(p,target)
    if bbox:(dest/'voxel_bbox_sdw_gpu.json').write_text(json.dumps(bbox,indent=2))
    res=bbox.get('target_res_hw',[88,160] if args.dataset=='A' else [256,256])
    voxel=float(bbox.get('voxel_size',.00075 if args.dataset=='A' else .001))
    fovx=bbox.get('fov_x',[-.02,.02] if args.dataset=='A' else [-.0512,.0512])
    fovz=bbox.get('fov_z',[0.,.077] if args.dataset=='A' else [0.,.1792])
    fusion=FastVolumeInterpolator(dest,torch.device('cuda'),
        max_views=args.max_sources if args.max_sources>0 else None,
        view_step=int(bbox.get('view_step',5 if args.dataset=='A' else 1)),
        view_batch_size=30,save_suffix='',voxel_size=voxel,
        target_res=res,fov_x=fovx,fov_z=fovz,
        include_view_indices=','.join(map(str,indices)) if indices is not None else None)
    result=fusion.run()
    if result is None or result['num_voxels']==0:raise RuntimeError('No occupied voxels generated')
    command=[sys.executable,str(Path(__file__).parent/'generate_data/block_intersection_from_sdw.py'),
        '--root',str(dest),'--expansion','.01','--sample-res',*map(str,res)]
    subprocess.run(command,check=True)
    summary=json.loads((dest/'batch_summary_blocks_sdw_intersection_gpu_fast.json').read_text())
    if summary['failed']:raise RuntimeError('Block generation failed')
    (dest/'preparation.json').write_text(json.dumps({'source':str(source),'output':str(dest),
        'geometry':str(geometry) if bbox else None,'sources':fusion.used_view_indices,
        'voxels':result['num_voxels'],'blocks':summary['total_blocks_generated'],
        'fusion_seconds':fusion.timings},indent=2))
    print(json.dumps({'output':str(dest),'voxels':result['num_voxels'],'blocks':summary['total_blocks_generated']}))


if __name__=='__main__':main()
