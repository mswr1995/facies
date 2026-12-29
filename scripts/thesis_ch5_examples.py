"""Reproduce the seed-42 comparison and the independent illustrative Grad-CAM run on CPU."""
import json
from pathlib import Path
import numpy as np
import torch
from scripts.thesis_phase_b_eval import (CHECKPOINTS, FlatResNet18, HierarchicalGrainClassifier,
    GrainDatasetNew, LABEL_MAP, predict)
from scripts.r1.gradcam import gradcam, CLASS_NAMES

def seed42():
    ds = GrainDatasetNew(split='test', split_dir='data/processed')
    images = torch.stack([ds[i][0] for i in range(len(ds))])
    truth = np.array([LABEL_MAP[g['label']] for g in ds.samples])
    records = json.loads(Path('results/thesis/phase_b_seed42.json').read_text())
    ids = [g['grain_id'] for g,t in zip(ds.samples,truth) if t==2]
    predictions = []
    for name in ['flat_baseline','exp7_fresh','exp8_fresh','exp_combined']:
        kind,path = CHECKPOINTS[name]
        state = torch.load(path, map_location='cpu', weights_only=True)
        model = (FlatResNet18 if kind=='flat' else HierarchicalGrainClassifier)(pretrained=False)
        model.load_state_dict(state.get('model_state_dict',state))
        model.eval()
        for tta in ([False,True] if name=='exp8_fresh' else [name=='exp_combined']):
            with torch.no_grad():
                p = torch.cat([predict(model,kind,b,tta) for b in images.split(64)]).numpy()
            mat = np.bincount(4*truth+p,minlength=16).reshape(4,4)
            assert np.array_equal(mat,records[name]['tta' if tta else 'no_tta']['confusion_matrix'])
            predictions.append(p[truth==2])
            print(name,tta,ids,p[truth==2],mat.diagonal(),flush=True)
    return ids,predictions

def cam_examples():
    # Same split, separate retraining. Never merge with the E9 predictions.
    ds=GrainDatasetNew(split='test',split_dir='data/repeated_splits/seed_020',
                       patches_dir='data/processed/patches_fitall')
    g=json.loads(Path('results/r1/final/gradcam_seed_020.json').read_text())['grains']
    assert [x['grain_id'] for x in g]==[x['grain_id'] for x in ds.samples]
    pairs=[(0,0),(0,3),(3,3),(3,0)]
    chosen=[]
    for a,b in pairs:
        idx=[i for i,x in enumerate(g) if x['true']==CLASS_NAMES[a] and x['pred']==CLASS_NAMES[b]]
        print('Grad-CAM',a,b,len(idx),np.nanmean([g[i]['cam_in_mask']['layer3']['stage1' if b==0 else 'stage2'] for i in idx]))
        chosen.extend(idx[:2])
    model=HierarchicalGrainClassifier(pretrained=False)
    model.load_state_dict(torch.load('checkpoints/r1/final_seed_020/best_model.pth',map_location='cpu',weights_only=True))
    model.eval()
    imgs=torch.stack([ds[i][0] for i in chosen])
    with torch.no_grad():
        pred=predict(model,'hier',imgs,True).numpy()
    assert [CLASS_NAMES[k] for k in pred]==[g[i]['pred'] for i in chosen]
    signs=torch.tensor([[1 if k==0 else -1,-1 if k==3 else 1,-1] for k in pred],dtype=torch.float32)
    maps=gradcam(model,imgs,signs)['layer3']
    return [(g[j],maps['stage1' if pred[i]==0 else 'stage2'][i]) for i,j in enumerate(chosen)]

if __name__=='__main__':
    torch.set_num_threads(4)
    seed42()
    cam_examples()
