"""Re-evaluate the original full-model checkpoint for presentation figures only."""
from pathlib import Path
import sys, json, hashlib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from src.data.dataset_new import GrainDatasetNew
from src.models.hierarchical_model import HierarchicalGrainClassifier
def apply_tta(image):
 return torch.stack([image,torch.flip(image,[2]),torch.flip(image,[1]),
                     torch.rot90(image,1,[1,2]),torch.rot90(image,2,[1,2]),torch.rot90(image,3,[1,2])])

torch.set_num_threads(4)
checkpoint=ROOT/'checkpoints/exp_combined/best_model.pth'
model=HierarchicalGrainClassifier(pretrained=False)
state=torch.load(checkpoint,map_location='cpu',weights_only=True)
model.load_state_dict(state.get('model_state_dict',state))
model.eval()
dataset=GrainDatasetNew(split='test')
names=['Peloid','Ooid','Broken ooid','Intraclast']
cm=[[0]*4 for _ in range(4)];records=[]
with torch.inference_mode():
 for i in range(len(dataset)):
  image,_,meta=dataset[i]
  logits=model(apply_tta(image))
  p={k:torch.sigmoid(v.mean()).item() for k,v in logits.items()}
  pred=0 if p['stage1']>0.5 else (3 if p['stage2']<0.5 else (1 if p['stage3']>0.5 else 2))
  true=names.index(meta['label']);cm[true][pred]+=1
  records.append({**meta,'predicted':names[pred],'patch_filename':dataset.samples[i]['patch_filename']})
out={'checkpoint':str(checkpoint.relative_to(ROOT)),'sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'split':'data/processed/test_split.json','tta':'six geometric views; mean head logits; thresholds 0.5','confusion_matrix':cm,'records':records}
out['balanced_accuracy']=sum(cm[i][i]/sum(cm[i]) for i in range(4))/4
out['overall_accuracy']=sum(cm[i][i] for i in range(4))/len(records)
(ROOT/'presentation/verified-error-analysis.json').write_text(json.dumps(out,indent=2))
print(json.dumps({k:v for k,v in out.items() if k!='records'},indent=2))
