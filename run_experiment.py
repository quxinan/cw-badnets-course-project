import argparse, json, random
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from attacks import poison_batch, add_trigger, cw_l2

class Net(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Conv2d(1,32,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Conv2d(32,64,3,padding=1),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(64*7*7,128),nn.ReLU(),nn.Linear(128,10))
    def forward(self,x): return self.net(x)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=5); p.add_argument('--poison-rate',type=float,default=.1); p.add_argument('--limit',type=int,default=0); p.add_argument('--device',default='cpu'); p.add_argument('--cw-samples',type=int,default=100); a=p.parse_args()
    random.seed(7); torch.manual_seed(7); dev=torch.device(a.device); tf=transforms.ToTensor()
    train=datasets.FashionMNIST('data',train=True,download=True,transform=tf); test=datasets.FashionMNIST('data',train=False,download=True,transform=tf)
    if a.limit: train=Subset(train,range(min(a.limit,len(train))))
    dl=DataLoader(train,batch_size=128,shuffle=True); tl=DataLoader(test,batch_size=256); model=Net().to(dev); opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    for ep in range(a.epochs):
        model.train(); total=0
        for x,y in dl:
            x,y=x.to(dev),y.to(dev); x,y=poison_batch(x,y,0,a.poison_rate); opt.zero_grad(); loss=nn.functional.cross_entropy(model(x),y); loss.backward(); opt.step(); total+=loss.item()
        print(f'epoch {ep+1}/{a.epochs} loss={total/len(dl):.4f}')
    model.eval(); correct=n=0; asr=tn=0
    with torch.no_grad():
        for x,y in tl:
            x,y=x.to(dev),y.to(dev); pred=model(x).argmax(1); correct+=pred.eq(y).sum().item(); n+=len(y); mask=y.ne(0); asr+=model(add_trigger(x[mask])).argmax(1).eq(0).sum().item(); tn+=mask.sum().item()
    xs=[]; ys=[]
    with torch.no_grad():
        for x,y in tl:
            x,y=x.to(dev),y.to(dev); m=model(x).argmax(1).eq(y)
            if m.any(): xs.append(x[m]); ys.append(y[m])
            if sum(len(z) for z in xs)>=a.cw_samples: break
    x=torch.cat(xs)[:a.cw_samples]; y=torch.cat(ys)[:a.cw_samples]; adv=cw_l2(model,x,y,steps=100,binary_search_steps=5)
    with torch.no_grad(): cw_asr=model(adv).argmax(1).ne(y).float().mean().item(); cw_l2v=(adv-x).flatten(1).norm(p=2,dim=1).mean().item()
    out={'dataset':'FashionMNIST','seed':7,'epochs':a.epochs,'poison_rate':a.poison_rate,'clean_accuracy':correct/n,'badnets_asr_target_0':asr/tn,'cw_untargeted_success_rate':cw_asr,'cw_mean_l2':cw_l2v,'cw_samples':len(x),'device':str(dev)}
    Path('results').mkdir(exist_ok=True); Path('results/metrics.json').write_text(json.dumps(out,indent=2),encoding='utf-8'); print(json.dumps(out,indent=2)); torch.save(model.cpu().state_dict(),'results/model.pt')
if __name__=='__main__': main()
