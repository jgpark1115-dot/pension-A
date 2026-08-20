import json, math
import numpy as np, pandas as pd
import yfinance as yf
TICKERS=['QQQM','QLD','TQQQ','SOXL']; DAILY=9.9; END=pd.Timestamp('2026-08-20'); COMMON=pd.Timestamp('2020-10-13'); LONG=pd.Timestamp('2010-03-11')
TARGETS=[x/100 for x in range(3,21)]

def data(t):
 d=yf.download(t,start='2006-01-01',end='2026-08-21',auto_adjust=False,progress=False,threads=False)
 if isinstance(d.columns,pd.MultiIndex): d.columns=d.columns.get_level_values(0)
 s=d['Close'].dropna().astype(float); s.index=pd.to_datetime(s.index).tz_localize(None); return s.loc[:END]

def xirr(flows,dlast,final):
 if not flows or final<=0:return float('nan')
 d0=flows[0][0]; cf=[(d,-a) for d,a in flows]+[(dlast,final)]
 def f(r):return sum(c/((1+r)**((d-d0).days/365.25)) for d,c in cf)
 lo=-.9999;hi=1.;flo=f(lo);fhi=f(hi)
 for _ in range(60):
  if np.sign(flo)!=np.sign(fhi):break
  hi=hi*2+1;fhi=f(hi)
 else:return float('nan')
 for _ in range(140):
  m=(lo+hi)/2;fm=f(m)
  if np.sign(fm)==np.sign(flo):lo=m;flo=fm
  else:hi=m
 return (lo+hi)/2

def sim(s,target,start):
 p=s.loc[(s.index>=start)&(s.index<=END)]
 sh=cost=cash=ext=real=salegross=0.;sales=0;flows=[];cb=[];cyc=[];ctd=0;incy=False;minret=0.
 for d,px in p.items():
  px=float(px);sold=False
  if sh>0 and cost>0:
   ret=sh*px/cost-1;minret=min(minret,ret)
   if ret>=target and math.floor(sh)>=1:
    q=float(math.floor(sh));avg=cost/sh;rem=avg*q;proc=q*px
    sh-=q;cost-=rem;cash+=proc;real+=proc-rem;salegross+=proc;sales+=1;sold=True
    if incy:cyc.append(ctd)
    incy=False;ctd=0
  if not sold:
   incy=True;ctd+=1;use=min(cash,DAILY);cash-=use;need=DAILY-use
   if need>1e-10:ext+=need;flows.append((d,need))
   sh+=DAILY/px;cost+=DAILY
  cb.append(cost)
 last=p.index[-1];final=cash+sh*float(p.iloc[-1]);yrs=(last-p.index[0]).days/365.25
 return {'target':round(target*100,1),'xirr':xirr(flows,last,final),'external':ext,'profit':final-ext,'final':final,'sales':sales,'sales_py':sales/yrs,'avg_cb':float(np.mean(cb)),'max_cb':float(np.max(cb)),'avg_cycle_td':float(np.mean(cyc)) if cyc else None,'max_cycle_td':max(cyc) if cyc else None,'unfinished_td':ctd,'realized':real,'salegross':salegross,'turnover_py':salegross/float(np.mean(cb))/yrs if np.mean(cb)>0 else None,'min_pos_ret':minret}

def port(pe,tgts):
 dates=sorted(set().union(*[set(s.loc[(s.index>=COMMON)&(s.index<=END)].index) for s in pe.values()]));st={t:[0.,0.,0] for t in TICKERS};cash=ext=real=0.;flows=[];cbs=[];last={}
 for d in dates:
  sold=set()
  for t in TICKERS:
   if d in pe[t].index:last[t]=float(pe[t].loc[d])
  for t in TICKERS:
   if d not in pe[t].index:continue
   sh,cost,n=st[t];px=last[t]
   if sh>0 and cost>0 and sh*px/cost-1>=tgts[t] and math.floor(sh)>=1:
    q=float(math.floor(sh));avg=cost/sh;rem=avg*q;proc=q*px;st[t]=[sh-q,cost-rem,n+1];cash+=proc;real+=proc-rem;sold.add(t)
  for t in TICKERS:
   if d not in pe[t].index or t in sold:continue
   px=last[t];use=min(cash,DAILY);cash-=use;need=DAILY-use
   if need>1e-10:ext+=need;flows.append((d,need))
   st[t][0]+=DAILY/px;st[t][1]+=DAILY
  cbs.append(sum(v[1] for v in st.values()))
 final=cash+sum(st[t][0]*last[t] for t in TICKERS);ld=dates[-1]
 return {'targets':{t:tgts[t]*100 for t in TICKERS},'xirr':xirr(flows,ld,final),'external':ext,'profit':final-ext,'final':final,'avg_cb':float(np.mean(cbs)),'max_cb':float(np.max(cbs)),'sales':{t:int(st[t][2]) for t in TICKERS},'realized':real}

P={t:data(t) for t in TICKERS};out={'data':{t:[str(P[t].index.min().date()),str(P[t].index.max().date()),len(P[t])] for t in TICKERS},'common':{},'long':{},'portfolio':{}}
for t in TICKERS:out['common'][t]=[sim(P[t],z,COMMON) for z in TARGETS]
for t in ['QLD','TQQQ','SOXL']:out['long'][t]=[sim(P[t],z,LONG) for z in TARGETS]
for z in [5,6,7,8,9,10,12,15,20]:out['portfolio'][f'uniform_{z}']=port(P,{t:z/100 for t in TICKERS})
best={};rob={}
for t in TICKERS:
 rows=out['common'][t];best[t]=max(rows,key=lambda r:r['xirr'])['target']/100
 if t in out['long']:
  lm={r['target']:r for r in out['long'][t]};rob[t]=max(rows,key=lambda r:min(r['xirr'],lm[r['target']]['xirr']))['target']/100
 else:rob[t]=best[t]
out['portfolio']['mixed_best_common']=port(P,best);out['portfolio']['mixed_robust']=port(P,rob)
print(json.dumps(out,allow_nan=True))
