import numpy as np
import pandas as pd
from scipy.optimize import minimize
from config import AI_SUCCESS, CHANNEL_COST, ESCALATION_COST, CHANNEL_CAPACITY
CHANNELS = ["AI", "L1", "Expert"]

def demand_by_category(df):
    counts = df["category"].value_counts()
    return {k: int(counts.get(k, 0)) for k in AI_SUCCESS}

def optimize_allocation(demand, ai_success=None):
    probs = ai_success or AI_SUCCESS
    cats = list(demand); d = np.array([demand[k] for k in cats], dtype=float)
    nk, nj = len(cats), len(CHANNELS); cap = np.array([CHANNEL_CAPACITY[c] for c in CHANNELS], dtype=float)
    if d.sum() > cap.sum(): raise ValueError("Total demand exceeds total modeled capacity; increase capacity or reduce demand.")
    linear = np.zeros((nk, nj))
    for i, k in enumerate(cats):
        p = probs.get(k, 0.5); linear[i] = [CHANNEL_COST["AI"]+(1-p)*ESCALATION_COST, CHANNEL_COST["L1"], CHANNEL_COST["Expert"]]
    q = np.array([0.0025,0.012,0.028])
    def objective(z):
        x=z.reshape(nk,nj); loads=x.sum(axis=0); return float((linear*x).sum()+(q*loads**2).sum())
    constraints=[{"type":"eq","fun":lambda z,i=i:z.reshape(nk,nj)[i].sum()-d[i]} for i in range(nk)]
    constraints += [{"type":"ineq","fun":lambda z,j=j:cap[j]-z.reshape(nk,nj)[:,j].sum()} for j in range(nj)]
    x0=np.zeros((nk,nj))
    for i in range(nk): x0[i]=d[i]*cap/cap.sum()
    res=minimize(objective,x0.ravel(),method="SLSQP",bounds=[(0,None)]*(nk*nj),constraints=constraints,options={"maxiter":1500,"ftol":1e-8})
    if not res.success: raise RuntimeError(f"Optimization did not converge: {res.message}")
    continuous=res.x.reshape(nk,nj); integer=np.floor(continuous).astype(int)
    for i in range(nk):
        remainder=int(d[i]-integer[i].sum()); order=np.argsort(-(continuous[i]-integer[i]))
        for j in order[:remainder]: integer[i,j]+=1
    for j in range(nj):
        while integer[:,j].sum()>cap[j]:
            candidates=[(i,jj) for i in range(nk) for jj in range(nj) if jj!=j and integer[i,j]>0 and integer[:,jj].sum()<cap[jj]]
            if not candidates: raise RuntimeError("Integer rounding made capacities infeasible.")
            i,jj=min(candidates,key=lambda pair:linear[pair[0],pair[1]]-linear[pair[0],j]); integer[i,j]-=1; integer[i,jj]+=1
    return pd.DataFrame(integer,index=cats,columns=CHANNELS),float(res.fun)

def baseline_allocation(demand):
    ai_categories={"ACCOUNT","DELIVERY","INVOICE","SUBSCRIPTION","SHIPPING"}; expert_categories={"CONTACT","FEEDBACK","REFUND"}; rows={}
    for k,n in demand.items():
        row={c:0 for c in CHANNELS}
        if k in ai_categories: row["AI"]=n
        elif k in expert_categories: row["Expert"]=n
        else: row["L1"]=n
        rows[k]=row
    return pd.DataFrame.from_dict(rows,orient="index").reindex(columns=CHANNELS,fill_value=0)

def monte_carlo(allocation,n_sims=500,seed=42):
    rng=np.random.default_rng(seed); cats=list(allocation.index); results=[]
    for _ in range(n_sims):
        total_cost=0.0; escalations=0; total=0; loads=np.zeros(3)
        for k in cats:
            planned=allocation.loc[k].to_numpy(dtype=int); actual=rng.poisson(max(0,planned.sum())); total+=actual
            if planned.sum()==0: continue
            routed=rng.multinomial(actual,planned/planned.sum()); ai_n=routed[0]
            failed=ai_n-rng.binomial(ai_n,AI_SUCCESS.get(k,0.5)); escalations+=failed
            loads += [ai_n,routed[1]+failed,routed[2]]
            total_cost += ai_n*CHANNEL_COST["AI"]+failed*(CHANNEL_COST["L1"]+ESCALATION_COST)+routed[1]*CHANNEL_COST["L1"]+routed[2]*CHANNEL_COST["Expert"]
        capacities=np.array([CHANNEL_CAPACITY[c] for c in CHANNELS]); overload=np.maximum(loads-capacities,0); utilization=loads/capacities
        waiting_proxy=float(np.sum(5*utilization**2+20*(overload>0)*(utilization-1)))
        total_cost += float(np.sum(0.02*loads**2)+np.sum(3.0*overload**2))
        results.append({"cost":total_cost,"waiting_proxy":waiting_proxy,"escalation_rate":escalations/max(total,1),"capacity_violation":int(overload.sum()),"total_tickets":total})
    return pd.DataFrame(results)
