"""구조 위험 4요인(미취업, 저소득, 저학력, 저재산) 상관 및 강건성 진단.
analysis_notebook.ipynb와 동일한 전처리를 사용한다. 실행: python code/structural_risk_diagnostics.py [--boot]
출력: phi 상관, VIF, leave-one-out 누적 지수, 단독/동시 OR, RERI(노트북식 vs 통제 후).
--boot: 모형 보정 RERI의 부트스트랩 95% CI (150회, 수 분 소요).
"""
import sys
import pandas as pd, numpy as np, itertools, warnings
import statsmodels.api as sm, statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor as vif
warnings.filterwarnings('ignore')
import os
df=pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','data','2024_life.csv'),encoding='cp949')
ic=df.iloc
nar=(ic[:,355]==2)&(ic[:,356]==2); low=ic[:,357]>=6; lng=ic[:,358]>=2
full=nar&low&lng
r1=ic[:,357]==5; r2=low&~lng; r3=(ic[:,355]==2)^(ic[:,356]==2)
ar=~full&(r1|r2|r3)
df['isolated_grp']=0; df.loc[ar,'isolated_grp']=1; df.loc[full,'isolated_grp']=2
df['isolated']=(df.isolated_grp>=1).astype(int)
df['income_log']=np.log1p(ic[:,425].fillna(0))
df['employ_grp']=ic[:,205].map({1:0,2:1,3:2,4:3,5:3,6:3,7:4,8:4})
df['education']=ic[:,23]; df['total_property']=ic[:,439]
df['gender']=ic[:,0]; df['age_grp']=ic[:,1]; df['region']=ic[:,2]
df['w']=ic[:,445]; df['wn']=df.w/df.w.sum()*len(df)
it=df.income_log.quantile(1/3); pt=df.total_property.quantile(1/3)
df['employ_un']=(df.employ_grp==4).astype(int)
df['low_income']=(df.income_log<=it).astype(int)
df['low_edu']=(df.education<=5).astype(int)
df['low_property']=(df.total_property<=pt).astype(int)
V=['employ_un','low_income','low_edu','low_property']
df['risk_combo']=df[V].sum(axis=1)
print('N',len(df),'isolated',df.isolated.sum(),'strict',(df.isolated_grp==2).sum())
print('prev',df[V].mean().round(3).to_dict())
print('risk_combo gradient',[round(np.average(df[df.risk_combo==k].isolated,weights=df[df.risk_combo==k].wn)*100,1) for k in range(5)])
# 1 correlation
print('\n[1] phi (unweighted)'); print(df[V].corr().round(3))
def wcorr(a,b,w):
    ma=np.average(a,weights=w); mb=np.average(b,weights=w)
    c=np.average((a-ma)*(b-mb),weights=w); return c/np.sqrt(np.average((a-ma)**2,weights=w)*np.average((b-mb)**2,weights=w))
print('weighted phi'); print(pd.DataFrame([[wcorr(df[a],df[b],df.wn) for b in V] for a in V],index=V,columns=V).round(3))
# education missing?
print('NA',df[V+['employ_grp','education','income_log','total_property']].isna().sum().to_dict())
# 2 VIF
X=sm.add_constant(df[V].astype(float))
print('\n[2] VIF',{v:round(vif(X.values,i+1),2) for i,v in enumerate(V)})
# income zero overlap with unemployed
print('\nincome==0 share among unemployed',round((ic[:,425].fillna(0)[df.employ_un==1]==0).mean(),3),' among employed',round((ic[:,425].fillna(0)[df.employ_un==0]==0).mean(),3))
print('P(low_income|unemp)',round(df[df.employ_un==1].low_income.mean(),3),'P(low_income|emp)',round(df[df.employ_un==0].low_income.mean(),3))
# 3 leave-one-out gradient
print('\n[3] leave-one-out risk index (0-3) weighted rate %')
for drop in V:
    keep=[v for v in V if v!=drop]; s=df[keep].sum(axis=1)
    print(' drop',drop,[round(np.average(df[s==k].isolated,weights=df[s==k].wn[df[s==k].index])*100,1) for k in range(4)])
# 4 main-effect logit
reg=pd.get_dummies(df.region,prefix='reg',drop_first=True).astype(int)
d=pd.concat([df,reg],axis=1); rc=' + '.join(reg.columns)
ctr='gender + age_grp + '+rc
m=smf.glm('isolated ~ '+' + '.join(V)+' + '+ctr,data=d,family=sm.families.Binomial(),freq_weights=d.wn).fit(cov_type='HC1')
print('\n[4] joint main-effect OR'); print(pd.DataFrame({'OR':np.exp(m.params[V]),'lo':np.exp(m.conf_int().loc[V,0]),'hi':np.exp(m.conf_int().loc[V,1])}).round(2))
print('crude (one at a time, same controls)')
for v in V:
    mm=smf.glm('isolated ~ '+v+' + '+ctr,data=d,family=sm.families.Binomial(),freq_weights=d.wn).fit(cov_type='HC1')
    print(' ',v,round(np.exp(mm.params[v]),2))
# 5 RERI: notebook-style vs adjusted (4 binaries mutually adjusted, other factors held at 0 AND ctr)
def wr(mask): 
    s=df[mask]; return np.average(s.isolated,weights=s.wn)
print('\n[5] RERI notebook-style (risk diff, others NOT excluded) vs restricted (other two factors=0) vs model-based')
for a,b in itertools.combinations(V,2):
    o=[v for v in V if v not in(a,b)]
    nb=wr((df[a]==1)&(df[b]==1))-wr((df[a]==1)&(df[b]==0))-wr((df[a]==0)&(df[b]==1))+wr((df[a]==0)&(df[b]==0))
    z=(df[o[0]]==0)&(df[o[1]]==0)
    try: rs=wr((df[a]==1)&(df[b]==1)&z)-wr((df[a]==1)&(df[b]==0)&z)-wr((df[a]==0)&(df[b]==1)&z)+wr((df[a]==0)&(df[b]==0)&z)
    except Exception: rs=np.nan
    n11=((df[a]==1)&(df[b]==1)&z).sum()
    # model-based additive interaction on risk scale via logit with interaction + other factors + controls -> marginal standardisation
    mf=smf.glm(f'isolated ~ {a}*{b} + '+' + '.join(o)+' + '+ctr,data=d,family=sm.families.Binomial(),freq_weights=d.wn).fit(cov_type='HC1')
    def pm(x,y):
        t=d.copy(); t[a]=x; t[b]=y; return np.average(mf.predict(t),weights=d.wn)
    mb=pm(1,1)-pm(1,0)-pm(0,1)+pm(0,0)
    # bootstrap CI for model-based
    print(f' {a}+{b}: notebook {nb*100:+.1f}%p | restricted(n11={n11}) {rs*100:+.1f}%p | model-adjusted {mb*100:+.1f}%p | interaction OR p={mf.pvalues[f"{a}:{b}"]:.3f}')

if '--boot' in sys.argv:
    reg=pd.get_dummies(df.region,prefix='reg',drop_first=True).astype(int)
    d=pd.concat([df,reg],axis=1); ctr='gender + age_grp + '+' + '.join(reg.columns)
    rng=np.random.default_rng(42)
    def reri(dd,a,b):
        o=[v for v in V if v not in(a,b)]
        mf=smf.glm(f'isolated ~ {a}*{b} + '+' + '.join(o)+' + '+ctr,data=dd,family=sm.families.Binomial(),freq_weights=dd.wn).fit()
        def pm(x,y):
            t=dd.copy(); t[a]=x; t[b]=y; return np.average(mf.predict(t),weights=dd.wn)
        return (pm(1,1)-pm(1,0)-pm(0,1)+pm(0,0))*100
    for a,b in [('employ_un','low_edu'),('employ_un','low_income')]:
        est=reri(d,a,b); bs=[reri(d.sample(len(d),replace=True,random_state=int(s)),a,b) for s in rng.integers(0,1e6,150)]
        print(a,b,round(est,1),'95%CI',np.round(np.percentile(bs,[2.5,97.5]),1))
