"""포스터 수치의 가중/비가중 확인. 집계값만 outputs/verify_weighted.txt 에 저장한다.
실행(프로젝트 루트): python code/verify_weighted.py
전처리는 code/analysis_notebook.ipynb 와 같다.
"""
import os, sys, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm, statsmodels.formula.api as smf
from scipy.special import expit
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings('ignore')
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
df = pd.read_csv(os.path.join(ROOT, 'data', '2024_life.csv'), encoding='cp949')
ic = df.iloc
full = (ic[:, 355] == 2) & (ic[:, 356] == 2) & (ic[:, 357] >= 6) & (ic[:, 358] >= 2)
risk = ~full & ((ic[:, 357] == 5) | ((ic[:, 357] >= 6) & ~(ic[:, 358] >= 2)) | ((ic[:, 355] == 2) ^ (ic[:, 356] == 2)))
df['grp'] = np.where(full, 2, np.where(risk, 1, 0))
df['isolated'] = (df.grp >= 1).astype(int)
dur = ic[:, 358].copy()
new = pd.DataFrame(index=df.index)
new['phq9'] = ic[:, 143:152].sub(1).sum(axis=1)
new['burnout'] = (ic[:, 140] == 1).astype(int)
new['subj_health'] = 6 - ic[:, 166]
new['life_sat'] = ic[:, 360]
new['social_trust'] = ic[:, 363]
inc = np.log1p(ic[:, 425].fillna(0))
emp = ic[:, 205].map({1: 0, 2: 1, 3: 2, 4: 3, 5: 3, 6: 3, 7: 4, 8: 4})
prop = ic[:, 439]
new['employ_un'] = (emp == 4).astype(int)
new['low_income'] = (inc <= inc.quantile(1/3)).astype(int)
new['low_edu'] = (ic[:, 23] <= 5).astype(int)
new['low_property'] = (prop <= prop.quantile(1/3)).astype(int)
new['gender'] = ic[:, 0]; new['age_grp'] = ic[:, 1]; new['region'] = ic[:, 2]
new['w'] = ic[:, 445] / ic[:, 445].sum() * len(df)
d = pd.concat([df[['grp', 'isolated']], new], axis=1)
V = ['employ_un', 'low_income', 'low_edu', 'low_property']
d['risk_combo'] = d[V].sum(axis=1)
d['capital'] = d.region.isin([11, 23, 31]).astype(int)

lines = []
def say(*a):
    s = ' '.join(str(x) for x in a); print(s); lines.append(s)
def both(x, mask):
    return '비가중 %.1f%% / 가중 %.1f%%' % (x[mask].mean()*100, np.average(x[mask], weights=d.w[mask])*100)
every = pd.Series(True, index=d.index)

say('[1] 표본', len(d), '| 위험+은둔', int(d.isolated.sum()), '| 은둔', int((d.grp == 2).sum()))
say('  위험+은둔 비율:', both(d.isolated, every))
say('  은둔 비율(전체):', both((d.grp == 2).astype(int), every))
say('[2] 도넛: 1,995명 중 은둔:', both((d.grp == 2).astype(int), d.isolated == 1))
say('[3] 외출 제한 6개월 이상 (위험+은둔, 응답자):', both((dur >= 2).astype(int), (d.isolated == 1) & dur.notna()),
    '| 응답자 N =', int(((d.isolated == 1) & dur.notna()).sum()))
say('[4] 누적 위험별')
for k in range(5):
    m = d.risk_combo == k
    say('  %d개 N=%d %s' % (k, m.sum(), both(d.isolated, m)))

reg = ' + C(region)'
say('[7] 경계별 OR (설문 가중 로지스틱, HC1)')
d['severe'] = (d.grp == 2).astype(int)
for label, formula in [('진입(지역 시도)', 'isolated ~ %s + gender + age_grp' + reg),
                       ('심화(수도권)', 'severe ~ %s + gender + age_grp + capital'),
                       ('심화(지역 시도)', 'severe ~ %s + gender + age_grp' + reg)]:
    m = smf.glm(formula % ' + '.join(V), data=d, family=sm.families.Binomial(), freq_weights=d.w).fit(cov_type='HC1')
    for v in V:
        lo, hi = np.exp(m.conf_int().loc[v])
        say('  %s %s OR %.2f [%.2f, %.2f]' % (label, v, np.exp(m.params[v]), lo, hi))

say('[10] 위험군 내부 은둔 (N=1,995)')
cols = ['risk_combo', 'life_sat', 'subj_health', 'phq9', 'social_trust', 'burnout', 'gender', 'age_grp']
s = d[d.isolated == 1][cols + ['grp', 'w']].dropna()
X = np.c_[np.ones(len(s)), s[cols].astype(float).values]
y = (s.grp == 2).astype(float).values
b = np.zeros(X.shape[1])
for _ in range(200):
    mu = expit(X @ b); W = mu*(1-mu)
    inv = np.linalg.inv((X*W[:, None]).T @ X)
    h = W*np.einsum('ij,jk,ik->i', X, inv, X)
    step = inv @ (X.T @ (y - mu + h*(0.5 - mu)))
    step /= max(1.0, np.abs(step).max())
    b += step
    if np.abs(step).max() < 1e-10: break
else:
    say('  경고: Firth 반복이 수렴하지 않음')
mu = expit(X @ b); W = mu*(1-mu)
se = np.sqrt(np.diag(np.linalg.inv((X*W[:, None]).T @ X)))
say('  Firth (비가중, Fisher 정보 표준오차)')
for i, v in enumerate(cols[:6], 1):
    say('   %s OR %.3f [%.3f, %.3f] p=%.4f' % (v, np.exp(b[i]), np.exp(b[i]-1.96*se[i]), np.exp(b[i]+1.96*se[i]), 2*norm.sf(abs(b[i]/se[i]))))
s = s.assign(severe=y, wn=s.w / s.w.sum() * len(s))
m = smf.glm('severe ~ ' + ' + '.join(cols), data=s, family=sm.families.Binomial(), freq_weights=s.wn).fit(cov_type='HC1')
say('  가중 로지스틱 (HC1, 소표본 보정 없음; 민감도 확인용)')
for v in cols[:6]:
    lo, hi = np.exp(m.conf_int().loc[v])
    say('   %s OR %.3f [%.3f, %.3f] p=%.4f' % (v, np.exp(m.params[v]), lo, hi, m.pvalues[v]))

say('[8][9] 조절효과 (가중)')
Z = ['life_sat', 'subj_health', 'burnout', 'phq9', 'social_trust']
t = d.copy()
for z in Z: t[z + '_c'] = t[z] - t[z].mean()
mods = {z: smf.glm('isolated ~ risk_combo * %s_c + gender + age_grp + C(region)' % z, data=t,
                   family=sm.families.Binomial(), freq_weights=t.w).fit(cov_type='HC1') for z in Z}
p = [mods[z].pvalues['risk_combo:%s_c' % z] for z in Z]
q = multipletests(p, method='fdr_bh')[1]
for z, pv, qv in zip(Z, p, q):
    say('  %s 상호작용 OR %.3f p=%.4f q=%.4f' % (z, np.exp(mods[z].params['risk_combo:%s_c' % z]), pv, qv))
for z in ['life_sat', 'subj_health']:
    for quant in [0.25, 0.5, 0.75]:
        val = t[z + '_c'].quantile(quant)
        pr = [mods[z].predict(t.assign(**{'risk_combo': k, z + '_c': val})).mean()*100 for k in range(5)]
        say('  %s 분위 %.2f 누적0~4 예측확률' % (z, quant), [round(float(x), 1) for x in pr])

os.makedirs(os.path.join(ROOT, 'outputs'), exist_ok=True)
open(os.path.join(ROOT, 'outputs', 'verify_weighted.txt'), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
