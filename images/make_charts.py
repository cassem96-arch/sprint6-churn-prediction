# Rebuilds images/churn_by_tenure.png (from ecommerce_churn.csv) and images/model_comparison.png
# (test-set metrics copied from the executed churn_prediction.ipynb outputs).
# Run from the repo root: python images/make_charts.py
import pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
df=pd.read_csv('ecommerce_churn.csv')
le=df[df.Tenure<=1].Churn; gt=df[df.Tenure>1].Churn
print('tenure<=1',len(le),round(le.mean()*100,2),'>1',len(gt),round(gt.mean()*100,2))
print(df.groupby('Complain').Churn.agg(['count','mean']).round(4))
# Chart 1: churn by tenure bucket (real data)
fig,ax=plt.subplots(figsize=(7,4))
vals=[le.mean()*100, gt.mean()*100]
b=ax.bar(['Tenure <= 1 month\n(n=%d)'%len(le),'Tenure > 1 month\n(n=%d)'%len(gt)],vals,color=['#DD8452','#4C72B0'])
for r,v in zip(b,vals): ax.text(r.get_x()+r.get_width()/2,v+1,'%.2f%%'%v,ha='center',fontweight='bold')
ax.set_ylim(0,100); ax.set_ylabel('Churn rate (%)'); ax.set_title('Churn rate by tenure (ecommerce_churn.csv)')
ax.spines[['top','right']].set_visible(False); fig.tight_layout(); fig.savefig('images/churn_by_tenure.png',dpi=130)
# Chart 2: test-set model comparison (values from executed notebook output)
import numpy as np
m=['Accuracy','Precision','Recall']; lr=[0.8053,0.7944,0.8500]; dt=[0.7974,0.7860,0.8450]
x=np.arange(3); fig,ax=plt.subplots(figsize=(7,4))
b1=ax.bar(x-0.2,lr,0.4,label='Logistic Regression',color='#4C72B0'); b2=ax.bar(x+0.2,dt,0.4,label='Decision Tree (max_depth=4)',color='#55A868')
for bars in (b1,b2):
  for r in bars: ax.text(r.get_x()+r.get_width()/2,r.get_height()+0.005,'%.4f'%r.get_height(),ha='center',fontsize=8)
ax.set_xticks(x,m); ax.set_ylim(0.7,0.9); ax.set_title('Test-set metrics (n = 380)'); ax.legend(loc='upper left',fontsize=8)
ax.spines[['top','right']].set_visible(False); fig.tight_layout(); fig.savefig('images/model_comparison.png',dpi=130)
