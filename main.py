import json,math,os
from statistics import median as M
e=math.exp
W="insufficient_data";V="no_change"
def S(t,v):
 n=len(t)
 if n<4:return W,None
 x=[math.log(z)for z in v];y=sorted(x);k=max(range(n-1),key=lambda i:y[i+1]-y[i])
 a=[*range(n)]
 if y[k+1]-y[k]>=.69 and k+1>=2 and n-k-1>=5:
  h=(y[k]+y[k+1])/2;l=[i for i in range(n)if x[i]<h];u=[i for i in range(n)if x[i]>=h]
  if not(l[-1]<u[0]and t[u[-1]]-t[u[0]]>=14 and len(l)>=6 and t[l[-1]]-t[l[0]]>=10):a=u
 A=[x[i]for i in a];T=[t[i]for i in a];m=len(A);P=T[-1]-T[0]
 if m<15 or P<14:return W,None
 h=max(3,m//300);L=[M(A[i:i+h])for i in range(0,m,h)];C=[T[i]for i in range(0,m,h)];b=len(L)
 if b<4:return V,None
 s=M([abs(L[i+1]-L[i])for i in range(b-1)]);r=max(.15,3.7*s)
 p=L.index(max(L))
 if 0<p<b-1:
  B=M(L[:p-1]+L[p+2:]);c=min(.4,max(.25,3.7*s))
  if L[p]-B>c and M(L[-2:])-B<(L[p]-B)/2 and L[p-1]+L[p+1]>L[p]+B:
   q=[T[i]for i in range(m)if A[i]>B+c and abs(T[i]-C[p])<16]
   if len(q)>2 and q[-1]-q[0]>=1:return"spike_recovery",q[0]
 si=max(range(2,b-1),key=lambda i:abs(M(L[i:])-M(L[:i])))
 base=M(L[:si]);dr=M(L[si:])-base
 if dr<r:return V,None
 dep=next((i for i in range(b-1)if L[i]-base>r and M(L[i+1:i+4])-base>.8*r),si)
 dt=C[dep]
 q=[T[i]for i in range(m)if T[i]>=dt and A[i]>base+r]
 if 2<=len(q)<=5 and T[-1]-q[0]<7:return W,None
 gn=L[-1]-L[dep]
 if gn>.2 and gn/max(1,C[-1]-dt)>.005 or P>200 and gn>max(.35,5.5*s):
  D=e(L[dep]);sl=(e(L[dep+2])-D)/(C[dep+2]-C[dep]);o=dt-(D-e(base))/sl if sl>0 else dt
  return"sustained_rise",o
 ha=base+.5*dr;on=next((T[i]for i in range(m)if T[i]>=dt and M(A[i:i+3])>ha),dt)
 return"step_stable",on
G=os.getenv;I=G("MAKEFUN_INPUT_DIR","/input");O=G("MAKEFUN_OUTPUT_DIR","/output");os.makedirs(O,exist_ok=1)
for f in os.listdir(I):
 if f.endswith(".in"):
  d=json.load(open(I+"/"+f));a,b=S(*d.values())
  json.dump({"label":a,"onset_time":b},open(O+"/"+f[:-3]+".out","w"))
