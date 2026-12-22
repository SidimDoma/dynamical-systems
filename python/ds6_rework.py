import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from phase_portrait import PhasePortrait
from pathlib import Path
out=Path(__file__).resolve().parents[1]/'images'
def portrait(name,f,lim,eq,extra=None):
 p=PhasePortrait(lambda t,z:f(*z)); ax=p.ax; p.fig.set_size_inches(6,5)
 x=np.linspace(*lim[0],140); y=np.linspace(*lim[1],140); X,Y=np.meshgrid(x,y); U,V=f(X,Y)
 ax.streamplot(x,y,U,V,density=1.5,color='.55',linewidth=.65,arrowsize=.85)
 for a,b,c in eq:p.plot_equilibrium((a,b),c)
 if extra:extra(ax)
 ax.set(xlim=lim[0],ylim=lim[1],xlabel='$x_1$',ylabel='$x_2$',aspect='equal'); ax.grid(alpha=.15); p.fig.savefig(out/(name+'.pdf'),bbox_inches='tight');plt.close(p.fig)
def saddle(ax):
 for s in [-1,1]:
  ax.plot([0,0],[0,2*s],color='green',lw=2);ax.plot([0,2*s],[0,0],color='red',lw=2)
  ax.annotate('',(0,.6*s),(0,1.3*s),arrowprops=dict(arrowstyle='->',color='green',lw=2));ax.annotate('',(1.3*s,0),(.6*s,0),arrowprops=dict(arrowstyle='->',color='red',lw=2))
 ax.text(.12,1.6,'$W^s$');ax.text(1.5,.12,'$W^u$')
portrait('ds6_saddle',lambda x,y:(x,-y),((-2,2),(-2,2)),[(0,0,False)],saddle)
def homo(ax):
 x=np.linspace(-.5,1,500); y=np.sqrt(np.maximum(0,(x-1)**2*(2*x+1)/3));ax.plot(x,y,'k',lw=1.8);ax.plot(x,-y,'k',lw=1.8)
 for s in [-1,1]:
  i=220; j=i+30*s;ax.annotate('',(x[j],s*y[j]),(x[i],s*y[i]),arrowprops=dict(arrowstyle='->',color='black',lw=1.6))
 # External branches of the same separatrix level V=1/3.
 x=np.linspace(1,1.8,500); y=(x-1)*np.sqrt((2*x+1)/3)
 for sign in (1,-1):
  ax.plot(x,sign*y,color='black',lw=1.8,zorder=4)
  i,j=(200,250) if sign==1 else (250,200)
  ax.annotate('',(x[j],sign*y[j]),(x[i],sign*y[i]),arrowprops=dict(arrowstyle='->',color='black',lw=1.6),zorder=5)
portrait('ds6_homo',lambda x,y:(y,x*x-x),((-.95,1.8),(-1.25,1.25)),[(0,0,True),(1,0,False)],homo)
portrait('task16_pp',lambda x,y:(x+y-x*(x*x+y*y),-2*x+y-y*(x*x+y*y)),((-2,2),(-2,2)),[(0,0,False)])
portrait('18plot',lambda x,y:(x-y-x*(x*x+y*y),x+y-y*(x*x+y*y)),((-2,2),(-2,2)),[(0,0,False)])
portrait('15plot',lambda x,y:(-x,y+x*x),((-2,2),(-2,2)),[(0,0,False)],lambda ax:ax.plot(np.linspace(-2,2,200),-np.linspace(-2,2,200)**2/3,'g',lw=2))
for kind in ['duffing','quadratic','vdp']:
 for mu in [-1,0,1]:
  if kind=='duffing': f=lambda x,y:(y,x-x**3-mu*y);eq=[(-1,0,mu>=0),(0,0,False),(1,0,mu>=0)];lim=((-2,2),(-2,2))
  elif kind=='quadratic':f=lambda x,y:(y,-mu*y*y-np.sin(x));eq=[(-np.pi,0,False),(0,0,True),(np.pi,0,False)];lim=((-4,4),(-3,3))
  else:f=lambda x,y:(y,mu*(1-x*x)*y-x);eq=[(0,0,mu<=0)];lim=((-3,3),(-4,4))
  def extra(ax):
   if kind!='duffing':return
   for stable in [True,False]:
    l=(-mu+(-1 if stable else 1)*np.sqrt(mu*mu+4))/2;v=np.array([1,l]);v/=np.linalg.norm(v)
    for s in [-1,1]:
     def stop(t,z):return 5-np.linalg.norm(z)
     stop.terminal=True
     q=solve_ivp(lambda t,z:f(*z),(0,-20 if stable else 20),s*1e-5*v,events=stop,max_step=.025,rtol=1e-9,atol=1e-11);ax.plot(*q.y,color='green' if stable else 'red',lw=1.6)
  portrait(f'ds6_{kind}_{mu}',f,lim,eq,extra)
# Vector redraw of the two schematic connections from slide 14.
fig,axs=plt.subplots(1,2,figsize=(9,3.2))
def curve(ax,pts,label=None):
 from matplotlib.path import Path
 from matplotlib.patches import PathPatch
 p=Path(pts,[Path.MOVETO]+[Path.CURVE4]*3);ax.add_patch(PathPatch(p,fill=False,color='black',lw=1.6));a=np.array(pts);t=.53;pos=lambda t:(1-t)**3*a[0]+3*t*(1-t)**2*a[1]+3*t*t*(1-t)*a[2]+t**3*a[3];ax.annotate('',pos(t+.045),pos(t-.045),arrowprops=dict(arrowstyle='-|>',color='black',lw=1.3))
a=axs[0];curve(a,[(-1,0),(-.4,.85),(.4,.85),(1,0)]);a.scatter([-1,1],[0,0],c='red',zorder=5);a.text(-1,-.22,'$p_1$');a.text(1,-.22,'$p_2$');a.text(-.95,.7,'$W^u(p_1)$');a.text(.55,.7,'$W^s(p_2)$')
for x in [-1,1]:
 for dx,dy,rev in [(-.38,.38,True),(.38,-.38,True),(-.38,-.38,False)]:
  if x==1:rev=not rev
  p=(x,0);q=(x+dx,dy);a.annotate('',p if rev else q,q if rev else p,arrowprops=dict(arrowstyle='->',color='black'))
a=axs[1];curve(a,[(-.9,0),(.1,1.35),(1.6,.8),(1.1,0)]);curve(a,[(1.1,0),(1.6,-.8),(.1,-1.35),(-.9,0)]);a.scatter([-.9],[0],c='red',zorder=5);a.text(-1,-.22,'$p$');a.text(.05,.7,'$W^u(p)$');a.text(.05,-.75,'$W^s(p)$');a.annotate('',(-.9,0),(-1.25,.5),arrowprops=dict(arrowstyle='->'));a.annotate('',(-1.25,-.5),(-.9,0),arrowprops=dict(arrowstyle='->'))
for a in axs:a.set(xlim=(-1.55,1.65),ylim=(-1.1,1.1),aspect='equal');a.axis('off')
fig.savefig(out/'ds6_connections.pdf',bbox_inches='tight')
