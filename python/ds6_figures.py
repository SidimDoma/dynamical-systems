import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from pathlib import Path
out=Path(__file__).resolve().parents[1]/'images'
def save(n):
 plt.tight_layout(); plt.savefig(out/f'ds6_{n}.pdf',bbox_inches='tight'); plt.close()
def phase(n,f,lim,eq=(),extra=None):
 x=np.linspace(*lim[0],100); y=np.linspace(*lim[1],100); X,Y=np.meshgrid(x,y); U,V=f(X,Y); plt.figure(figsize=(5,4)); plt.streamplot(x,y,U,V,density=1.1,color='#35649a',linewidth=.75,arrowsize=.9); plt.xlabel('$x_1$');plt.ylabel('$x_2$');plt.xlim(lim[0]);plt.ylim(lim[1]);
 for a,b,c in eq: plt.scatter(a,b,c=c,s=24,zorder=5)
 if extra: extra()
 save(n)
phase('cycle',lambda x,y:(-y+x*(1-x*x-y*y),x+y*(1-x*x-y*y)),((-2,2),(-2,2)),[(0,0,'red')],lambda:plt.plot(np.cos(np.linspace(0,2*np.pi,400)),np.sin(np.linspace(0,2*np.pi,400)),color='green'))
phase('saddle',lambda x,y:(x,-y),((-2,2),(-2,2)),[(0,0,'red')])
phase('homo',lambda x,y:(y,x*x-x),((-.75,2),(-1.5,1.5)),[(0,0,'green'),(1,0,'red')])
phase('competition',lambda x,y:(x*(1-x*x-2*y*y),y*(1-y*y-2*x*x)),((-1.5,1.5),(-1.5,1.5)),[(0,0,'red')]+[(a,b,'green') for a,b in [(1,0),(-1,0),(0,1),(0,-1)]]+[(a/np.sqrt(3),b/np.sqrt(3),'red') for a in [-1,1] for b in [-1,1]])
phase('pendphase',lambda x,y:(y,-.5*y-np.sin(x)),((-4,4),(-5,5)),[(0,0,'green'),(-np.pi,0,'red'),(np.pi,0,'red')])
plt.figure(figsize=(4,4)); t=np.linspace(0,2*np.pi,400);plt.plot(np.cos(t),np.sin(t),color='black');plt.scatter([0,0],[1,-1],c=['green','red']);
for a in [0,np.pi]:
 d=.25*np.sign(np.cos(a));plt.annotate('',(np.cos(a+d),np.sin(a+d)),(np.cos(a),np.sin(a)),arrowprops={'arrowstyle':'->'})
plt.axis('equal');plt.axis('off');save('circle')
plt.figure(figsize=(3,4));plt.plot([0,0],[0,-2.5],'k--');plt.plot([0,1.2],[0,-2.1],'k-');plt.scatter([1.2],[-2.1],s=100,c='black');plt.text(1.25,-2.2,'$m$');plt.text(.65,-.9,'$\\ell$');t=np.linspace(-np.pi/2,-np.pi/3,60);plt.plot(.8*np.cos(t),.8*np.sin(t),'k');plt.text(.15,-1,'$\\theta$');plt.axis('equal');plt.axis('off');save('pendulum')
fig,axs=plt.subplots(1,2,figsize=(7,3));t=np.linspace(0,np.pi,200);axs[0].plot(-np.cos(t),.7*np.sin(t),'k');axs[0].scatter([-1,1],[0,0],c='red');axs[0].annotate('',(.1,.7),(-.2,.69),arrowprops={'arrowstyle':'->'});axs[1].plot(1-np.cos(2*t),np.sin(2*t)*np.sin(t),'k');axs[1].scatter([0],[0],c='red');axs[1].annotate('',(1.9,-.3),(2,0),arrowprops={'arrowstyle':'->'});
for ax in axs: ax.set_aspect('equal');ax.set_xlabel('$x_1$');ax.set_ylabel('$x_2$')
save('connections')
fig=plt.figure(figsize=(5,4));ax=fig.add_subplot(projection='3d');t=np.linspace(0,2*np.pi,100);z=np.linspace(-2,2,20);T,Z=np.meshgrid(t,z);ax.plot_wireframe(np.cos(T),np.sin(T),Z,color='gray',alpha=.3,rstride=3,cstride=12);ax.plot(np.cos(t),np.sin(t),0*t,color='green');
for sign in [-1,1]:
 t=np.linspace(0,7,300);ax.plot(np.cos(t),np.sin(t),sign*.06*np.exp(.5*t),color='blue')
ax.set(xlabel='$x_1$',ylabel='$x_2$',zlabel='$x_3$');save('manifold')
fig=plt.figure(figsize=(5,4));ax=fig.add_subplot(projection='3d');q=solve_ivp(lambda t,p:(10*(p[1]-p[0]),p[0]*(28-p[2])-p[1],p[0]*p[1]-8*p[2]/3),(0,45),(1,1,1),max_step=.015);ax.plot(*q.y,color='blue',lw=.45);u,v=np.meshgrid(np.linspace(0,2*np.pi,35),np.linspace(0,np.pi,18));R=np.sqrt((38**2*8/3/2+1));rad=R+38;ax.plot_wireframe(rad*np.cos(u)*np.sin(v),rad*np.sin(u)*np.sin(v),38+rad*np.cos(v),color='gray',alpha=.2);ax.set(xlabel='$x_1$',ylabel='$x_2$',zlabel='$x_3$');save('lorenz')
phase('task17',lambda x,y:(x+y-x**3,-x+y-y**3),((-2,2),(-2,2)),[(0,0,'red')])
phase('task141',lambda x,y:(x-x**3,-y),((-2,2),(-2,2)),[(-1,0,'green'),(1,0,'green'),(0,0,'red')])
fig=plt.figure(figsize=(5,4)); ax=fig.add_subplot(projection='3d'); tt=np.linspace(0,1.1,250)
for p in [(18,-12,1),(18.1,-12,1),(17.9,-12,1),(0,0,1)]:
 q=solve_ivp(lambda t,p:(-p[0]+p[2]*(p[0]+p[1]*p[2])**2,-p[1]-(p[0]+p[1]*p[2])**2,-p[2]),(0,1.1),p,max_step=.005); ax.plot(*q.y); j=len(q.t)//2; ax.quiver(*q.y[:,j],*(q.y[:,j+1]-q.y[:,j])*8,color='black',arrow_length_ratio=.4)
ax.scatter(0,0,0,c='green');ax.set(xlabel='$x_1$',ylabel='$x_2$',zlabel='$x_3$');save('marcus')
