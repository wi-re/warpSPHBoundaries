"""Ordinary analytic compact edge integrals, collected before scalar evaluation.

FP32 uses the same elementary power/log integrals as the analytic reference.
Exact rational collection and shifted Horner forms avoid repeatedly adding
expanded alternating profile coefficients. There are no quadrature samples.
"""
from fractions import Fraction as F
from math import comb
import re
from ..fluxbridge import _solid_code


def _shift(poly):
    """Coefficients in z=1-x, using exact construction arithmetic."""
    out={}
    for n,c in poly.items():
        for j in range(n+1):out[j]=out.get(j,F(0))+c*comb(n,j)*(-1)**j
    return {n:c for n,c in out.items() if c}


def _horner(poly,x):
    if not poly:return 'T(0)'
    value=_solid_code.literal(poly.get(max(poly),0))
    for n in range(max(poly)-1,-1,-1):
        value='fmaf('+value+','+x+','+_solid_code.literal(poly.get(n,0))+')'
    return value


def _radial(poly,x='c2'):
    return '('+x+'<T(.5)?'+_horner(poly,x)+':'+_horner(_shift(poly),'(T(1)-'+x+')')+')'


def _primitive(profile):
    # int r^n ds = s Q_n(r,c2) + C_n(c2) int 1/r ds.
    # Q_n = [r^n+n*c2*Q_(n-2)]/(n+1), C_n=n*c2*C_(n-2)/(n+1).
    Q={-1:{},0:{(0,0):F(1)}};C={-1:{0:F(1)},0:{}}
    for n in range(1,max(profile)+1):
        Q[n]={(n,0):F(1,n+1)};C[n]={}
        for (r,k),v in Q[n-2].items():Q[n][r,k+1]=Q[n].get((r,k+1),0)+F(n,n+1)*v
        for k,v in C[n-2].items():C[n][k+1]=F(n,n+1)*v
    q={};c={}
    for n,v in profile.items():
        for key,t in Q[n].items():q[key]=q.get(key,0)+v*t
        for k,t in C[n].items():c[k]=c.get(k,0)+v*t
    return {k:v for k,v in q.items() if v},{k:v for k,v in c.items() if v}


def _endpoint(q,r):
    def collect(shift):
        terms={}
        for (n,k),v in q.items():
            for j in range(n+1) if shift else (n,):
                terms.setdefault(j,{})[k]=terms.setdefault(j,{}).get(k,0)+v*(comb(n,j)*(-1)**j if shift else 1)
        value=_radial(terms.get(max(terms),{})) if terms else 'T(0)'
        for n in range(max(terms)-1,-1,-1) if terms else ():
            value='fmaf('+value+','+('(T(1)-'+r+')' if shift else r)+','+_radial(terms.get(n,{}))+')'
        return value
    return '('+r+'<T(.5)?'+collect(False)+':'+collect(True)+')'



def _cap_primitive(q,c,argument,radius,tail):
    # Exact rewrite in t=s/r, v=t*t and z=1-r:
    # s*Q + C*atanh(t) = t*H(r,v) + C*R_K(t).
    # R_K is the remainder of the elementary logarithm, not an integral rule.
    K=max((n for n,k in q),default=0)//2+2
    h={}
    def add(n,j,v):h[n,j]=h.get((n,j),F(0))+v
    for (n,k),a in q.items():
        for j in range(k+1):add(n+2*k+1,j,a*comb(k,j)*(-1)**j)
    for k,a in c.items():
        for i in range(k+1):
            for j in range(K):add(2*k,i+j,a*comb(k,i)*(-1)**i/F(2*j+1))
    by_v={}
    for (n,j),a in h.items():
        if a:by_v.setdefault(j,{})[n]=a
    H='T(0)'
    for j in range(max(by_v,default=0),-1,-1):
        H='fmaf('+H+',v,'+_horner(_shift(by_v.get(j,{})),'z')+')'
    return ('([&](T s,T r){T t=s/r,v=t*t,z=T(1)-r;'
            'return fmaf('+_radial(c)+','+tail+'['+str(K)+'],t*('+H+'));})('+argument+','+radius+')')


def polygon_source(kernel,bundle,precision,derivatives=False,activity=False,cover_mode='area'):
    code=_solid_code.triangle(kernel,bundle,precision,compact_edge=True,derivatives=derivatives,activity=activity,cover_mode=cover_mode)
    if precision=='float64':return code.replace('FB_RAW_LAPLACIAN','lap')
    phi=_solid_code.polynomial(kernel);aux=_solid_code.auxiliary(phi)
    helpers='''auto phi_at=[](T r){T z=r<T(1)?T(1)-r:T(0),z2=z*z;return PROFILE;};
auto lap_at=[](T r){T z=r<T(1)?T(1)-r:T(0),z2=z*z;return LAP;};
auto ell_at=[](T r){T z=r<T(1)?T(1)-r:T(0),z2=z*z;return ELL;};
'''
    if kernel=='w2':
        profile='z2*z2*(T(1)+T(4)*r)';lap='-T(20)*z2*z';ell='-z2*z2*z*(T(1)-T(1.5)*z+T(4)/T(7)*z2)'
    else:
        profile='z2*z2*z2*(T(1)+T(6)*r+T(35)/T(3)*r*r)';lap='-T(56)/T(3)*z2*z2*z*(T(1)+T(5)*r)';ell='-z2*z2*z2*z*(T(8)/T(3)-T(6)*z+T(41)/T(9)*z2-T(7)/T(6)*z2*z)'
    helpers=helpers.replace('PROFILE',profile).replace('LAP',lap).replace('ELL',ell)
    code=code.replace('T ih=T(1)/h,m0=0;',helpers+'T ih=T(1)/h,m0=0;')
    profiles={'E':phi,'F':{n:c/F(n+2) for n,c in phi.items()}}
    for name in re.findall(r'T E_(\w+)=0;',code):
        if name=='dlap':p={n-2:n*c for n,c in aux['lap'].items() if n}
        elif name=='hlap':p={n:n*c for n,c in aux['lap'].items() if n}
        elif name=='mh':p={n+2:c for n,c in phi.items()}
        elif name=='invq':p={-1:F(1)}
        else:p=aux[name]
        profiles['E_'+name]=p
    integrals='''if(inside){T inverse=0;
 if(c2>T(0)){T c=sqrtf(c2);
 if(l>=T(0))inverse=log_one_plus(((u-l)+(u-l)*(u+l)/(ru+rl))/(l+rl));
 else if(u<=T(0))inverse=log_one_plus(((u-l)-(u-l)*(u+l)/(ru+rl))/(-u+ru));
 else inverse=log_one_plus((u+u*u/(ru+c))/c)+log_one_plus((-l+l*l/(rl+c))/c);
 }
'''
    # The largest supported primitive has degree ten. Fix the common remainder
    # order across all bundles so shared channels have identical rounding.
    Kmax=7
    short=_horner({j:F(1,2*(Kmax+j)+1) for j in range(40)},'v')
    long=_horner({j:F(1,2*(Kmax+j)+1) for j in range(192)},'v')
    integrals+='T cap_l['+str(Kmax+1)+'],cap_u['+str(Kmax+1)+'];'
    integrals+='bool cl=rl>=T(.5)&&fabsf(l)<=T(.95)*rl,cu=ru>=T(.5)&&fabsf(u)<=T(.95)*ru;'
    integrals+='auto log_remainders=[](T s,T r,T* out){T t=s/r,v=t*t,powers['+str(Kmax+1)+'];powers[0]=t;'
    integrals+='for(int k=1;k<='+str(Kmax)+';++k)powers[k]=powers[k-1]*v;'
    integrals+='out['+str(Kmax)+']=powers['+str(Kmax)+']*(v<T(.5625)?'+short+':'+long+');'
    integrals+='for(int k='+str(Kmax-1)+';k>=0;--k)out[k]=fmaf(powers[k],T(1)/T(2*k+1),out[k+1]);};'
    integrals+='if(cl)log_remainders(l,rl,cap_l);if(cu)log_remainders(u,ru,cap_u);\n'
    for name,p in profiles.items():
        q,c=_primitive(p)
        integrals+='{{T ql='+_endpoint(q,'rl')+',qu='+_endpoint(q,'ru')+',a='+_radial(c)+';'
        integrals+='if((cl||cu)&&c2>T(0)){T c=sqrtf(c2);T pl=cl?'+_cap_primitive(q,c,'l','rl','cap_l')+':fmaf(a,asinhf(l/c),l*ql);'
        integrals+='T pu=cu?'+_cap_primitive(q,c,'u','ru','cap_u')+':fmaf(a,asinhf(u/c),u*qu);'+name+'=pu-pl;}'
        integrals+='else '+name+'=fmaf(a,inverse,fmaf(u,qu,-l*ql));}}\n'
    integrals+='B=ell_at(ru)-ell_at(rl);\n}\n'
    start=code.index(' if(inside){\n  if(c2==T(0)){');end=code.index('if(w!=T(0) && inside){',start)
    code=code[:start]+integrals+code[end:]
    A1=sum(c/F(n+2) for n,c in phi.items())
    code=code.replace('m0+=w*(F-(unsplit?T(0):'+_solid_code.literal(A1)+')*angle(l,u,b));',
                      'm0+=w*F-(unsplit?T(0):'+_solid_code.literal(A1)+')*(w>T(0)?T(1):T(-1))*atan2f(b*(u-l),b*b+l*u);')
    code=re.sub(r'T fl=.*?,fu=.*?;','T fl=phi_at(rl),fu=phi_at(ru);',code)
    code=re.sub(r'if\(inside\)\{T delta=.*?;','if(inside){T delta=lap_at(ru)-lap_at(rl);',code)
    return code.replace('FB_RAW_LAPLACIAN','lap')
