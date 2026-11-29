"""On-demand flat-wall Morris force contractions in ordinary selected precision.

Only G = integral(K*y_n)/d and H = integral(K*(y_n*y_n+d*y_n))/2
are needed. The zeroth moment cancels before evaluation. Polynomial division
leaves two regularized radial terms. Their antiderivatives use an elementary
part and a bounded, range-reduced dilogarithm, outside the finite polynomial
contraction. No sampled integration, tables or retained integration state.
"""
from functools import lru_cache
from types import SimpleNamespace
import warp as wp


@lru_cache(None)
def functions(precision, power):
    real=getattr(wp,precision)
    vec=wp.vec2 if precision=='float32' else wp.vec2d
    source=_source(precision,power)

    @wp.func_native(source)
    def contractions(distance:real,support:real,normalization:real)->vec: ...

    return SimpleNamespace(real=real,vec=vec,contractions=contractions)


def _source(precision,power):
    if precision not in ('float32','float64') or power not in (4,6,8):
        raise ValueError('flat Morris correction requires ordinary FP32/FP64 and W2/W4/W6')
    # Bernoulli coefficients B_(2n)/(2n+1)! in the analytic expansion
    # Li2(1-exp(-w)) = w-w^2/4 + w^3 P(w^2). These are elementary-function
    # formula constants, not prepared kernel/geometry/field data.
    coefficients=('1./36.','-1./3600.','1./211680.','-1./10886400.',
                  '1./526901760.','-691./16999766784000.',
                  '1./1120863744000.','-3617./181400588328960000.',
                  '43867./97072790126247936000.','-174611./16860010916664115200000.',
                  '77683./324325300906011525120000.','-236364091./42345603418293591736320000000.')
    # Literal arithmetic is performed as T throughout, including on the CPU.
    def literal(expression):
        return '/'.join('T('+x+')' for x in expression.split('/'))
    selected=coefficients[:6 if precision=='float32' else 12]
    horner='C poly('+literal(selected[-1])+',T(0));\n'
    for coefficient in reversed(selected[:-1]):
        horner+='poly=mul(poly,w2)+C('+literal(coefficient)+',T(0));\n'
    source=r'''
using T=@SCALAR@;
using C=wp::vec_t<2,T>;
constexpr int M=@POWER@;
C answer(T(0));
T d=distance/support;
if(d>=T(1))return answer;
if(d<=T(0)||!wp::isfinite(d))return C(T(NAN));
auto fma=[](T a,T b,T c){return @FMA@(a,b,c);};
// Evaluate the small solid cap without subtracting complete antiderivatives.
if(d>=T(.6)){
    T x=(T(1)-d)*(T(1)+d);
    @CAP@
    T leading=wp::sqrt(x);for(int j=0;j<M;++j)leading*=x;
    answer[0]=-normalization*leading*g/(support*support);
    answer[1]=normalization*leading*x*h;
    return answer;
}
auto mul=[&](C a,C b){return C(fma(a[0],b[0],-a[1]*b[1]),fma(a[0],b[1],a[1]*b[0]));};
auto clog=[&](C z){return C(T(.5)*wp::log(fma(z[0],z[0],z[1]*z[1])),wp::atan2(z[1],z[0]));};
auto li2=[&](C z){
    // Reflection keeps |w| < 1.9 < 2*pi for every argument used below.
    // Six/twelve Horner stages suffice in FP32/FP64; no iteration per
    // polynomial coefficient and no slowly converging unit-circle series.
    bool reflected=z[0]>T(.5);
    C v=reflected?C(T(1)-z[0],-z[1]):z;
    C w=-clog(C(T(1)-v[0],-v[1])),w2=mul(w,w);
    @HORNER@
    C value=w-T(.25)*w2+mul(mul(w,w2),poly);
    if(reflected)value=C(T(1.644934066848226436472415166646),T(0))-mul(clog(z),clog(C(T(1)-z[0],-z[1])))-value;
    return value;
};
T a=T(.05),a2=T(.0025),d2=d*d,u=wp::sqrt((T(1)-d)*(T(1)+d));
T b=wp::sqrt(d2+a2),theta=wp::atan2(u,d),ch=wp::log((T(1)+u)/d);
// Collected elementary antiderivatives of the finite radial polynomial.
// Exact coefficient algebra was simplified symbolically; these scalar Horner
// formulas avoid independently subtracting large expanded radial integrals.
T A,B,j1u,j1ch,j2t,j2u,j2ch;
if constexpr(M==4){
A=T(-0.1498750000000000000000);
B=T(0.04962500000000000000000);
j1u=fma(fma(T(6.750000000000000000000),d2,T(2.289583333333333333333)),d2,T(-0.2958333333333333333333));
j1ch=fma(fma(fma(T(-1.250000000000000000000),d2,T(-7.493750000000000000000)),d2,T(0)),d2,T(0));
j2t=T(-0.1153571428571428571429);
j2u=fma(fma(T(-2.309523809523809523810),d2,T(-1.406071428571428571429)),d2,T(0.4763095238095238095238));
j2ch=fma(fma(fma(T(0.3571428571428571428571),d2,T(2.997500000000000000000)),d2,T(0)),d2,T(0));
}
else if constexpr(M==6){
A=T(-0.004659666666666666666667);
B=T(0.04840354531250000000000);
j1u=fma(fma(fma(fma(T(-4.740740740740740740741),d2,T(-48.85259259259259259259)),d2,T(-12.55896666666666666667)),d2,T(2.617080115740740740741)),d2,T(-0.3284634490740740740741));
j1ch=fma(fma(fma(fma(T(17.50000000000000000000),d2,T(46.59666666666666666667)),d2,T(-0.2329833333333333333333)),d2,T(0)),d2,T(0));
j2t=T(-0.1310950868055555555556);
j2u=fma(fma(fma(fma(T(0.9481481481481481481481),d2,T(12.58074074074074074074)),d2,T(4.798544444444444444444)),d2,T(-1.613141168981481481481)),d2,T(0.5258318113425925925926));
j2ch=fma(fma(fma(fma(T(-3.888888888888888888889),d2,T(-13.31333333333333333333)),d2,T(0.09319333333333333333333)),d2,T(0)),d2,T(0));
}
else if constexpr(M==8){
A=T(-0.0001152525343750000000000);
B=T(0.05669295178808593750000);
j1u=fma(fma(fma(fma(fma(T(78.11458333333333333333),d2,T(333.6682291666666666667)),d2,T(68.49580572916666666667)),d2,T(-15.46128676041666666667)),d2,T(2.919862101276041666667)),d2,T(-0.3079328495572916666667));
j1ch=fma(fma(fma(fma(fma(fma(T(-7.218750000000000000000),d2,T(-173.2259375000000000000)),d2,T(-288.1313359375000000000)),d2,T(1.152525343750000000000)),d2,T(-0.005762626718750000000000)),d2,T(0)),d2,T(0));
j2t=T(-0.1153414360898819062882);
j2u=fma(fma(fma(fma(fma(T(-13.11164529914529914530),d2,T(-68.68310149572649572650)),d2,T(-18.97903154380341880342)),d2,T(5.898376187983312983313)),d2,T(-1.818180458539087937525)),d2,T(0.5005242630247014270452));
j2ch=fma(fma(fma(fma(fma(fma(T(1.110576923076923076923),d2,T(31.49562500000000000000)),d2,T(64.02918576388888888889)),d2,T(-0.3292929553571428571429)),d2,T(0.002305050687500000000000)),d2,T(0)),d2,T(0));
}
T j1=fma(j1u,u,j1ch*ch),j2=fma(j2u,u,j2ch*ch)*d+j2t*theta;
T firstB=u-b*wp::atan2(u,b);
T x=a*u/b;
// b^2 - (a*u)^2 = d^2*(1+a^2). Near the wall, forming 1-x
// rounds the denominator to zero even when the edge distance is positive.
T log_ratio=x<=T(.5)?wp::log((T(1)+x)/(T(1)-x))
                    :T(2)*wp::log((b+a*u)/(d*wp::sqrt(T(1)+a2)));
T firstA=T(.5)*(u-d2*ch)-a2*ch+T(.5)*a*b*log_ratio;
T t=a/(b+d);
C z(T(1)-T(2)*d2,-T(2)*d*u);
T radialB=theta*wp::log(wp::sqrt(T(1)+a2)/(b+d))+T(.5)*(li2(t*t*z)[1]-li2(z)[1]);
T radialA=(-theta*wp::atan2(a,T(1))+(li2(C(t*u,-t*d))-li2(C(-t*u,-t*d)))[0])/a;
T secondB=T(.5)*(theta-d*u)-a2*radialB-d*firstB;
T secondA=(theta-T(.5)*d*(u+d2*ch))/T(3)-a2*(theta-d*ch)+a2*a2*radialA-d*firstA;
j1=fma(A,firstA,fma(B,firstB,j1));j2=fma(A,secondA,fma(B,secondB,j2));
answer[0]=-T(2)*normalization*j1/(d*support*support);
answer[1]=T(.5)*normalization*j2;
return answer;
'''
    return source.replace('@SCALAR@','float' if precision=='float32' else 'double').replace('@POWER@',str(power)).replace('@FMA@','::fmaf' if precision=='float32' else '::fma').replace('@HORNER@',horner).replace('@CAP@',_cap_source(precision,power))


def _cap_source(precision,power):
    """Short rational charts of the two analytic cap functions for d/h >= .6.

    x=1-(d/h)^2. If m=M-1 and f(t)=t^m sum(c_n t^n) is
    K(sqrt(1-t))/normalization (in unit support), define
    a_n=c_n B(n+m+1,3/2), D_n=sum_k a_k binom(2n-2k,n-k)/4^(n-k).
    G=-x^(m+3/2) sum(D_n x^n)/h^2;
    H=x^(m+5/2) sum(D_n/(4n+4m+10) x^n).
    These [6/6] and [10/10] (W4 H: [12/12]) Pade formulas use exact analytic Taylor data,
    with no runtime series, sampled coefficients or physical preparation.
    The powers keep the vanishing support tail factored in both precisions.
    """
    if precision=='float32' and power==4:
        return r'''
T g=fma(fma(fma(fma(fma(fma(T(-0.000014979199329924087825078),x,T(-0.00059450413915956603734475)),x,T(0.035528292079920476063018)),x,T(-0.16673606385047389680322)),x,T(0.068585541074091607449993)),x,T(0.31181675269549778403002)),x,T(-0.25333491667656256184934))/fma(fma(fma(fma(fma(fma(T(-0.01808734468839857451268),x,T(0.23563375461275125122387)),x,T(-0.86639019913245149758929)),x,T(0.77995953975117660209043)),x,T(1.1439510404314309769477)),x,T(-2.2744888076534798034983)),x,T(1.0));
T h=fma(fma(fma(fma(fma(fma(T(2.3369149886873064163124e-7),x,T(0.000012671970725170199023761)),x,T(-0.0011428236168716054920314)),x,T(0.0099198291417961963842956)),x,T(-0.027169869571144941061855)),x,T(0.029866800385655308620908)),x,T(-0.011515223485298298265879))/fma(fma(fma(fma(fma(fma(T(0.0078793486757889239273845),x,T(-0.15762398244778516847224)),x,T(1.0505668762984605607067)),x,T(-3.1501711942651886408455)),x,T(4.7264177347363177335857)),x,T(-3.4767603720052727176943)),x,T(1.0));
'''
    if precision=='float32' and power==6:
        return r'''
T g=fma(fma(fma(fma(fma(fma(T(-0.0000010429292944669958053314),x,T(-0.000052178814443580305086586)),x,T(-0.0053647893941177421227729)),x,T(0.077739437108389218391877)),x,T(-0.30674662792962077505119)),x,T(0.43150253026853078451773)),x,T(-0.19841615851590913935054))/fma(fma(fma(fma(fma(fma(T(0.0066254399948364322658106),x,T(-0.12618464066222414359018)),x,T(0.85790328405181634490381)),x,T(-2.7179585898041596259326)),x,T(4.3191955632530744622425)),x,T(-3.339406481724159507873)),x,T(1.0));
T h=fma(fma(fma(fma(fma(fma(T(-3.3908070968935661264353e-8),x,T(-0.0000096896523481246662269607)),x,T(-0.001536565062212246917509)),x,T(0.011714492424704546542691)),x,T(-0.02614047552317206422882)),x,T(0.022640683125011301954251)),x,T(-0.0066138719505303046450179))/fma(fma(fma(fma(fma(fma(T(0.04016194867283160812405),x,T(-0.55466788173335047871488)),x,T(2.7559456799318896928412)),x,T(-6.4365840966227500027123)),x,T(7.645181185457431238267)),x,T(-4.4508630509743286264938)),x,T(1.0));
'''
    if precision=='float32' and power==8:
        return r'''
T g=fma(fma(fma(fma(fma(fma(T(-1.7540309213286852699073e-7),x,T(-0.000014128917642554602309494)),x,T(-0.00083631152715789240037396)),x,T(0.047402516031345596979736)),x,T(-0.22332805500190193939143)),x,T(0.3299194795934578715521)),x,T(-0.154064311318235331731))/fma(fma(fma(fma(fma(fma(T(0.0061154286129969112787883),x,T(-0.13997117101478417762798)),x,T(0.96430371188031723573244)),x,T(-2.973726277004501222374)),x,T(4.5722216809852733584317)),x,T(-3.4288136760452951166551)),x,T(1.0));
T h=fma(fma(fma(fma(fma(fma(T(-4.8518001960946703412876e-8),x,T(-0.0000016436407621073040342004)),x,T(-0.000054418469508293198836463)),x,T(0.001137733837719221948269)),x,T(-0.0053823491630558270931087)),x,T(0.0083167007803434126099352)),x,T(-0.004054323982058824519237))/fma(fma(fma(fma(fma(fma(T(0.006135224262127564834533),x,T(-0.109904868699572860575)),x,T(0.74837849775361257140365)),x,T(-2.434439866976624928148)),x,T(4.0066364051156842684971)),x,T(-3.2160829327078216187218)),x,T(1.0));
'''
    if precision=='float64' and power==4:
        return r'''
T g=fma(fma(fma(fma(fma(fma(fma(fma(fma(fma(T(-2.559206046199841209087e-8),x,T(-0.0000023517578991730775191552)),x,T(0.0006698168001912570440697)),x,T(-0.014320642825783974867045)),x,T(0.1077270743532780387273)),x,T(-0.35552025410835797783048)),x,T(0.47895380834476213743302)),x,T(0.048007082617821310785602)),x,T(-0.81971094085636088780781)),x,T(0.80750159685349431112197)),x,T(-0.25333491667656256184934))/fma(fma(fma(fma(fma(fma(fma(fma(fma(fma(T(-0.00025325346048322946907658),x,T(0.0089971589839715381509692)),x,T(-0.11303070673129715460514)),x,T(0.67932281860228958548802)),x,T(-2.1402188052514019920519)),x,T(3.3603295086013556326907)),x,T(-1.2746728476211151732532)),x,T(-3.9817349130202096066431)),x,T(6.692390537565287043001)),x,T(-4.2311272792102714072365)),x,T(1.0));
T h=fma(fma(fma(fma(fma(fma(fma(fma(fma(fma(T(6.2626921177547084197583e-11),x,T(1.1688087333480241443997e-8)),x,T(-0.0000063773821470662763415603)),x,T(0.00022042366664737087195054)),x,T(-0.0026899189234981793732906)),x,T(0.015631366404610886340066)),x,T(-0.04913811845217690686829)),x,T(0.088505344774279009842357)),x,T(-0.091442383068616501652534)),x,T(0.050434516326759210615376)),x,T(-0.011515223485298298265879))/fma(fma(fma(fma(fma(fma(fma(fma(fma(fma(T(0.000032520804831675299061416),x,T(-0.0018067358182119413553567)),x,T(0.035063899475740847426993)),x,T(-0.33237748664135706935343)),x,T(1.7740125882919041335288)),x,T(-5.7410942517641442627962)),x,T(11.684087881111189563019)),x,T(-15.04026431261052401472)),x,T(11.885242556506832236619)),x,T(-5.2628929613868935417408)),x,T(1.0));
'''
    if precision=='float64' and power==6:
        return r'''
T g=fma(fma(fma(fma(fma(fma(fma(fma(fma(fma(T(-4.8948366258329006785669e-12),x,T(-6.406687846268512948635e-8)),x,T(-0.000026018616641093219040631)),x,T(0.0024068200380693875874421)),x,T(-0.036042125889089995931495)),x,T(0.22827601659548598377851)),x,T(-0.75715997072989002372557)),x,T(1.418447317597628618826)),x,T(-1.5105831849695169999607)),x,T(0.85309164931022188046041)),x,T(-0.19841615851590913935054))/fma(fma(fma(fma(fma(fma(fma(fma(fma(fma(T(0.000052133576165345722050792),x,T(-0.0032949158730659194718116)),x,T(0.058943733142158410202402)),x,T(-0.50331810302390010429063)),x,T(2.446123829497468289716)),x,T(-7.3244390688601336967587)),x,T(13.981089552133693850679)),x,T(-17.052065966251869207956)),x,T(12.861087848553507755956)),x,T(-5.4641785879631168577926)),x,T(1.0));
T h=fma(fma(fma(fma(fma(fma(fma(fma(fma(fma(fma(fma(T(1.9560473496541748666253e-12),x,T(-3.8694572213391718134669e-10)),x,T(-2.6093128270257275651333e-7)),x,T(0.000032812971376774682116811)),x,T(-0.00063965271884374849040889)),x,T(0.0054247755710677377281868)),x,T(-0.025237816474605439700398)),x,T(0.071014754821492358967317)),x,T(-0.12618271508934737962383)),x,T(0.14260776383826646830045)),x,T(-0.09948291587778877867149)),x,T(0.039077134267422695283681)),x,T(-0.0066138719505303046450179))/fma(fma(fma(fma(fma(fma(fma(fma(fma(fma(fma(fma(T(0.000012110445854308809682967),x,T(-0.00099608863958244226398876)),x,T(0.022782014496111956341901)),x,T(-0.25191017023572653688301)),x,T(1.6226582545873294642273)),x,T(-6.6576062470765092608369)),x,T(18.243887546497856873237)),x,T(-34.165290655327088901565)),x,T(43.892117073102217579145)),x,T(-38.057873650700460278777)),x,T(21.288230829667761524875)),x,T(-6.9360111254080206428625)),x,T(1.0));
'''
    if precision=='float64' and power==8:
        return r'''
T g=fma(fma(fma(fma(fma(fma(fma(fma(fma(fma(T(8.9450192762698993483927e-10),x,T(2.7944490901022858519704e-8)),x,T(-9.7001585948319012771842e-7)),x,T(0.00074358917527559018290076)),x,T(-0.019209225706974528007701)),x,T(0.14993038636051271708055)),x,T(-0.54745466377334862569879)),x,T(1.0737321265424196774829)),x,T(-1.1670920801481393035549)),x,T(0.66341279700018150257235)),x,T(-0.154064311318235331731))/fma(fma(fma(fma(fma(fma(fma(fma(fma(fma(T(0.000056040543294380562206815),x,T(-0.0034381775880115847139765)),x,T(0.065370489677514276353667)),x,T(-0.57211129073140882769904)),x,T(2.7800018760665230627831)),x,T(-8.2127459190852863141954)),x,T(15.365058416416794179606)),x,T(-18.313438619430173097873)),x,T(13.484698098851638096606)),x,T(-5.5934507328251721848664)),x,T(1.0));
T h=fma(fma(fma(fma(fma(fma(fma(fma(fma(fma(T(-4.6970128572393432266151e-11),x,T(-3.5356210600628128934878e-9)),x,T(-2.4387355883608292941598e-7)),x,T(0.000026596995687024040857752)),x,T(-0.00046446900114691499186146)),x,T(0.0033372266555638631180354)),x,T(-0.012230255826956951801812)),x,T(0.024782456323793304901917)),x,T(-0.028100083994248339074221)),x,T(0.016702894203530820678279)),x,T(-0.004054323982058824519237))/fma(fma(fma(fma(fma(fma(fma(fma(fma(fma(T(0.000072458256780514314111623),x,T(-0.0030467819309308374334961)),x,T(0.048985633142451641325575)),x,T(-0.40944773328586535853397)),x,T(2.0134945136011597400673)),x,T(-6.18762696602476527344)),x,T(12.195250125856978085955)),x,T(-15.392378712992651831071)),x,T(12.019240586456223491265)),x,T(-5.2845395879474995266421)),x,T(1.0));
'''
    raise ValueError("unsupported flat Morris cap chart")
