restart:
read "maple/capped_axial_restrictions_reference.mpl":
Digits:=55:

check:=proc(label,a,b)
    if not is(abs(evalf(a-b))<10^(-45)) then error "%1: %2 versus %3",label,a,b end if;
end proc:
check("normalized W2 full-ball pressure half-space",restrictedAxisPressure("Wendland2",2,-1,1,0,1),1/2):
check("normalized W2 rigid axial approach",restrictedAxisApproach("Wendland2",2,-1,1,1,0),-7/3):
check("normalized W2 axial strain",restrictedAxisApproach("Wendland2",2,-1,1,1,1),-19/12):
check("normalized W2 opposite axial strain",restrictedAxisApproach("Wendland2",2,-1,1,-1,1),19/12):
if positiveAxialCells(z*(1/4+z),z,-1/2,3/4)<>[[-1/2,-1/4],[0,3/4]]
   or positiveAxialCells(-z^2,z,-1,1)<>[]
   or positiveAxialCells(-1,z,-1,1)<>[] then error "signed gate roots" end if:
# A shifted disk times explicit signed bands supplies a Cartesian product
# oracle when the entire finite cylinder is within the support ball.
diskPower := proc(i,j,d,R)
    local x,y,rr,angle,n;
    x:=d+rr*cos(angle); y:=rr*sin(angle);
    return int(int(expand(rr*x^i*y^j),rr=0..R),angle=0..2*Pi);
end proc:
independentVector := proc(d,R,bands,beta,axialBase,constant,linear)
    local a,j,alpha,p,k,band,result,term,coefficient;
    result:=[];
    for a from 1 to 3 do
        alpha:=[seq(beta[j]+piecewise(j=a,1,0),j=1..3)];
        term:=0;
        for j from 0 to 1 do
            p:=alpha[3]+axialBase+j;
            coefficient:=`if`(j=0,constant,linear);
            for band in bands do
                term:=term+coefficient*(band[2]^(p+1)-band[1]^(p+1))/(p+1);
            end do;
        end do;
        result:=[op(result),simplify(term*diskPower(alpha[1],alpha[2],d,R))];
    end do;
    return result;
end proc:
betaFluxValue := proc(result,d,R)
    local a,b,row,t,u,poly,totalPart,k;
    a:=(d-R)^2; b:=(d+R)^2; u:=CappedFluxReference:-Coordinate();
    totalPart:=result[1];
    for row in result[2] do
        if row[2]<>[a,b] or row[4]<>1 then error "unexpected polynomial-control residual %1",row end if;
        poly:=expand(simplify(row[3]*sqrt((u-a)*(b-u)),symbolic));
        poly:=expand(subs(u=a+(b-a)*t,poly));
        if poly=0 then next end if;
        if not type(poly,polynom(anything,t)) then error "expected polynomial beta differential" end if;
        totalPart:=totalPart+add(coeff(poly,t,k)*Beta(k+1/2,1/2),k=0..degree(poly,t));
    end do;
    return simplify(totalPart);
end proc:
checkVector := proc(label,result,reference,d,R)
    local k,got;
    got:=[seq(betaFluxValue(result[k],d,R),k=1..3)];
    for k from 1 to 3 do
        if simplify(got[k]-reference[k])<>0 then
            error "%1 component %2: %3 versus %4",label,k,got[k],reference[k];
        end if;
    end do;
    return got;
end proc:

R:=1/8: d:=1/4:
# K1=1 and A=1, respectively, on all intersected radial shells.
KP:=CappedFluxReference:-Polynomial([1],[-r^2/2],r,"K1"):
AP:=CappedFluxReference:-Polynomial([1],[r^4/4],r,"A"):
for beta in [[0,0,0],[0,1,0],[1,0,1],[0,0,2]] do
    actual:=restrictedAxialPressure(R,d,-1/2,3/4,0,2,KP,beta);
    analytic:=independentVector(d,R,[[0,3/4]],beta,0,0,2);
    checkVector("positive axial pressure",actual,analytic,d,R);
    actual:=restrictedAxialPressure(R,d,-1/2,3/4,1/2,-2,KP,beta);
    analytic:=independentVector(d,R,[[-1/2,1/4]],beta,0,1/2,-2);
    checkVector("negative pressure slope",actual,analytic,d,R);
end do:
for beta in [[0,0,0],[0,1,0],[1,0,0]] do
    actual:=restrictedAxialApproach(R,d,-1/2,3/4,1/4,-1,AP,beta);
    analytic:=independentVector(d,R,[[-1/2,-1/4],[0,3/4]],beta,1,1/4,1);
    checkVector("two exterior approach bands",actual,analytic,d,R);
    actual:=restrictedAxialApproach(R,d,-3/4,1/2,-1/4,-1,AP,beta);
    analytic:=independentVector(d,R,[[-3/4,0],[1/4,1/2]],beta,1,-1/4,1);
    checkVector("reflected exterior approach bands",actual,analytic,d,R);
end do:
actual:=restrictedAxialPressure(R,d,-1/2,3/4,3/4,0,KP,[1,1,1]):
analytic:=independentVector(d,R,[[-1/2,3/4]],[1,1,1],0,3/4,0):
checkVector("constant pressure cubic test",actual,analytic,d,R):
actual:=restrictedAxialApproach(R,d,-1/2,3/4,3/4,0,AP,[0,2,0]):
analytic:=independentVector(d,R,[[0,3/4]],[0,2,0],1,3/4,0):
checkVector("rigid approach quadratic test",actual,analytic,d,R):
empty:=[[0,[]],[0,[]],[0,[]]]:
if restrictedAxialPressure(R,d,-1/2,3/4,-1,0,KP)<>empty
   or restrictedAxialApproach(R,d,-1/2,3/4,0,1,AP)<>empty then
    error "expected exact Cartesian empty vectors";
end if:
if positiveAxialCells(z*(1/4+z),z,-1/4,3/4)<>[[0,3/4]] then
    error "root at cap retained an empty band";
end if:
printf("AXIAL POLYNOMIAL TWO-BAND %a\n",independentVector(d,R,[[-1/2,-1/4],[0,3/4]],[0,0,0],1,1/4,1)):
printf("PASS independent spherical-band references for axial pressure and approach\n"):
