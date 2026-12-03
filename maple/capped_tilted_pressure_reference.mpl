# Real algebraic Euler differentials of the clipped, tilted cylinder section.
restart: Digits:=75:
read "maple/cap_trace_reference.mpl":
read "maple/capped_oblique_plane.mpl":
# Factor endpoint polynomials before root evaluation, preserving multiplicity.
rootsOf:=proc(P,t,power)
    option remember;
    local f,F,n,r,s,v;
    if degree(P,t)<=0 then return [] end if;
    F:=factors(P)[2]; s:=[];
    for f in F do
        n:=degree(f[1],t);
        if n=1 then r:=[-coeff(f[1],t,0)/coeff(f[1],t,1)]
        else r:=[fsolve(f[1],t,complex)] end if;
        if nops(r)<>n then error "missed polynomial root" end if;
        s:=[op(s),seq([Re(evalf(v)),Im(evalf(v)),power*f[2]],v in r)];
    end do;
    return s;
end proc:
atom:=proc(caseName,kernel,j,lo,hi,A,rad,t,norm3)
    local P,Q,E,F,roots,m,scale,i,v;
    if A=0 then return end if;
    P:=numer(A); Q:=denom(A); E:=numer(rad); F:=denom(rad); m:=(lo+hi)/2;
    scale:=signum(evalf(eval(Q,t=m)))/abs(lcoeff(Q,t))*sqrt(abs(lcoeff(E,t)/lcoeff(F,t)));
    roots:=[op(rootsOf(Q,t,-1)),op(rootsOf(E,t,1/2)),op(rootsOf(F,t,-1/2))];
    printf("TERM %s %s %d %.65e %.65e |",caseName,kernel,j,evalf(lo),evalf(hi));
    for i from 0 to degree(P,t) do printf(" %.65e",evalf(norm3*scale*coeff(P,t,i))) end do;
    printf(" |"); for v in roots do printf(" %.65e,%.65e,%a",v[1],v[2],v[3]) end do;
    printf("\n");
end proc:
for spec in [["mixed",1/2,1/4,-1/8,-1/4,3/8,1/8,3/5,4/5],
              ["reflected",1/2,1/4,1/8,-1/4,3/8,1/8,3/5,4/5],
              ["full-footprint",2,0,0,-3,3,1/4,3/5,4/5]] do
    caseName,R,cx,cy,l,h,offset,nt,nz:=op(spec);
    for kernel in kernelNames do
        parts,C3:=slices(kernel);
        pieces:=[seq([v[2],unapply(add(v[3][k]*s^(k-1),k=1..nops(v[3])),s)],v in parts)];
        for j from 0 to 2 do
            cells:=CappedPressurePlane:-Contour(t,R,cx,cy,l,h,offset,nt,nz,pieces,j,true);
            printf("REQUEST %s %s %d\n",caseName,kernel,j);
            for row in cells do
                atom(caseName,kernel,j,row[1],row[2],row[3],1,t,C3);
                atom(caseName,kernel,j,row[1],row[2],row[4],row[5],t,C3);
            end do;
        end do;
        if caseName="full-footprint" then
            printf("FULL %s %.64e\n",kernel,evalf(2*Pi*offset*C3*profiles[kernel][3](offset,offset)));
        end if;
    end do;
end do:
printf("PASS tilted cylinder pressure plane physical Euler differentials\n"):
