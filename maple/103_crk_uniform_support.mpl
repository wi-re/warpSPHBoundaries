# An exact family of the existing nominal sampled full-lattice reference.
# In spacing units h = H/delta. The cavity has 16 wall layers on each side.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__),"crk_interval_terms.mpl"]):
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__),"crk_volume_lattice.mpl"]):
positivePanel := proc(label,p,x,a,b)
    local poly,m,c,j,k,u;
    poly := expand(subs(x=a+(b-a)*u,p));
    m := degree(poly,u);
    c := [seq(add(coeff(poly,u,k)*binomial(j,k)/binomial(m,k),k=0..j),j=0..m)];
    check(label,evalb(min(op(c))>=0 and max(op(c))>0),true);
end proc:
# Split at every activation and every interior knot crossed by a donor.
low,high := 2,6:
cuts := sort(convert({low,high,op(select(x -> low<x and x<high,
           [seq(seq(i/r,r in radialKnots),i=1..high)]))},list)):
reference := fit(Z(10),i->fullVolume,-16,gasCount+15):
for panel to nops(cuts)-1 do
    a,b := cuts[panel],cuts[panel+1]:
    mid := (a+b)/2:
    m := floor(mid):
    for k from 0 to m do
        p := bandProfile(q,k/mid):
        U[k] := expand(C1*h^6*subs(q=k/h,p)):
        T[k] := expand(-C1*h^5*subs(q=k/h,diff(p,q))):
    end do:
    S := U[0]+2*add(U[k],k=1..m):
    M := 2*add(k^2*U[k],k=1..m):
    L := 2*add(k*T[k],k=1..m):
    positivePanel(["clamp lower bound",a,b],2*h^7-S,h,a,b):
    check("endpoint clamp",evalb(max(subs(h=a,S/h^7),subs(h=b,S/h^7))<2),true):
    for k to m do
        numerator := expand(T[k]*M+k*U[k]*(S-L)):
        positivePanel(["positive derivative",a,b,k],numerator,h,a,b):
        check("lower endpoint sign",evalb(subs(h=a,numerator)>0 or
              (k=a and subs(h=a,numerator)=0)),true):
        check("upper endpoint sign",evalb(subs(h=b,numerator)>0),true):
        G[k] := numerator/(S*M):
        if a<=4 and b>=4 then
            check(["independent full fit",k],subs(h=4,G[k]),
                  `if`(k=4,0,reference[2][10+k])):
        end if:
    end do:
    check("differentiated linear reproduction",normal(2*add(k*G[k],k=1..m)),1):
    check("unit physical half-column reaction",
          normal(add(2*add(G[k],k=i+1..m),i=0..m-1)),1):
    if a<=7/2 and b>=7/2 then check("cardinal radius",subs(h=7/2,S/h^7),1) end if:
    if a<=4 and b>=4 then check("registered radius",subs(h=4,S/h^7),fullSum) end if:
end do:
printf("PASS positive uniform reference loads and unit cut on panels %a\n",cuts):
