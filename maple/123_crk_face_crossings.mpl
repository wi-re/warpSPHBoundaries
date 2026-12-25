# Reconstruct the two limiting normalized face loads at a support crossing.
# Interpolate only recorded geometric inputs. No time advance or new wall law.
restart:
here := FileTools:-ParentDirectory(__FILE__):
read FileTools:-JoinPath([here,"crk_interval_terms.mpl"]):
read FileTools:-JoinPath([here,"crk_trace_terms.mpl"]):
read FileTools:-JoinPath([here,"crk_reflected_basis.mpl"]):
Digits := 40:
caseName,nx,layers,lengthPair,midpoints,events := JSON:-ParseFile(getenv("CRK_CROSSINGS"))[]:
L := decode(lengthPair):
check("registered case",member(caseName,{"piston","shockReflection"}),true):
check("registered geometry",[nx,layers,L],[400,16,2]):
check("at least one observed crossing",evalb(nops(events)>0),true):
width := layers*L/nx:
unpack := e -> [op(map(decode,e[1..4])),map(row -> map(decode,row),e[5])]:
margin := (e,side,i) -> e[5][i][2]-side*(e[(side+5)/2]-e[5][i][1]):
roster := (e,side) -> select(i -> evalb(margin(e,side,i)>0),[$1..nops(e[5])]):
demandsAt := proc(e,side,indices)
    global gas;
    gas := e[5];
    check("valid reflected column",andmap(row -> evalb(row[1]>e[2] and row[1]<e[3]
        and row[2]>0 and row[2]<width and row[3]>0),gas),true);
    pressureSources([[e[2],e[2]-width],[e[3],e[3]+width]]);
    pressureDemands(indices,side);
end proc:

# Verify the real bracketing RHS shares from acceleration and signed load.
endpointError := proc(e,side,indices)
    local weights,measured,i,k;
    check("resolved wall load",evalb(e[4]>0),true);
    weights := simplexSplit(demandsAt(e,side,indices))[3];
    measured := [seq(-side*e[5][i][3]*e[5][i][4]/e[4],i in indices)];
    check("nonnegative measured shares",evalb(min(measured[])>=0),true);
    max(seq(abs(measured[k]-weights[k]),k=1..nops(weights)),abs(add(measured)-1));
end proc:

crossing := proc(event)
    local step,side,a,b,ia,ib,i,k,n,differs,z,other,inside,outside,
          d,wi,wo,err,delta,total,peak,interpolate,point;
    step,side := event[1..2][];
    a,b := unpack(event[3]),unpack(event[4]);
    n := nops(a[5]);
    check("ordered bracket",evalb(member(side,{-1,1}) and step>0 and step<=midpoints
          and a[1]<b[1] and n=nops(b[5]) and n>=2),true);
    check("same particle masses",andmap(k -> evalb(a[5][k][3]=b[5][k][3]),[$1..n]),true);
    ia,ib := roster(a,side),roster(b,side);
    differs := (convert(ia,set) minus convert(ib,set)) union (convert(ib,set) minus convert(ia,set));
    check("changed eligibility",evalb(nops(differs)>0),true);
    err := max(endpointError(a,side,ia),endpointError(b,side,ib));
    check(["measured endpoint shares",step],evalb(err<1024*2^(-52)),true);
    peak := 0;
    for i in differs do
        z := margin(a,side,i)/(margin(a,side,i)-margin(b,side,i));
        check("strictly bracketed crossing",evalb(z>0 and z<1),true);
        interpolate := (x,y) -> x+z*(y-x);
        # Only positions and radii enter the unit-force demand. The
        # accepted midpoint mass is fixed and no reaction is interpolated.
        point := [seq(interpolate(a[k],b[k]),k=1..3),0,
             [seq([interpolate(a[5][k][1],b[5][k][1]),
                   interpolate(a[5][k][2],b[5][k][2]),a[5][k][3]],k=1..n)]];
        check("single donor on rim",
              select(k -> evalb(margin(point,side,k)=0),[$1..n]),[i]);
        other := roster(point,side);
        check("face still covered",evalb(nops(other)>0),true);
        d := demandsAt(point,side,[op(other),i]);
        inside := simplexSplit(d);
        outside := simplexSplit(d[1..-2]);
        wi := inside[3]; wo := [op(outside[3]),0];
        delta := wi -~ wo;
        total := add(map(abs,delta))/2;
        check("equivalent strict jump criterion",
              evalb(wi[-1]>0),evalb(d[-1]>outside[2]));
        check("redistribution conserves unit face force",add(delta),0);
        check("total variation equals entering share",total,wi[-1]);
        printf("%d,%d,%d,%s,%.13g,%.13g,%.13g,%.13g,%.6g\n",step,side,i-1,
             ifelse(member(i,ia),"exit","entry"),evalf(z),evalf(point[1]),
             evalf(d[-1]-outside[2]),evalf(total),evalf(err));
        peak := max(peak,total);
    end do;
    peak;
end proc:
printf("step,side,uid,change,segment_fraction,interpolated_time,excess_over_cutoff,one_sided_share,endpoint_error\n"):
peaks := map(crossing,events):
printf("brackets=%d nonzero=%d peak=%.12g\n",nops(peaks),nops(remove(v -> evalb(v=0),peaks)),evalf(max(op(peaks)))):
printf("PASS archived endpoint and support-limit identities. Interpolated crossings are conditional diagnostics.\n"):
