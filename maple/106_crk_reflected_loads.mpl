# Exact fixed-basis unit-pressure reconstruction at the two archived share peaks.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__),"crk_interval_terms.mpl"]):
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__),"crk_trace_terms.mpl"]):
Digits := 40:
events := JSON:-ParseFile(getenv("CRK_CAP")):
check("two archived events",nops(events),2):
check("one peak per face",sort([seq(e[1],e in events)]),[-1,1]):

read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__),"crk_reflected_basis.mpl"]):

gasGradient := proc(i,j)
    local a,da,C,entry;
    a,da,C := fixedBasis(i)[];
    for entry in C do
        # Exclude images from the force pairs. They still enter the fit.
        if entry[4][1]=j and not entry[4][3] then
            return shape(a,da,entry[1],entry[2],entry[3])[2];
        end if;
    end do;
    0;
end proc:

# At tolerance t each load must lie in
# [max(0,d_i-t),min(c,d_i+t)]. Check row and sum bounds exactly.
absoluteMinimax := proc(d,c)
    local n,ordered,t,lo,hi,j,k;
    n := nops(d);
    check("cap feasible",evalb(n*c>=1),true);
    ordered := sort(d);
    t := max(0,-ordered[1],ordered[n]-c,simplexSplit(d)[2],
        seq((1-(n-k)*c-add(ordered[j],j=1..k))/k,k=1..n));
    lo := map(x -> max(0,x-t),d);
    hi := map(x -> min(c,x+t),d);
    check("absolute optimum row and load intervals",
        evalb(andmap(j -> evalb(lo[j]<=hi[j]),[$1..n])
        and add(lo)<=1 and add(hi)>=1),true);
    t;
end proc:

compare := proc(event)
    local side,face,outer,eventRows,n,incident,j,i,k,h,x,edge,b,e,y,
        neighbors,demands,projection,tau,shares,recorded,tolerance,err,
        order,largest,second,zero,slack,cap,delta,transfer,z,baseline,
        excess,formula,peak,minimum,value;
    global gas,donors;
    side,eventRows := event[1],event[4];
    face,outer := decode(event[2]),decode(event[3]);
    n := nops(eventRows);
    check("registered gas rows",n,368);
    tolerance := 1024*2^(-52);
    check("registered face and solid extent",
        evalb(abs(side*face-23/25)<2^(-49) and abs(side*outer-1)<2^(-49)
        and side*(outer-face)>0),true);
    check("row shape",andmap(row -> evalb(nops(row)=5),eventRows),true);
    gas := map(row -> map(decode,row),eventRows);
    check("interior positions, positive supports and masses",
        andmap(row -> evalb(abs(row[1])<abs(face) and row[2]>0 and row[3]>0),gas),true);
    forget(volume);
    forget(fixedBasis);
    # Explicit gas sources and both reflected image sets. The physical
    # outer endpoints clip each image set before any kernel is evaluated.
    donors := [seq([j,gas[j][1],false],j=1..n)];
    for edge in [[face,outer],[-face,-outer]] do
        b,e := edge[];
        for j to n do
            y := 2*b-gas[j][1];
            if min(b,e)<=y and y<=max(b,e) then
                donors := [op(donors),[j,y,true]];
            end if;
        end do;
    end do;
    incident := [seq(`if`(side*(face-gas[i][1])<gas[i][2],i,NULL),i=1..n)];
    check("incident gas indices",incident,ifelse(side=-1,[1,2,3],[366,367,368]));
    check("recorded force localized to incident rows on this half",
        andmap(i -> evalb(side*gas[i][1]<=0 or member(i,incident) or gas[i][4]=0),
            [$1..n]),true);
    demands := [];
    for i in incident do
        x,h := gas[i][1],gas[i][2];
        neighbors := [seq(`if`(abs(x-gas[j][1])<max(h,gas[j][2]),j,NULL),j=1..n)];
        # Gas-only pair forces. The fitted gradients include image moments.
        demands := [op(demands),-side*add(volume(i)*gasGradient(i,j)
                                    -volume(j)*gasGradient(j,i),j in neighbors)];
    end do;
    projection := simplexSplit(demands);
    tau,shares := projection[2],projection[3];
    check("positive recorded face load",
        andmap(i -> evalb(gas[i][5]>0 and gas[i][5]=gas[incident[1]][5]),incident),true);
    recorded := [seq(-side*gas[i][3]*gas[i][4]/gas[i][5],i in incident)];
    err := max(seq(abs(shares[k]-recorded[k]),k=1..3));
    check("reconstructed projection agrees with recorded shares",evalb(err<tolerance),true);
    order := sort([1,2,3],(i,j) -> evalb(shares[i]>shares[j]));
    largest,second,zero := order[];
    check("two positive shares and one inactive row",
        [evalb(shares[largest]>3/4),evalb(shares[second]>0),shares[zero]],[true,true,0]);
    slack := tau-demands[zero];
    check("inactive slack",evalb(slack>=0),true);
    baseline := max(seq(abs(demands[k]-shares[k]),k=1..3));
    check("uncapped absolute minimax",absoluteMinimax(demands,1),baseline);
    printf("side=%d,incident=%a,share_error=%.12g,tau=%.12g,slack=%.12g,unit_peak_base=%.12g\n",
        side,incident,seq(evalf(value),value in [err,tau,slack,baseline]));
    printf("demands=%a\nshares=%a\n",evalf[15](demands),evalf[15](shares));
    for cap in [3/4,1/2] do
        delta := shares[largest]-cap;
        transfer := max(0,delta-slack)/2;
        z := table([largest=cap,second=shares[second]+delta-transfer,zero=transfer]);
        check("capped shares retain feasible total",
            evalb(add(z[k],k=1..3)=1 and min(seq(z[k],k=1..3))>=0
                and max(seq(z[k],k=1..3))<=cap),true);
        excess := add((demands[k]-z[k])^2-(demands[k]-shares[k])^2,k=1..3);
        formula := 2*delta^2-max(0,delta-slack)^2/2;
        check("exact squared residual increment",excess,formula);
        check("optimal outward residual at cap",
            max(seq(demands[k]-z[k],k=1..3)),tau+delta);
        peak := max(seq(abs(demands[k]-z[k]),k=1..3));
        minimum := absoluteMinimax(demands,cap);
        check("minimum absolute residual bounds",
            evalb(max(baseline,tau+delta)<=minimum and minimum<=peak),true);
        printf("%a,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g\n",cap,
            seq(evalf(value),value in [delta,transfer,excess,peak,minimum,minimum-baseline]));
    end do;
end proc:

printf("cap,leading_share_drop,third_share,squared_excess,capped_l2_solution_absolute_peak,capped_minimax_absolute_peak,minimax_increase\n"):
for event in events do compare(event) end do:
printf("PASS exact reflected midpoint shares and capped unit-pressure residuals\n"):
