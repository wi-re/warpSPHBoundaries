# Determine attainable constant-pressure balance from the measured post-Owen
# gas pair outputs. Only the closed box has a prescribed unit wall pressure.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_trace_terms.mpl"]):
Digits := 36:
control := JSON:-ParseFile(getenv("CRK_PATCH")):
atRest := evalb(control[1]="closedBox"):
checkPatch := proc(record)
    local index,mode,n,t,outside,rows,demand,ranked,tau,weights,i,peak,after,need;
    index,mode,n,t,outside,rows := record[];
    if nops(rows)=0 then error "no incident gas" end if;
    demand := map(r -> n*decode(r[1]),rows);
    ranked,tau,weights := simplexSplit(demand)[];
    if add(weights)<>1 or min(op(weights))<0 then error "invalid traction" end if;
    peak := max(seq(abs(weights[i]-demand[i]),i=1..nops(rows)));
    if peak<>max(tau,-min(op(ranked)),abs(1-add(demand))/nops(rows)) then
        error "failed sharp force bound";
    end if;
    need := ranked[1]-peak;
    printf("%d,%.14g,%s,%d,%d,%.14g,%.14g,%.14g,%d",index,evalf(decode(t)),mode,n,
           nops(rows),evalf(add(demand)),evalf(peak),evalf(max(op(weights))),`if`(need=1,1,0));
    if atRest then
        after := max(decode(outside),seq(abs(n*decode(rows[i][2])-weights[i]),i=1..nops(rows)));
        printf(",%.14g,%.14g",evalf(after),evalf(decode(outside)));
    else
        printf(",,");
    end if;
    printf("\n");
end proc:
printf("frame,time,branch,normal,donors,demand_sum,peak,max_share,forced_single,rest_peak,rest_outside\n"):
if nops(control[2])<2 then error "missing endpoints" end if:
for record in control[2] do checkPatch(record) end do:
printf("PASS simplex bound on %d measured face states\n",nops(control[2])):
