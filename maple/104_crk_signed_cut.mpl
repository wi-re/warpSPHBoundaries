# Exact sums of the binary first-RHS observations. Test the signed redistribution
# bound for every prefix on each half of the stationary column.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__),"crk_trace_terms.mpl"]):
Digits := 25:
rows := JSON:-ParseFile(getenv("CRK_REST")):
if nops(rows)<>168 then error "expected registered box" end if:
checkSection := proc(side,part)
    local r,g,p,k,j,miss,remote,t,bound,cut;
    if nops(part)<>84 or not andmap(r->evalb(side*decode(r["x"])>0),part) then
        error "incorrect half-column";
    end if;
    g := map(r->decode(r["gas_force"]),part);
    cut := add(g);
    p := decode(part[1]["face_pressure"]);
    for k to nops(g) do
        remote := max(0,seq(abs(g[j]),j=k+1..nops(g)));
        for t in [1,p] do
            miss := (add(g[j],j=1..k)-t)/k;
            bound := max(remote,abs(miss));
            if add(g[j]-miss,j=1..k)<>t or
               max(remote,seq(abs(g[j]-(g[j]-miss)),j=1..k))<>bound then
                error "unattained signed bound";
            end if;
        end do;
        if k=4 or k=10 or k=84 then
            printf("%d,%d,%.13g,%.13g,%.13g,%.13g,%.13g,%.13g\n",side,k,
              evalf(cut-1),evalf(p-cut),evalf(remote),evalf(bound),
              evalf(max(remote,abs(add(g[j],j=1..k)-1)/k)),evalf(min(op(g[1..k]))));
        end if;
    end do;
    if max(op(g[4..8]))>=0 then error "expected tensile demand on rows four through eight" end if;
end proc:
printf("side,rows,cut_minus_one,pressure_minus_cut,outside,trace_bound,unit_bound,min_demand\n"):
checkSection(-1,rows[1..84]):
checkSection(1,ListTools:-Reverse(rows[85..168])):
printf("PASS signed redistribution bounds at the measured and physical loads\n"):
