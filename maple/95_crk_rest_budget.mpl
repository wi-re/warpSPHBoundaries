# Bounds on the first registered closedBox RHS with the measured gas held fixed.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_trace_terms.mpl"]):
Digits := 30:
rows := JSON:-ParseFile(getenv("CRK_REST")):
if nops(rows) <> 168 then error "expected the registered closedBox gas" end if:

checkFace := proc(side)
    local r,i,j,g,b,k,trial,peak,outside,measured,p,lo,hi,limit,required,
          fixedLoad,freeLoad,projection,ranked,tau,reaction;
    k := 0;
    outside := 0;
    measured := 0;
    for r in rows do
        if side*decode(r["x"]) <= 0 then next end if;
        measured := max(measured,abs(decode(r["net"])));
        # Positive overlap on this column selects the same four donors
        # as the live gas radius, including the small fourth contribution.
        if decode(r["solid_count"]) = 0 then
            if decode(r["share"]) <> 0 then error "nonlocal traction" end if;
            outside := max(outside,abs(decode(r["gas_force"])));
            next;
        end if;
        k := k+1;
        g[k] := decode(r["gas_force"]);
        b[k] := decode(r["share"]);
        if b[k]<=0 then error "expected positive shares on this initial column" end if;
        reaction := decode(r["face_pressure"]);
        if k=1 then p := reaction elif reaction<>p then error "inconsistent face load" end if;
        required[k] := (1/decode(r["mass"])-decode(r["gas_count"]))*
                        decode(r["number"])/decode(r["solid_count"]);
    end do;
    if k<>4 or g[4]>=0 then error "check the fourth donor on this face" end if;
    # Feasibility of |g_i-b_i P| <= t requires all lower endpoints to
    # lie below all upper endpoints, and every upper endpoint >= 0.
    limit := max(outside,seq(-g[i],i=1..k),
                 seq(seq((g[i]*b[j]-g[j]*b[i])/(b[i]+b[j]),j=1..k),i=1..k));
    lo := max(0,seq((g[i]-limit)/b[i],i=1..k));
    hi := min(seq((g[i]+limit)/b[i],i=1..k));
    peak := max(outside,seq(abs(g[i]-b[i]*lo),i=1..k));
    if lo>hi or peak<>limit then error "unattained scalar bound" end if;
    # A fixed total load and freely redistributed repulsive forces.
    ranked,tau,projection := simplexSplit([seq(g[i]/p,i=1..k)])[];
    fixedLoad := max(outside,abs(add(g[i],i=1..k)-p)/k,seq(-g[i],i=1..k));
    if add(projection)<>1 or min(op(projection))<0 or
       max(outside,seq(abs(g[i]-p*projection[i]),i=1..k))<>fixedLoad then
        error "unattained fixed load bound on this column";
    end if;
    # Free nonnegative loads attain this bound by clipping each demand at zero.
    freeLoad := max(outside,seq(-g[i],i=1..k));
    if freeLoad<>max(outside,seq(abs(g[i]-max(g[i],0)),i=1..k)) then
        error "unattained free load bound";
    end if;
    printf("%d,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g,%.12g\n",
           side,seq(evalf(required[i]),i=1..3),evalf(measured),evalf(lo),
           evalf(limit),evalf(fixedLoad),evalf(freeLoad),evalf(outside));
end proc:
printf("normal,n1,n2,n3,measured,optimal_p,fixed_shares,fixed_load,free_load,outside\n"):
checkFace(-1):
rows := ListTools:-Reverse(rows):
checkFace(1):
printf("PASS sharp force bounds on the measured stationary column\n"):
