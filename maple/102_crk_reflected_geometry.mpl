# Geometric coverage of the existing mirror control at each incoming radius.
# No trial support, wall model, state or force is advanced here.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__),"crk_face_state.mpl"]):
Digits := 24:
# Use the profile panels independently of the truncated-power moments.
for j from 1 to nops(radialCuts)-1 do
    mid := (radialCuts[j]+radialCuts[j+1])/2:
    for n in [-1,1] do
        for k from 0 to 2 do
            # xi and u are signed displacements at the physical and reflected
            # queries, respectively. The latter moves in the opposite direction.
            f := xi^k*bandProfile(-n*xi/H,mid):
            g := u^k*bandProfile(n*u/H,mid):
            check("reflected moment",expand(f-(-1)^k*subs(u=-xi,g)),0):
            check("reflected full derivative",expand(diff(f,xi)-(-1)^(k+1)*subs(u=-xi,diff(g,u))),0):
        end do:
    end do:
end do:
inspect := proc(rows,b,n)
    local R,near,d,h,e,s,i,j,pairs,self,only,remote,worst,ratio,t,hits;
    R := max(seq(t[3],t in rows));
    if R>depth or 2*R>=faces[2]-faces[1] then error "not an isolated planar cap" end if;
    near := [seq([n*(b-t[2]),t[3]],t in select(t -> abs(t[2]-b)<R,rows))];
    pairs,self,only,remote,worst,hits := 0,0,0,0,0,0;
    for i to nops(near) do
        d,h := near[i][];
        if d<=0 or h<=0 then error "invalid query" end if;
        for j to nops(near) do
            e,s := near[j][];
            if d+e>=max(h,s) then next end if;
            if abs(d-e)>=max(h,s) then error "missing gas candidate" end if;
            pairs := pairs+1;
            if i=j then self := self+1 end if;
            if d+e<s then
                hits := hits+1;
                if d+e>=h then
                    only := only+1;
                    ratio := C1*radialValue((d+e)/s);
                    worst := max(worst,ratio);
                    if d>=h then remote := remote+1 end if;
                end if;
            end if;
        end do;
    end do;
    [pairs,self,hits,only,remote,worst];
end proc:
printf("side,frames,union,self,scatter,scatter_only,query_outside,peak_HjW_skipped\n"):
for n in [-1,1] do
    totals[n] := [0$5]:
    peak[n] := 0:
end do:
for frame in frames do
    rows := map(decodeRow,frame[2]):
    for n in [-1,1] do
        counts := inspect(rows,faces[(n+3)/2],n):
        totals[n] := totals[n]+counts[1..5]:
        peak[n] := max(peak[n],counts[6]):
    end do:
end do:
for n in [-1,1] do
    if totals[n][2]=0 or totals[n][3]=0 then error "no self or scatter signal" end if:
    printf("%d,%d,%d,%d,%d,%d,%d,%.12g\n",n,nops(frames),op(totals[n]),evalf(peak[n])):
end do:
printf("PASS reflected geometry and derivative parity at recorded incoming radii\n"):
