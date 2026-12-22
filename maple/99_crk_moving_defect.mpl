# Resolve discrepancies with the observed mirror into changes of measure,
# phase and first gap. Keep the incoming queries and gas contributions fixed.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_face_state.mpl"]):
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_lattice_terms.mpl"]):
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "binary_normal.mpl"]):
bits := ifelse(raw[2]="float64",53,24):
compareFace := proc(index,time,rows,b,s)
    local hFace,mFace,vFace,numbers,delta,r,d,h,g,l,j,depths,first,gap,
          gas,mirror,continuous,measures,scale,errors,active,measure,maxerr;
    hFace,mFace,vFace,numbers := faceState(rows,b,s)[];
    # Both contractions see the same representable number density. Round
    # the exact trace once, without emulating intermediate solver rounding.
    delta := 1/binary(numbers[2],bits);
    depths := sort([seq(s*(b-r[2]),r in rows)]);
    first,gap := depths[1],depths[2]-depths[1];
    if gap<=0 then error "invalid first gap" end if;
    active := 0;
    maxerr := [0$8];
    for r in rows do
        d,h := s*(b-r[2]),r[3];
        if not (0<d and 0<h and 2*h<faces[2]-faces[1]) then error "invalid gas geometry" end if;
        if d>=h then next end if;
        if h-d>depth then error "solid truncated by the far end" end if;
        active := active+1;
        g := intervalTerms(0,depth,-d,h);
        gas := r[7..8];
        mirror := r[11..12];
        continuous := [h*g[1][1]/delta,h^2*g[3]/delta];
        measures := [continuous,seq([h*l[1][1],h^2*l[3]], l in [
                     latticeHalfTerms(d,h,delta,s),
                     latticeHalfTerms(d,h,delta,s,first),
                     latticeHalfTerms(d,h,gap,s,first)])];
        scale := gas+mirror;
        if min(op(scale))<=0 then error "unresolved reflected statistic" end if;
        if min(seq(op(measure),measure in measures))<0 then error "negative B7 statistic" end if;
        errors := [seq(seq(abs(measure[j]-mirror[j])/scale[j],
                      measure in measures),j=1..2)];
        maxerr := zip(max,maxerr,errors);
    end do;
    if active=0 then error "no active query" end if;
    printf("%d,%.16g,%d,%d,%.14g,%.14g,%.14g,%.14g,%.14g,%.14g,%.14g,%.14g\n",index,evalf(time),s,
           active,seq(evalf(j),j in maxerr));
end proc:
printf("frame,time,normal,active,continuous_count,lattice_count,phase_count,gap_count,continuous_norm,lattice_norm,phase_norm,gap_norm\n"):
for j to nops(frames) do
    stamp := decode(frames[j][1]):
    inputs := map(decodeRow,frames[j][2]):
    for k to 2 do compareFace(j-1,stamp,inputs,faces[k],2*k-3) end do:
end do:
printf("PASS measured count and gradient comparison on %d frames\n",nops(frames)):
