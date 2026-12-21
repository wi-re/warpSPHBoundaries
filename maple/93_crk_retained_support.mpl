# The Warp replay exports H after one Owen lookup and the gas density
# gather at that H. Apply the mathematical wall bound to those inputs.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_face_state.mpl"]):
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "binary_normal.mpl"]):
bits := ifelse(raw[2]="float64",53,24):
updates := JSON:-ParseFile(getenv("CRK_UPDATED")):
check("frame count",nops(updates),nops(frames)):

kept := proc(h,m,rho)
    if rho<=1/10^12 then error "density outside resolved positive branch" end if;
    binary(min(h,target*m/rho),bits);
end proc:

emitRows := proc(frameID,t,rows,updated)
    local j,i,r,u,byModel,tuple,k,s,b,a,c,d,hg,hm,g,m,gasH,mirrorH,hs,
          hb,mb,vb,N,n,h,rho,hpost,area,gd,v,mode,x,scat,hi;
    for u in updated do
        check("updated row count",nops(u[2]),nops(rows));
        byModel[u[1]] := u[2];
    end do;
    for k to 2 do tuple[k] := faceState(rows,faces[k],2*k-3) end do;
    for j to nops(rows) do
        r := rows[j];
        x,m := r[2],r[5];
        k := ifelse(x<(faces[1]+faces[2])/2,1,2);
        s,b := 2*k-3,faces[k];
        d := s*(b-x);
        a,c := min(b,b+s*depth),max(b,b+s*depth);
        hb,mb,vb,N := tuple[k][];
        g := map(decode,byModel["gas"][j]);
        u := map(decode,byModel["mirror"][j]);
        hg,hm,hs := g[1],u[1],decode(byModel["sampled"][j][1]);
        gasH := kept(hg,m,g[2]);
        mirrorH := kept(hm,m,u[2]+u[3]);
        hi := max(hg,hm,hs,r[3],hb,seq(decode(byModel[mode][j][1]),mode in models1D));
        if 2*hi >= faces[2]-faces[1] then error "overlapping supports" end if;
        # Interior rows have the common gas update and no solid addend.
        if d>=hi then
            check("no remote reflected mass",u[3],0);
            check("unchanged interior", [seq(byModel[mode][j],mode in models1D)],
                  [seq(byModel["gas"][j],i=1..nops(models1D))]);
            printf("%d,%.22g,%d,0,bulk,%.22g,%.22g,%.22g,%.22g\n",
                   frameID,evalf(t),r[1],evalf(x),evalf(r[3]),evalf(hg),evalf(gasH));
            next;
        end if;
        scat := intervalTerms(a,c,x,hb);
        for i to nops(models1D) do
            mode,n := models1D[i],N[i];
            h,rho := map(decode,byModel[mode][j])[];
            area := intervalTerms(a,c,x,h)[1][1];
            hpost := kept(h,m,rho+n*mb*area);
            gd := intervalTerms(a,c,x,hpost)[1][1];
            check("post-clamp order",evalb(hpost<=h),true);
            printf("%d,%.22g,%d,%d,%s",frameID,evalf(t),r[1],s,mode);
            for v in [x,r[3],h,hpost,hb,n,mb,vb,n*gd,op(scat[1]),op(scat[2]),
                      hm,mirrorH,hg,gasH,hs,n*mb*area,rho] do
                printf(",%.22g",evalf(v));
            end do;
            printf("\n");
        end do;
    end do;
end proc:
printf("frame,time,row,normal,branch,x,H,trial,kept,Hb,nb,mb,vb,count,M0,M1,M2,D0,D1,D2,mirror_trial,mirror_kept,gas_trial,gas_kept,sampled_trial,wall_mass_density,gas_mass_density\n"):
for j to nops(frames) do
    check("stage time",updates[j][1],frames[j][1]):
    emitRows(j-1,decode(frames[j][1]),map(decodeRow,frames[j][2]),updates[j][2]):
end do:
printf("PASS retained support and solid moments on %d saved frames\n",nops(frames)):
