# Exact B7 contributions at each saved trial H, before lookup or clamping.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_face_state.mpl"]):
emitFace := proc(index,time,rows,b,s)
    local hb,mb,vb,N,a,c,r,i,d,h,g,psi,n,k;
    hb,mb,vb,N := faceState(rows,b,s)[];
    a,c := min(b,b+s*depth),max(b,b+s*depth);
    for r in rows do
        d := s*(b-r[2]);
        h := r[3];
        if d<=0 then error "gas outside control" end if;
        if d>=max(h,hb) then next end if;
        g := intervalTerms(a,c,r[2],h);
        check("monotone exterior",g[3],abs(g[2][1]));
        for i from 1 to nops(models1D) do
            n := N[i];
            psi := n*h^2*g[3];
            printf("%d,%.22g,%d,%d,%s",index,evalf(time),r[1],s,models1D[i]);
            for k in [psi,r[2],h,hb,n,mb,vb,n*h*g[1][1],r[11],r[12],r[10]-r[8],r[8]] do
                printf(",%.22g",evalf(k));
            end do;
            printf("\n");
        end do;
    end do;
end proc:
printf("frame,time,row,normal,branch,psi_h,x,H,Hb,nb,mb,vb,psi,mirror_psi,mirror_psi_h,sampled_delta,gas_psi_h\n"):
lastTime := -1:
for j to nops(frames) do
    timeNow := decode(frames[j][1]):
    if timeNow<=lastTime then error "unordered frame" end if:
    gasRows := map(decodeRow,frames[j][2]):
    if max(seq(r[3],r in gasRows))*2 >= faces[2]-faces[1] then error "overlapping face supports" end if:
    for k to 2 do emitFace(j-1,timeNow,gasRows,faces[k],2*k-3) end do:
    lastTime := timeNow:
end do:
printf("PASS exact B7 wall additions for %d frames\n",nops(frames)):
