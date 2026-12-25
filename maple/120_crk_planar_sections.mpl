# Column sums of the normal response versus a separate sum of gas
# bonds crossing each section. The comparison diagnoses how closely
# a central column of the registered box represents a translating strip.
restart:
here := FileTools:-ParentDirectory(__FILE__):
read FileTools:-JoinPath([here,"crk_planar_pairs.mpl"]):
for probe in probes do site[probe[1]] := probe[2] end do:

section := proc(label,e)
    local edge,n,t,depth,centre,cut,L,k,s,i,j,a,b,y,z,r,r2,g,gt,kn,B,M,F,
          active,scale,load,slope,vol,massVol,crossP,crossG,out;
    edge := e[2] -~ e[1];
    n := [edge[2],-edge[1]] /~ sqrt(dot2(edge,edge));
    t := [-n[2],n[1]];
    for k from 0 to 15 do
        centre[k] := site[cat(label,"-",k)];
        depth[k] := dot2(n,data[centre[k]][2..3] -~ e[1]);
        if k>0 and depth[k]<=depth[k-1] then error "unordered strip" end if;
    end do;
    L := data[centre[15]][6]/dx;
    for s from 0 to 14 do
        cut[s] := (depth[s]+depth[s+1])/2;
        crossP[s] := 0; crossG[s] := 0;
    end do;
    load := 0; slope := 0; vol := 0; massVol := 0;
    for k from 0 to 14 do
        i := centre[k]; a := data[i]; y := depth[k];
        B,M,F,active,scale := rowMoments(i);
        load := load+dot2(n,B);
        slope := slope+y*dot2(n,B)+project(n,M,n);
        vol := vol+a[6]; massVol := massVol+a[5]/a[17];
        # Count only outward-to-interior crossings. Do not assume
        # cancellation of other pairs in this finite, rounded column.
        for j in ids do
            b := data[j]; z := dot2(n,b[2..3] -~ e[1]);
            if z<=cut[k] then next end if;
            r := a[2..3] -~ b[2..3]; r2 := dot2(r,r);
            if r2>=max(a[4],b[4])^2 then next end if;
            g := corrected(a,r,r2,b[4]);
            gt := corrected(b,(-1)*~r,r2,a[4]);
            kn := a[6]*b[6]*dot2(n,g -~ gt)/2;
            for s from k to 14 while z>cut[s] do
                crossP[s] := crossP[s]+2*kn;
                crossG[s] := crossG[s]+(y+z)*kn;
            end do;
        end do;
        printf("%s-%d",label,k);
        for out in [L/dx,load/dx,(L-load)/dx,(slope-vol)/dx^2,
                    (slope-massVol)/dx^2,(slope-L*cut[k])/dx^2,
                    (load-crossP[k])/dx,(slope-crossG[k])/dx^2,
                    (a[6]-project(t,M,t))/dx^2] do
            printf(",%.12g",evalf(out));
        end do;
        printf("\n");
        if crossP[k]<=0 or crossG[k]<=0 then error "no resolved gas section" end if;
    end do;
end proc:
printf("cut,L_dx,sum_B_dx,Jconst_dx,sum_C_V_dx2,sum_C_mass_dx2,cut_affine_excess_dx2,internal_P_dx,internal_slope_dx2,tangent_stress_dx\n"):
section("bottom",edges[3]):
section("top",edges[1]):
printf("PASS evaluated both strip sections. Inspect compatibility and translation defects separately.\n"):
