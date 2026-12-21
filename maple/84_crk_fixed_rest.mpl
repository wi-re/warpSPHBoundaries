# Exact frozen-rest calculation on nominal closedBox (H = 4 Delta x).
# At fixed m0 = rho0 * Delta x * cross section, F/(p0 * cross section)
# equals acceleration in units of p0/(rho0 * Delta x).
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_volume_lattice.mpl"]):

checkFixedRest := proc(label, V, first, last)
    local i, j, P, mode, fits, rho, F, R, endRows, mid, cut,
          total, section, peak, peakRows, changed, leftLast, interiorPressure;

    # Sampled donors include the complete stencil of every evaluated gas
    # row. Outer reservoir layers are beyond every gas pair's support.
    endRows := 4;
    mid := gasCount/2;
    for i from max(first,-3) to min(last,gasCount+2) do
        fits[i] := fit(Z(i),V,first,last);
        rho[i] := density(i,fits[i][1],V,first,last);
    end do;

    for mode in ["prescribed p0", "legacy EOS at u0"] do
        for i from max(first,-3) to min(last,gasCount+2) do
            # p/p0 = rho/rho0 when u = p0/((gamma-1)*rho0).
            P[i] := `if`(mode = "prescribed p0",1,rho[i]);
        end do;
        F := (i,j) -> -(P[i]+P[j])*(V(i)*fits[i][2][j]-V(j)*fits[j][2][i])/2;
        cut := proc(k)
            local a,b;
            add(add(F(a,b), b=k..a+3), a=k-3..k-1);
        end proc;

        # Both wall endpoints miss exactly these rows. Group into mirrored
        # halves to expose the net force that global reflection cancels.
        for i from endRows to gasCount-1-endRows do
            R[i] := add(F(i,j),j=i-3..i+3);
        end do;
        for i from endRows to mid-1 do
            assertEqual([label,mode,i,"right row reflection"],R[gasCount-1-i],-R[i]);
        end do;
        assertEqual([label,mode,"whole unreachable section"],
            add(R[i],i=endRows..gasCount-1-endRows),0);
        interiorPressure := `if`(mode = "prescribed p0",1,fullSum);
        assertEqual([label,mode,"uniform interior section"],
            cut(mid),-fullVolume*interiorPressure);
        total := add(R[i],i=endRows..mid-1);
        section := -fullVolume*interiorPressure-cut(endRows);
        assertEqual([label,mode,"left unreachable section"],total,section);

        peak := max(seq(abs(R[i]),i=endRows..mid-1));
        peakRows := select(i -> evalb(abs(R[i])=peak),[seq(i,i=endRows..mid-1)]);
        changed := select(i -> evalb(R[i]<>0),[seq(i,i=endRows..mid-1)]);
        if label = "sampled" then
            assertEqual([label,mode,"left unreachable section"],total,0);
            assertEqual([label,mode,"every unreachable row"],peak,0);
            printf("%s | %s | section=0, all unreachable rows exactly zero\n",label,mode);
        else
            if nops(changed) = 0 then error "missing gas-only residual in %1",mode end if;
            leftLast := changed[-1];
            assertEqual([label,mode,"last affected left row"],leftLast,8);
            assertEqual([label,mode,"peak outside support"],peakRows,[4]);
            assertEqual([label,mode,"force direction on row 4"],signum(R[4]),
                        `if`(mode = "prescribed p0",1,-1));
            if mode = "legacy EOS at u0" then
                assertEqual([mode,"unit physical load balances the half box"],1+cut(mid),0);
            end if;
            printf("%s | %s | section=%.12g\n",label,mode,evalf[22](total));
            printf("left peak rows=%a, signed peak=%a, last nonzero left row=%d\n",
                peakRows,[seq(evalf[12](R[i]),i in peakRows)],leftLast);
            printf("left nonzero rows and normalized acceleration=%a\n",
                [seq([i,evalf[12](R[i])],i in changed)]);
        end if;
    end do;
end proc:

checkFixedRest("gas-only",gasVolume,0,gasCount-1):
checkFixedRest("sampled",i -> fullVolume,-16,gasCount+15):
printf("PASS exact closedBox unreachable-row rest comparison\n"):
