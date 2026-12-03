# Independent cap pressure trace from Core's global piece polynomials.
read "maple/capped_bulk_reference.mpl":

horizontalPressure := proc(kernelName,R,d,height)
    local parts,norm3,part,X,Z,olderX,olderZ,j,sumX,sumZ,maxDegree,c;
    if R=0 or abs(height)>=1 then return [0,0] end if;
    parts,norm3:=slices(kernelName);
    maxDegree:=max(seq(nops(part[3]),part in parts))-3;
    olderX:=[0$(maxDegree+2)]; olderZ:=olderX;
    sumX:=0; sumZ:=0; c:=abs(height);
    for part in parts do
        X:=weightedCapPowers(R,d,c,part[2],maxDegree,-1);
        if height=0 then Z:=olderZ
        else Z:=capPowers(R,d,c,part[2],maxDegree,-1)
        end if;
        sumX:=sumX-add(j*part[3][j+1]*(X[j]-olderX[j]),j=1..nops(part[3])-1);
        sumZ:=sumZ-add(j*part[3][j+1]*(Z[j]-olderZ[j]),j=1..nops(part[3])-1);
        olderX:=X; olderZ:=Z;
    end do;
    return evalf([norm3*sumX,height*norm3*sumZ]);
end proc:
