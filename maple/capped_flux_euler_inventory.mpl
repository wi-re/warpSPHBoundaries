# Canonical component labels and explicit Hessian assembly for the Euler export.
CappedFluxEulerInventory := module()
option package;
export Base, Extra, PrintHessian, PrintMoment;
local spatialIndices, componentLabel, radialPairs;
Base:=[
    ["volume","volume",[0,0,0]], ["occupancy","W",[0,0,0]],
    ["mass-x","W",[1,0,0]], ["mass-z","W",[0,0,1]], ["mass-zz","W",[0,0,2]],
    ["gradient-x","K1",[1,0,0]], ["gradient-z","K1",[0,0,1]],
    ["affine-xz","K1",[1,0,1]], ["affine-zz","K1",[0,0,2]], ["morris","K1",[0,0,0]],
    ["wrr","Wrr",[0,0,0]], ["wrr-zz","Wrr",[0,0,2]],
    ["projected-xz","A",[1,0,1]], ["projected-zzzz","A",[0,0,4]], ["angular-xxzz","D",[2,0,2]],
    ["laplacian","L",[0,0,0]], ["laplacian-z","L",[0,0,1]], ["laplacian-zzzz","L",[0,0,4]],
    ["cone","cone",[0,0,0]], ["cone-x","cone-gradient",[1,0,0]],
    ["hessian-xz-xz","H",[1,0,1],[1,3]], ["hessian-zz-zz","H",[0,0,2],[3,3]],
    ["mass-y","W",[0,1,0]]
]:

spatialIndices := proc(lo,hi,parity)
    local rows,m,i,j,k;
    rows:=[];
    for m from lo to hi do
        for i from 0 to m do
            for j from 0 to m-i do
                k:=m-i-j;
                if parity=-1 or irem(j,2)=parity then rows:=[op(rows),[i,j,k]] end if;
            end do;
        end do;
    end do;
    return rows;
end proc:

componentLabel := proc(family,alpha)
    local row,prefix;
    for row in Base do
        if row[2]=family and row[3]=alpha then return row[1] end if;
    end do;
    if family="W" then prefix:="mass"
    elif family="K1" then prefix:="k1"
    elif family="Wrr" then prefix:="wrr"
    elif family="L" then prefix:="laplacian"
    elif family="A" then prefix:="projected"
    else prefix:="angular" end if;
    return cat(prefix,"-",sprintf("%d%d%d",op(alpha)));
end proc:

PrintHessian := proc(kernelName)
    local family,alpha,axisName,beta,a,b,z,term,angularIndex,diagonal,dName,aName;
    printf("SYMMETRY mixed %s odd-y zero\n",kernelName);
    for family in ["W","K1","Wrr","L","A","D"] do
        if member(family,{"A","D"}) then z:=spatialIndices(2,4,1) else z:=spatialIndices(0,2,1) end if;
        for alpha in z do
            printf("ZERO mixed %s %s odd-y\n",kernelName,componentLabel(family,alpha));
        end do;
    end do;
    axisName:=["x","y","z"];
    for beta in spatialIndices(0,2,-1) do
        for a from 1 to 3 do
            for b from a to 3 do
                angularIndex:=[seq(beta[z]+piecewise(z=a,1,0)+piecewise(z=b,1,0),z=1..3)];
                term:=cat("hessian-",axisName[a],axisName[b],"-",sprintf("%d%d%d",op(beta)));
                if irem(angularIndex[2],2)=1 then
                    printf("ZERO mixed %s %s odd-y\n",kernelName,term);
                else
                    dName:=componentLabel("D",angularIndex);
                    aName:=componentLabel("A",angularIndex);
                    if a=b then diagonal:=componentLabel("K1",beta) else diagonal:="-" end if;
                    printf("HESSIAN mixed %s %s %s %s %s\n",kernelName,term,dName,aName,diagonal);
                end if;
            end do;
        end do;
    end do;
end proc:


radialPairs := proc()
    local family,alpha,rows,validIndices;
    rows:=[];
    for family in ["W","K1","Wrr","L","A","D"] do
        if member(family,{"A","D"}) then validIndices:=spatialIndices(2,4,0)
        else validIndices:=spatialIndices(0,2,0) end if;
        for alpha in validIndices do
            rows:=[op(rows),[family,alpha]];
        end do;
    end do;
    return rows;
end proc;
Extra := proc()
    local pair,family,alpha,rows;
    rows:=[];
    for pair in radialPairs() do
        family,alpha:=op(pair);
        if not ormap(entry->entry[2]=family and entry[3]=alpha,Base) then
            rows:=[op(rows),[componentLabel(family,alpha),family,alpha]];
        end if;
    end do;
    return rows;
end proc;
PrintMoment := proc()
    local pair,family,alpha;
    for pair in radialPairs() do
        family,alpha:=op(pair);
        printf("MOMENT %s %s %d %d %d\n",componentLabel(family,alpha),family,op(alpha));
    end do;
end proc;
end module:
