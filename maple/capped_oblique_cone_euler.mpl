# Export the exact algebraic cone contour through the shared offline evaluator.
restart:
read "maple/capped_oblique_cone.mpl":
read "maple/capped_flux_euler_export.mpl":
Digits:=80:

exportCone := proc(label,geometry)
    local contour, rows, boundary, i, row, f, t, coordinate;
    contour:=CappedObliqueCone:-Contour(t,op(geometry));
    rows:=[]; coordinate:=CappedFluxReference:-Coordinate();
    for i from 2 to 4 do
        boundary:=["origin","side","cap"][i-1];
        for row in contour[i] do
            f:=subs(t=coordinate,expand(rationalize(normal(row[3]))));
            rows:=[op(rows),[boundary,row[1..2],f,1]];
        end do;
    end do;
    CappedFluxEulerExport:-PrintRequest(label,"geometry","oblique-cone",[contour[1],rows]);
    return [nops(contour[2]),nops(contour[3]),nops(contour[4])];
end proc:

tilt:=[2/3,2/3,1/3]:
reflected:=[2/3,2/3,-1/3]:
mixed:=[3/8,1/8,[-1/8,5/8],tilt,1/2]:
reflectedMixed:=[3/8,1/8,[-5/8,1/8],reflected,1/2]:
complement:=subsop(4=map(v->-v,tilt),5=-1/2,mixed):
a:=exportCone("mixed",mixed):
b:=exportCone("reflected",reflectedMixed):
if min(a[2],a[3],b[2],b[3])<=0 then error "mixed controls must exercise both the side and caps" end if:
exportCone("complement",complement):

exportCone("elliptic-cap",[2,1/4,[-1/4,1/8],[3/5,0,4/5],4/5]):
printf("REF elliptic-cap geometry oblique-cone %.72e\n",evalf(3*Pi*sqrt(7)/6272)):
exportCone("tilted-halfspace",[3/8,1/8,[-1/8,1/8],[0,3/5,4/5],0]):
printf("REF tilted-halfspace geometry oblique-cone %.72e\n",evalf(9*Pi/512)):
exportCone("tilted-sphere-slab",[2,1/4,[-1/2,1/2],[0,3/5,4/5],0]):
printf("REF tilted-sphere-slab geometry oblique-cone %.72e\n",evalf(11*Pi/24)):
exportCone("rim-sector",[1/2,1/2,[0,1],[0,1,0],0]):
printf("REF rim-sector geometry oblique-cone %.72e\n",evalf(Pi/6-2/9)):
exportCone("wide-contained",[2,1/4,[-2,2],tilt,-1/3]):
printf("REF wide-contained geometry oblique-cone %.72e\n",evalf(8*Pi/9)):
printf("PASS exact algebraic cone Euler rows and analytic controls\n"):
