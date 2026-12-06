# Unit lattice spacing, query on the x=0 column, physical support radius R.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "moment_reference.mpl"]):
Digits := 35:
rectangle := (l,b,r,t) -> ["polygon",[[[l,b],[r,b],[r,t],[l,t]]]]:
spec := profiles["Wendland2"]:
pointWeight := proc(r2,R)
    if r2>=R^2 then return 0 end if;
    return evalf(spec[1]/R^2*spec[3](sqrt(r2)/R,1/2));
end proc:
# Radial symmetry allows squares reflected about the query axes to be reused.
cellIntegral := proc(x,y,R,profile)
    option remember;
    return evalf(MomentReference:-Moment(rectangle(x-1/2,y-1/2,x+1/2,y+1/2),
                                          [0,0],R,"Wendland2",profile,[0,0]));
end proc:

partition := proc(R,height)
    local i,j,x,y,rmin2,rmax2,r2,exactWeight,weight,group,errors,fluidIntegral,
          halfPlane,totalError,pointSum,outsideAreaWeight;
    errors := Vector(3); fluidIntegral := 0; pointSum := 0; outsideAreaWeight := 0;
    for j from 0 to floor(height+R) do
        for i from -ceil(R+1/2) to ceil(R+1/2) do
            x := abs(i); y := abs(j+1/2-height);
            rmin2 := max(0,x-1/2)^2+max(0,y-1/2)^2;
            if rmin2>=R^2 then next end if;
            rmax2 := (x+1/2)^2+(y+1/2)^2; r2 := x^2+y^2;
            if rmax2<=R^2 then group := 1
            elif r2<R^2 then group := 2
            else group := 3 end if;
            exactWeight := cellIntegral(x,y,R,"W"); weight := pointWeight(r2,R);
            if group=2 then
                # Portion of midpoint weight assigned to area outside the disc.
                outsideAreaWeight := outsideAreaWeight+weight*(1-cellIntegral(x,y,R,"unit"));
            end if;
            errors[group] := errors[group]+weight-exactWeight;
            fluidIntegral := fluidIntegral+exactWeight; pointSum := pointSum+weight;
        end do;
    end do;
    halfPlane := evalf(MomentReference:-Moment(rectangle(-4*R,0,4*R,4*R),
                                                [0,height],R,"Wendland2","W",[0,0]));
    totalError := pointSum-halfPlane;
    if abs(fluidIntegral-halfPlane)>1e-25 or abs(add(errors)-totalError)>1e-25 then
        error "cell partition disagrees with full fluid integral", R,height
    end if;
    printf("split,%d,%.10g,%.14g,%.14g,%.14g,%.14g,%.14g\n",R,height/R,
           errors[1],errors[2],errors[3],totalError,outsideAreaWeight);
end proc:
printf("self,R,centroid,square_integral\n"):
printf("split,R,fluid_height_over_h,whole,cut_centre_in,cut_centre_out,total,weight_on_outside_area\n"):
for R in [2,4,8] do
    printf("self,%d,%.14g,%.14g\n",R,pointWeight(0,R),cellIntegral(0,0,R,"W"));
    # First fluid row, fixed height on the fluid side, bulk lattice site,
    # and the last fluid cap before all particle centroids leave the support.
    for height in ListTools:-MakeUnique([1/2,R/4,R+1/2,-R+1/2]) do partition(R,height) end do;
end do:
printf("PASS cell integrals tile the fluid portion of the support at every query\n"):
