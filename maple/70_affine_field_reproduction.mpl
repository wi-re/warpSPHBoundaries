# Raw kernel interpolation and gradient of one field continued through the
# registered flat floor. Coordinates and basis slopes use metres. A local
# tangential coordinate avoids a discontinuity at the horizontal periodic seam.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "moment_reference.mpl"]):
Digits := 30:
dx := 1/64: h := 4*dx:
solid := ["polygon",[[[-1,-1],[1,-1],[1,0],[-1,0]]]]:
fluid := ["polygon",[[[-1,0],[1,0],[1,1],[-1,1]]]]:
powers := [[0,0],[1,0],[0,1]]:
# Columns are the fields 1, x-x_i, y-y_i. Rows are value, d/dx, d/dy.
areaResponse := proc(region,query)
    local response,k,alpha,grad;
    response := Matrix(3);
    for k to 3 do
        alpha := powers[k];
        response[1,k] := MomentReference:-Moment(region,query,h,"Wendland2","W",alpha);
        grad := MomentReference:-Gradient(region,query,h,"Wendland2",alpha);
        response[2,k] := grad[1]; response[3,k] := grad[2];
    end do;
    return evalf(response);
end proc:
spec := profiles["Wendland2"]:
kernel := spec[1]/h^2*spec[3](r/h,1/2):
gradientFactor := simplify(-diff(kernel,r)/r):
particleResponse := proc(queryY)
    local response,i,j,X,Y,r2,w,k1;
    # Equal cell areas, including the self contribution to interpolation.
    response := Matrix(3);
    for j from 0 to floor((queryY+h)/dx-1/2) do
        for i from -floor(h/dx) to floor(h/dx) do
            X := i*dx; Y := (j+1/2)*dx-queryY; r2 := X^2+Y^2;
            if r2<h^2 then
                w := evalf(eval(kernel,r=sqrt(r2)));
                k1 := evalf(eval(gradientFactor,r=sqrt(r2)));
                response := response+dx^2*Vector([w,X*k1,Y*k1]).Vector[row]([1,X,Y]);
            end if;
        end do;
    end do;
    return response;
end proc:
expected := LinearAlgebra:-IdentityMatrix(3):
printf("gap_dx,I(1),I(x),I(y),Gx(1),Gx(x),Gx(y),Gy(1),Gy(x),Gy(y)\n"):
for gapDx in [-1/2,0,1/2,3/2,5/2,7/2,9/2] do
    query := [0,gapDx*dx];
    wall := areaResponse(solid,query);
    continuous := areaResponse(fluid,query)+wall;
    if LinearAlgebra:-Norm(continuous-expected,infinity)>10^(-22) then
        error "continuous split failed affine reproduction",gapDx,continuous
    end if;
    response := wall+particleResponse(query[2]);
    printf("%.1f",gapDx);
    for a to 3 do for b to 3 do printf(",%.11g",response[a,b]) end do end do;
    printf("\n");
end do:
profilePath := getenv("CONSTANT_FIELD_PROFILE"):
if type(profilePath,string) then
    fd := fopen(profilePath,WRITE,TEXT);
    fprintf(fd,"depth_over_h,wall,particles,total\n");
    for k from -160 to 160 do
        depth := k/128;
        query := [0,-depth*h];
        wall := evalf(MomentReference:-Moment(solid,query,h,"Wendland2","W",[0,0]));
        particles := particleResponse(query[2])[1,1];
        fprintf(fd,"%.8f,%.15g,%.15g,%.15g\n",depth,wall,particles,wall+particles);
    end do;
    fclose(fd);
end if:
wallPath := getenv("CONSTANT_FIELD_WALL_PROFILES"):
if type(wallPath,string) then
    fd := fopen(wallPath,WRITE,TEXT);
    fprintf(fd,"kernel,depth_over_h,wall\n");
    # At fixed depth/h the half-plane occupancy is independent of support radius.
    for kernelName in kernelNames do
        for k from -160 to 160 do
            depth := k/128;
            wall := evalf(MomentReference:-Moment(solid,[0,-depth*h],h,kernelName,"W",[0,0]));
            fprintf(fd,"%s,%.8f,%.16g\n",kernelName,depth,wall);
        end do;
    end do;
    fclose(fd);
end if:
printf("PASS exact split fluid/solid interpolation and gradient of all three basis fields\n"):
