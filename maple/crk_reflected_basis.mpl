# Exact image-augmented B7 reference. gas starts with [x,H,mass].
# donors starts with [gas index,source x]. Reset both remembered
# functions before evaluating a different state in the same session.
volume := proc(j)
    option remember;
    local donor;
    1/add(W(gas[j][1]-donor[2],gas[j][2]),donor in donors);
end proc:
fixedBasis := proc(i)
    option remember;
    local M,dM,x,h,j,r,w,dw,v,p,t,a,da,donor,C,m;
    M,dM := Matrix(2,2),Matrix(2,2);
    x := gas[i][1];
    C := [];
    for donor in donors do
        j := donor[1];
        h := gas[j][2];
        r := donor[2]-x;
        if abs(r)>=h then next end if;
        # Keep the basis (1,r) fixed, displace only the evaluation point.
        p := C1/h*bandProfile((abs(r)-signum(r)*t)/h,abs(r)/h);
        v := volume(j);
        w,dw := v*subs(t=0,p),v*subs(t=0,diff(p,t));
        m := Matrix([[1,r],[r,r^2]]);
        M,dM := M+w*m,dM+dw*m;
        C := [op(C),[r,w,dw,donor]];
    end do;
    a := LinearAlgebra:-LinearSolve(M,Vector([1,0]));
    da := LinearAlgebra:-LinearSolve(M,Vector([0,1])-dM.a);
    [a,da,C];
end proc:

# Physical shape value and spatial derivative, including donor volume.
shape := proc(a,da,r,w,dw)
    local value;
    value := a[1]+r*a[2];
    [w*value,dw*value+w*(da[1]+r*da[2])];
end proc:

# Reconstruct unit-pressure demands for the physical gas pairs.
# Each edge is a [face,outer endpoint] interval in the current chart.
pressureSources := proc(edges)
    global donors;
    local n,j,edge,b,e,y;
    n := nops(gas);
    forget(volume);
    forget(fixedBasis);
    # Explicit gas sources and both reflected image sets. The physical
    # outer endpoints clip each image set before any kernel is evaluated.
    donors := [seq([j,gas[j][1],false],j=1..n)];
    for edge in edges do
        b,e := edge[];
        for j to n do
            y := 2*b-gas[j][1];
            if min(b,e)<=y and y<=max(b,e) then
                donors := [op(donors),[j,y,true]];
            end if;
        end do;
    end do;
end proc:

gasGradient := proc(i,j)
    local a,da,C,entry;
    a,da,C := fixedBasis(i)[];
    for entry in C do
        # Exclude images from the force pairs. They still enter the fit.
        if entry[4][1]=j and not entry[4][3] then
            return shape(a,da,entry[1],entry[2],entry[3])[2];
        end if;
    end do;
    0;
end proc:

pressureDemands := proc(incident,side)
    local demands,i,x,h,j,neighbors,n;
    n := nops(gas);
    demands := [];
    for i in incident do
        x,h := gas[i][1],gas[i][2];
        neighbors := [seq(`if`(abs(x-gas[j][1])<max(h,gas[j][2]),j,NULL),j=1..n)];
        # Gas-only pair forces. The fitted gradients include image moments.
        demands := [op(demands),-side*add(volume(i)*gasGradient(i,j)
                                    -volume(j)*gasGradient(j,i),j in neighbors)];
    end do;
    demands;
end proc:
