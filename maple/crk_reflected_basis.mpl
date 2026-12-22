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
