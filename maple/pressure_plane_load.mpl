# Physical surface traction of an affine pressure in 2D, per unit depth.
# Coordinates are relative to the body centre.  On an oriented face a -> b
# with solid on its left, the outward vector area is (dy,-dx) du.
restart:
px := u -> ax+u*dx:
py := u -> ay+u*dy:
p := u -> p0+gx*px(u)+gy*py(u):
fx := int(-p(u)*dy,u=0..1):
fy := int( p(u)*dx,u=0..1):
tau := int(p(u)*(px(u)*dx+py(u)*dy),u=0..1):
mx := ax+dx/2: my := ay+dy/2:
if simplify(fx + p(1/2)*dy) <> 0 or simplify(fy - p(1/2)*dx) <> 0 or
   simplify(tau - mx*fy + my*fx - (dx^2+dy^2)*(gx*dx+gy*dy)/12) <> 0 then
    error "Affine face pressure wrench mismatch"
end if:
# Exact arc about theta=0, pressure specified at its midpoint (R,0).
pArc := pm + R*gr*(cos(t)-1) + R*gt*sin(t):
fx := int(-R*pArc*cos(t),t=-a..a):
fy := int(-R*pArc*sin(t),t=-a..a):
if simplify(fx + R*(2*sin(a)*pm + R*gr*(a+sin(2*a)/2-2*sin(a))),trig) <> 0 or
   simplify(fy + R^2*gt*(a-sin(2*a)/2),trig) <> 0 then
    error "Affine arc pressure force mismatch"
end if:
printf("Affine force on complete circle: %a, %a\n", simplify(subs(a=Pi,fx)),simplify(subs(a=Pi,fy))):
printf("PASS affine face force and torque, affine arc force\n"):
quit:
