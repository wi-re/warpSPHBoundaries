restart:
Digits:=52:
read "maple/cap_trace_reference.mpl":
# Independent, kernel-free tests of the clipped lens, a full disc's
# polynomial moment and a half-angle power at the projected rim.
R:=3/4: d:=1/2: c:=1/4: k:=3/4: b:=sqrt(k^2-c^2):
x:=(d^2+b^2-R^2)/(2*d): y:=sqrt(b^2-x^2):
area:=b^2*arccos(x/b)+R^2*arccos((d-x)/R)-d*y:
if abs(evalf(capPowers(R,d,c,k)[1]-area))>1e-45 then error "lens area" end if:
R:=1/4: d:=1/8: c:=1/4:
if abs(evalf(capPowers(R,d,c,1)[3]-Pi*R^2*(c^2+d^2+R^2/2)))>1e-45 then error "disc r^2" end if:
# A disc with d=R and c=0 spans r in [0,2R cos(phi)] on each ray.
if abs(evalf(capPowers(R,R,0,1)[4]-(2*R)^5*16/75))>1e-45 then error "rim r^3" end if:
for kn in kernelNames do
    for i from 0 to 48 do
        for j from -52 to 52 do
            R:=3/4: d:=i/32: z:=j/32:
            upperTrace:=capTrace(kn,R,d,abs(5/8-z));
            result:=capTrace(kn,R,d,abs(-5/8-z))-upperTrace;
            if not type(result,realcons) then error "non-real gradient",kn,i,j end if;
            printf("FIELD %s %d %d %.24e %.24e\n",kn,i,j,upperTrace,result);
        end do;
    end do;
end do:
printf("PASS capped-cylinder off-axis gradient\n"):
