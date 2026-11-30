# Endpoint of the elementary primitive of u^j*(u^2+d^2)^(m/2).
# The symbolic coordinates are local so callers can pass exact rational or
# algebraic inputs without assigning names used by the recurrences.
EdgePrimitives := module()
option package;
export Monomial;
local s,z,r2,Ip,Jp,Sp;
r2 := s^2+z^2:
Ip := proc(m::integer)
  option remember;
  if m = 0 then s
  elif m = -1 then arcsinh(s/abs(z))      # |z|: I_m is even in z
  elif m = -2 then arctan(s/z)/z
  elif m > 0 then (s*r2^(m/2) + m*z^2*Ip(m-2))/(m+1)
  else ((m+3)*Ip(m+2) - s*r2^((m+2)/2))/((m+2)*z^2)
  end if
end proc:

Jp := proc(m::integer)
  if m = -2 then ln(r2)/2 else r2^((m+2)/2)/(m+2) end if
end proc:

Sp := proc(j::nonnegint, m::integer)
  local h, i;
  if j mod 2 = 0 then
    h := j/2;
    add(binomial(h,i)*(-z^2)^(h-i)*Ip(m+2*i), i=0..h)
  else
    h := (j-1)/2;
    add(binomial(h,i)*(-z^2)^(h-i)*Jp(m+2*i), i=0..h)
  end if
end proc:

Monomial := proc(j::nonnegint,m::integer,u,d)
    if evalb(d=0) then
        if j+m<=-1 then error "singular unweighted line term through the query" end if;
        return signum(u)^(j+1)*abs(u)^(j+m+1)/(j+m+1);
    end if;
    return eval(Sp(j,m),[s=u,z=d]);
end proc:
end module:
