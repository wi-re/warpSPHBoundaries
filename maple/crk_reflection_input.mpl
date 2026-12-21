# Exact exported endpoint and registered sampled shockReflection rows.
decode := proc(pair)
    if not type(pair,[integer,posint]) then error "inexact trajectory input" end if;
    pair[1]/pair[2]
end proc:
record := JSON:-ParseFile(getenv("CRK_REFLECTION")):
face := decode(record[1]):
frames := record[2]:
if nops(frames)<2 then error "missing trajectory" end if:

# Gas-side scatter kernel at the physical endpoint.
W := proc(r,H)
    local q;
    q := abs(r)/H;
    if q>=1 then return 0 end if;
    823543/92160*profiles["B7"][3](q,q)/H
end proc:
