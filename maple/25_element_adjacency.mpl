# Exact support overlaps for tests/test_adjacency.py.
# Coordinates, radii and supports are in units of 1/64 of a period.
restart:
triangles := [[[60,8],[68,8],[60,16]], [[16,16],[16,24],[24,16]],
              [[40,60],[48,60],[40,68]], [[24,40],[32,40],[32,48]],
              [[36,36],[40,36],[36,40]], [[61,8],[61,14],[66,8]]]:
edges := [seq([T[1],T[2]], T in triangles)]:
centres := [seq(T[1], T in triangles)]:
radii := [2,4,2,4,2,4]:
queries := [[1,9,2],[-63,10,3],[65,11,2],[2,13,2],[60,4,4],
            [18,18,1],[21,21,1],[16,28,4],[42,-1,2],[42,63,2],
            [40,2,2],[42,4,2],[27,42,2],[34,44,3],[39,39,1],
            [39,36,1],[22,18,3],[0,30,3],[25,5,3]]:
norm2 := p -> p[1]^2+p[2]^2:
segment := proc(q, a, b)
    local s, f, x;
    f := norm2(Vector(q)-Vector(a)-s*(Vector(b)-Vector(a)));
    x := max(0,min(1,solve(diff(f,s)=0,s)));
    return subs(s=x,f);
end proc:
triangle := proc(q,T)
    local B, w, i;
    B := Matrix([seq([op(T[i]),1],i=1..3)]);
    w := LinearAlgebra:-LinearSolve(LinearAlgebra:-Transpose(B),Vector([op(q),1]));
    if min(seq(w[i],i=1..3)) >= 0 then return 0 end if;
    return min(segment(q,T[1],T[2]),segment(q,T[2],T[3]),segment(q,T[3],T[1]));
end proc:
hit := proc(kind,Q,k,isperiodic)
    local x,y,H,i,j,S,q;
    x,y,H := op(Q);
    S := `if`(isperiodic,[-2,-1,0,1,2],[0]);
    for i in S do
        for j in S do
            q := [x+64*i,y+64*j];
            if kind = "triangles" and triangle(q,triangles[k]) <= H^2 then return true end if;
            if kind = "polygons" and segment(q,op(edges[k])) <= H^2 then return true end if;
            if kind = "discs" and norm2(Vector(q)-Vector(centres[k])) <= (H+radii[k])^2 then return true end if;
        end do;
    end do;
    return false;
end proc:
for periodic in [false,true] do
    for kind in ["triangles","polygons","discs"] do
        printf("%s %a %a\n",kind,periodic,
            [seq(select(k->hit(kind,Q,k,periodic),[$1..nops(triangles)])-~1,Q in queries)]);
    end do;
end do:
# The FP32 inputs of the tangent-disc regression, represented exactly.
if 7381975/67108864 - 13421773/268435456 <> 2*16106127/536870912 then
    error "tangent-disc reference";
end if:

# Closest points on [1,3] x [2,4] x [3,5], with the second periodic query at z=5/4.
distance3 := proc(q, closest)
    local axis;
    return add((q[axis]-closest[axis])^2, axis=1..3);
end proc:
if [distance3([-1,3,6],[1,3,5]), distance3([2,3,37/4],[2,3,5]),
    distance3([2,3,5/4],[2,3,3])] <> [5,289/16,49/16] then
    error "3D squared box distances";
end if:
position3 := Matrix([[0,-1,0,4],[1,0,0,5],[0,0,1,6],[0,0,0,1]]) . Vector([1,2,3,1]):
if [seq(position3[k], k=1..3)] <> [2,6,9] or distance3(convert(position3,list),[1,2,3]) <> 53 then
    error "3D placement and squared displacement";
end if:
quit:
