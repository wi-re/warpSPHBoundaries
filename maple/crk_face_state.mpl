# Frozen face traces for the registered planar B7 controls, in physical units.
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_interval_terms.mpl"]):
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_trace_terms.mpl"]):
Digits := 36:
models1D := ["fixed","count","scale","density"]:
# Both registered controls have dx=1/200, n_h=4 and sixteen wall layers.
spacing := 1/200:
depth := 16*spacing:
target := 4:

decodeRow := row -> [row[1],op(map(decode,row[2..-1]))]:
faceState := proc(rows,b,s)
    local incident,gather,i,h,w,weight,nb,mb,rho,t,vel;
    # Keep this input independent of the corrected volumes and density.
    incident := select(t -> abs(t[2]-b)<t[3],rows);
    if nops(incident)=0 then error "empty support trace" end if;
    w := map(t -> W(b-t[2],t[3]),incident);
    h := add(w[i]*incident[i][3],i=1..nops(w))/add(w);
    gather := select(t -> abs(t[2]-b)<h,rows);
    if nops(gather)=0 then error "empty mass trace" end if;
    weight := map(t -> W(b-t[2],h),gather);
    nb := 2*add(weight);
    mb := 2*add(weight[i]*gather[i][5],i=1..nops(weight))/nb;
    rho := 2*add(weight[i]*gather[i][4],i=1..nops(weight))/nb;
    vel := 2*add(weight[i]*gather[i][6],i=1..nops(weight))/nb;
    check("positive face state",evalb(min(nb,mb,h,rho)>0),true);
    # Reflection is of the normal velocity at a stationary face.
    check("trace donor orientation",evalb(min(seq(s*(b-t[2]),t in gather))>0),true);
    [h,mb,-vel,[1/spacing,nb,target/h,rho/mb]];
end proc:

raw := JSON:-ParseFile(getenv("CRK_SUPPORT")):
if not member(raw[1],["closedBox","shockReflection"]) then error "unrecognized control" end if:
faces := map(decode,raw[3]):
frames := raw[4]:
if nops(frames)<2 then error "missing states" end if:
check("disjoint faces",evalb(faces[2]>faces[1]),true):
