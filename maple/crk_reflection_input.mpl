# Exact exported endpoint and registered sampled shockReflection rows.
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_trace_terms.mpl"]):
record := JSON:-ParseFile(getenv("CRK_REFLECTION")):
face := decode(record[1]):
frames := record[2]:
if nops(frames)<2 then error "missing trajectory" end if:
