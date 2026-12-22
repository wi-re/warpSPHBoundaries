# Exact attribution on the two existing nominal closedBox references.
# Freeze H and gas energy. Exchange complete input blocks algebraically,
# retaining the actual unit-pressure simplex and Riemann trace at zero speed.
restart:
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_volume_lattice.mpl"]):
read FileTools:-JoinPath([FileTools:-ParentDirectory(__FILE__), "crk_trace_terms.mpl"]):
Digits := 32:
nFace := 2*add(kernel(Z(i)),i=0..3):
Vmix := i -> 1/(gasSum(i)+nFace*(radialTail(Z(i)/4)+radialTail((gasCount-Z(i))/4))):
Vbulk := i -> fullVolume:
assertEqual("bulk B7 lattice factor",fullSum,1-2^(-21)):

compare := proc(label,V,referenceFit,sourceV)
    local i,j,mid,F,fitData,gradient,press,q,unit,gas,coeff,share,
          peak,away,face,projection,solid,dy,slope,high,
          base,v;
    mid := gasCount/2-1;
    for i from 0 to mid+3 do
        if referenceFit then
            # Sampled reference includes the missing solid shapes and
            # derivatives from the nominal layers, at bulk apparent volume.
            fitData := fit(Z(i),Vbulk,-16,gasCount+15);
            q := add(fitData[1][j], j=i-3..-1);
        else
            solid := solidTerms(Z(i));
            fitData := fit(Z(i),V,0,gasCount-1,solid);
            q := fitData[3][1];
        end if;
        gradient[i] := fitData[2];
        press[i] := density(i,fitData[1],V,0,gasCount-1,q,q*sourceV);
        if V=Vbulk and sourceV=fullVolume then
            assertEqual([label,i,"uniform EOS"],press[i],fullSum);
        end if;
    end do;
    face := 2*add(kernel(Z(i))*press[i],i=0..3)/nFace;
    coeff := (i,j) -> V(i)*gradient[i][j]-V(j)*gradient[j][i];
    for i from 0 to mid do
        unit[i] := add(coeff(i,j),j=max(0,i-3)..i+3);
        gas[i] := add((press[i]+press[j])*coeff(i,j)/2,j=max(0,i-3)..i+3);
        slope[i] := add((Z(i)+Z(j))*coeff(i,j)/2,j=max(0,i-3)..i+3);
    end do;
    assertEqual([label,"unit cut"],add(unit[i],i=0..mid),fullVolume);
    assertEqual([label,"EOS cut"],add(gas[i],i=0..mid),1);
    projection := simplexSplit([seq(unit[i],i=0..3)])[3];
    assertEqual([label,"nonnegative unit load"],[evalb(min(op(projection))>=0),add(projection)],[true,1]);
    for i from 0 to mid do
        share[i] := `if`(i<4,projection[i+1],0);
        F[i] := gas[i]-face*share[i];
    end do;
    assertEqual([label,"signed sum"],add(F[i],i=0..mid),1-face);
    peak := max(seq(abs(F[i]),i=0..mid));
    away := max(seq(abs(F[i]),i=4..mid));
    dy := max(seq(abs(press[i]-fullSum),i=0..mid));
    base := max(seq(abs(unit[i]-share[i]),i=0..mid));
    high := max(seq(abs(1-slope[i]),i=0..mid));
    if referenceFit then
        assertEqual("zero remote force with sampled coefficients",away,0);
        assertEqual("fourth row has no sampled pair",unit[3],0);
        assertEqual("fourth row inactive in simplex",share[3],0);
        assertEqual("measured defect is shared by three donors",peak,(1-fullSum)/3);
        for i from 0 to 2 do
            assertEqual(["first three equal residuals",i],F[i],peak);
        end do;
        # Even exact physical pressure cannot restore exact balance if
        # the split was projected for a unit EOS pressure at biased volume.
        assertEqual("prescribed reaction with projected shares",
            max(seq(abs(gas[i]-share[i]),i=0..mid)),
            (1-fullSum)*max(seq(abs(unit[i]-fullVolume/3),i=0..2)));
        assertEqual("physical pressure and normalized homogeneous response",
            max(seq(abs(gas[i]-unit[i]/fullVolume),i=0..mid)),0);
    end if;
    printf("%s,%.13g,%.13g,%.13g,%.13g,%.13g,%.13g,%.13g\n",
         label,seq(evalf(v),v in [dy,face-1,base,peak,away,high,min(op(projection))]));
end proc:
printf("inputs,peak_density_minus_bulk,face_minus_one,unit_peak,eos_peak,outside,slope_error,min_share\n"):
compare("continuous",Vmix,false,1/nFace):
compare("bulk gas volumes",Vbulk,false,1/nFace):
compare("bulk gas and source volumes",Vbulk,false,fullVolume):
compare("sampled moments and volumes",Vbulk,true,fullVolume):
printf("PASS nominal fixed-support CRK volume, fit and endpoint force attribution\n"):
