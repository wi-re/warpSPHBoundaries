"""Oriented boundary flux for physical first moments of compact profiles."""
from fractions import Fraction
from functools import lru_cache

import warp as wp

from ._polygon_c6_power5 import line_geometry
from ._triangle_power5_terms import (
    first_tail_profiles, profiles, line_source, line_support_source, multiply_radius, prepare_source,
)
from .wp_func import functions


@lru_cache(None)
def first_edge(precision,kernel,power=1,mass_tail=True,*,knot_tail=False):
    assert not knot_tail or kernel=='cubic' and power==5 and mass_tail
    api = functions(precision)
    real,vec = api.real,api.vec
    profile = first_tail_profiles if mass_tail else profiles
    inner,outer,knot,_,normalization = profile(kernel,power)
    scaled = power==5
    if scaled:
        # Keep the power norm in the positive coefficients so that even
        # a tiny physical tail rounds only after its h^-7 factor.
        norm = Fraction(normalization)
        inner,outer = tuple(norm*v for v in inner),tuple(norm*v for v in outer)
        normalization = 1.
    outer = {0:multiply_radius(outer,1)}
    coefficients = dict(outer)
    if kernel=='cubic':
        coefficients[1] = multiply_radius(inner,1)
    degree = len(outer[0])-1
    one = wp.types.vector(1,real)
    seed = wp.types.vector(3,real)
    fma,endpoint_deficit,project = line_geometry(precision)

    @wp.func_native(prepare_source(precision,degree))
    def prepare(s:real,c:real,rational:bool)->seed: ...

    @wp.func_native(line_source(precision,coefficients,degree,0,degree))
    def primitive(s:real,c:real,left:real,right:real,kind:int)->one: ...

    if scaled:
        @wp.func_native(line_source(precision,outer,degree,0,degree,complete=True,physical_deficit=True,scaled_output=True))
        def complete(s:real,c:real,left:real,right:real,kind:int,normal_deficit:real,physical_scale:real)->one: ...

        @wp.func_native(line_support_source(precision,outer,degree,0,physical_deficit=True,scaled_output=True))
        def tail(deficit:real,c:real,kind:int,even:bool,normal_deficit:real,physical_scale:real)->one: ...
    else:
        @wp.func_native(line_source(precision,outer,degree,0,degree,complete=True,physical_deficit=True))
        def complete(s:real,c:real,left:real,right:real,kind:int,normal_deficit:real)->one: ...

        @wp.func_native(line_support_source(precision,outer,degree,0,physical_deficit=True))
        def tail(deficit:real,c:real,kind:int,even:bool,normal_deficit:real)->one: ...

    if knot_tail:
        # Q includes the outer annulus and is nonzero at the inner knot.
        @wp.func_native(line_support_source(precision,{0:coefficients[1]},degree,0,
                                            physical_deficit=True,scaled_output=True))
        def inner_tail(deficit:real,c:real,kind:int,even:bool,normal_deficit:real,physical_scale:real)->one: ...

    @wp.func
    def support_tail(d:real,c:real,depth:real,scale:real):
        if wp.static(scaled):
            return tail(d,c,0,True,depth,scale)[0]
        else:
            return tail(d,c,0,True,depth)[0]

    @wp.func
    def half_chord(cut:real,c:real,depth:real,scale:real):
        seeds = prepare(cut,c,False)
        if wp.static(scaled):
            return complete(cut,c,seeds[0],seeds[1],0,depth,scale)[0]
        else:
            return complete(cut,c,seeds[0],seeds[1],0,depth)[0]

    @wp.func
    def from_foot(s:real,c:real,kind:int):
        seeds = prepare(s,c,False)
        return primitive(s,c,seeds[0],seeds[1],kind)[0]

    @wp.func
    def outer_interval(lo:real,hi:real,c:real,cut:real,depth:real,dl:real,dh:real,scale:real):
        limit = real(wp.static(.9 if mass_tail else .945))*depth
        if wp.max(dl,dh)<=limit:
            left = support_tail(dl,c,depth,scale)
            right = support_tail(dh,c,depth,scale)
            if lo>=real(0):
                return left-right
            if hi<=real(0):
                return right-left
            return real(2)*half_chord(cut,c,depth,scale)-left-right
        return (from_foot(hi,c,0)-from_foot(lo,c,0))*scale

    @wp.func
    def integral(lo:real,hi:real,c:real,cut:real,depth:real,dl:real,dh:real,scale:real):
        if wp.static(kernel=='cubic'):
            split = real(wp.static(float(knot)))
            if c<split:
                inner_cut = wp.sqrt((split-c)*(split+c))
                start = wp.max(lo,-inner_cut)
                stop = wp.min(hi,inner_cut)
                if stop>start:
                    value = real(0)
                    anchored = bool(False)
                    if wp.static(knot_tail):
                        local_depth = (split-c)/split
                        chord = (split-c)*(split+c)
                        left = fma(-start,start,chord)/(split*(split+wp.sqrt(fma(c,c,start*start))))
                        right = fma(-stop,stop,chord)/(split*(split+wp.sqrt(fma(c,c,stop*stop))))
                        anchored = start*stop>real(0) and wp.max(left,right)<=real(.8)*local_depth
                        if anchored:
                            begin = inner_tail(wp.max(real(0),left),c/split,0,True,local_depth,split*scale)[0]
                            end = inner_tail(wp.max(real(0),right),c/split,0,True,local_depth,split*scale)[0]
                            value = begin-end if start>real(0) else end-begin
                    if not anchored:
                        value = split*(from_foot(stop/split,c/split,1)-from_foot(start/split,c/split,1))*scale
                    if start>lo:
                        value += outer_interval(lo,start,c,cut,depth,dl,real(1)-split,scale)
                    if hi>stop:
                        value += outer_interval(stop,hi,c,cut,depth,real(1)-split,dh,scale)
                    return value
        return outer_interval(lo,hi,c,cut,depth,dl,dh,scale)

    @wp.func
    def flux(query:vec,h:real,a:vec,b:vec,scale:real):
        direction,segment,lower,upper,height,depth = project(query,h,a,b)
        c = wp.abs(height)
        if depth<=real(0):
            return vec()
        cut = wp.sqrt(depth*(real(1)+c))
        lo,hi = wp.max(lower,-cut),wp.min(upper,cut)
        if hi<=lo:
            return vec()
        dl,dh = real(0),real(0)
        if lower>-cut:
            dl = endpoint_deficit(a-query,h)
        if upper<cut:
            dh = endpoint_deficit(b-query,h)
        value = real(normalization)*integral(lo,hi,c,cut,depth,dl,dh,scale)/segment
        return vec(-direction[1]*value,direction[0]*value,real(0))

    if scaled:
        return flux

    @wp.func
    def edge(query:vec,h:real,a:vec,b:vec):
        return flux(query,h,a,b,real(1))

    return edge
