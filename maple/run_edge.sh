#!/usr/bin/env bash
exec bash "$(dirname "$0")/verify_scripts.sh" 10_edge_primitives 11_truncated_monomials \
    12_moments_recursion 13_halfplane 14_tier3_2d 24_wall_arc_trace
