#!/usr/bin/env bash
# Regenerate maple/exports/*.txt and check the producing derivations.
set -eu
cd "$(dirname "$0")/.."
mkdir -p maple/exports
exec bash maple/verify_scripts.sh 00_setup 01_planar 03_sphere
